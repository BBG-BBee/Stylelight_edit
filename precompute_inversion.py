"""
Stage 2 L_phys 짝 사전 계산

Stage 1 Generator로 Laval 파노라마마다 w와 노출 배율 s를 찾아 (w_i, 정답_i) 쌍을 저장합니다.
결과는 train_stage2.py --pairs로 넘깁니다. test 분할은 계산하지 않습니다.

사용법:
    python precompute_inversion.py --stage1_ckpt <pkl> --data <laval> --split data_splits/laval_split.json \
        --subsets train,val --outdir <dir> --batch 8 --steps 300
"""

import json
import os
import subprocess

import click
import numpy as np
import torch

import dnnlib
import legacy
from torch_utils.misc import file_sha1, set_tf32
from training.dataset import presence_mask
from training.projectors import w_projector
from utils.hdr_utils import log_domain_resize, read_hdr_cdm2

#----------------------------------------------------------------------------

def _load_target(path, height, width):
    image = read_hdr_cdm2(path)
    if image.shape[0] != height or image.shape[1] != width:
        image = log_domain_resize(image, height, width).astype(np.float32)
    return image


def _save(outdir, names, results, meta, w_stats):
    """중단돼도 결과가 깨지지 않도록 임시 파일에 쓴 뒤 교체합니다."""
    os.makedirs(outdir, exist_ok=True)
    arrays = {key: np.stack([results[name][key] for name in names]) for key in ('w', 'log_s', 'phys', 'struct', 'yaw_px')}
    temp = os.path.join(outdir, 'pairs.tmp.npz')
    np.savez(temp, names=np.array(names), **arrays)
    os.replace(temp, os.path.join(outdir, 'pairs.npz'))
    meta = dict(meta, num_pairs=len(names), sigma_ln_s=float(np.std(arrays['log_s'])), phys_median=float(np.median(arrays['phys'])))
    distance = np.linalg.norm(arrays['w'] - w_stats.w_avg.cpu().numpy().reshape(1, -1), axis=1) / w_stats.w_std
    meta.update(w_distance_median=float(np.median(distance)), w_at_limit=float((distance >= 0.999 * meta['w_radius']).mean()))
    temp = os.path.join(outdir, 'pairs_meta.tmp.json')
    with open(temp, 'wt') as f:
        json.dump(meta, f, indent=1)
    os.replace(temp, os.path.join(outdir, 'pairs_meta.json'))


def precompute(stage1_ckpt, data, split, subsets, outdir, batch=8, steps=300, yaw_search=1, restarts=1, seed=0,
               limit=None, lambda_struct=1.0, exposure_align=True, w_radius=1.0, save_every=50, device=None):
    device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with dnnlib.util.open_url(stage1_ckpt) as f:
        G = legacy.load_network_pkl(f)['G_ema'].eval().requires_grad_(False).to(device)
    height, width = G.img_resolution, 2 * G.img_resolution
    sha1 = file_sha1(stage1_ckpt)

    with open(split, 'rt') as f:
        split_data = json.load(f)
    names = sorted(name for subset in subsets for name in split_data[subset])
    if limit is not None:
        names = names[:limit]

    try:
        git_hash = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except OSError:
        git_hash = None
    settings = dict(stage1_sha1=sha1, steps=steps, seed=seed, yaw_search=yaw_search, restarts=restarts, lambda_struct=lambda_struct, exposure_align=exposure_align, w_radius=w_radius)
    meta = dict(settings, stage1_ckpt=os.path.abspath(stage1_ckpt), git=git_hash)

    # 재개: 설정이 모두 같은 결과만 이어서 씁니다. 이번 대상이 아닌 짝도 지우지 않고 함께 저장합니다.
    results = {}
    pairs_path = os.path.join(outdir, 'pairs.npz')
    if os.path.isfile(pairs_path):
        with open(os.path.join(outdir, 'pairs_meta.json'), 'rt') as f:
            previous_meta = json.load(f)
        changed = [f'{key} {previous_meta.get(key)} → {value}' for key, value in settings.items() if previous_meta.get(key) != value]
        if changed:
            raise click.ClickException(f"{pairs_path}는 다른 설정의 결과입니다 ({', '.join(changed)}). --outdir을 새로 지정하세요.")
        previous = np.load(pairs_path)
        for i, name in enumerate(previous['names']):
            results[str(name)] = {key: previous[key][i] for key in ('w', 'log_s', 'phys', 'struct', 'yaw_px')}
    todo = [name for name in names if name not in results]
    print(f'이미지 {len(names)}장, 남은 {len(todo)}장, 후보 {yaw_search * restarts}개/장')

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # 이 설정이 없으면 GPU 연산의 미세한 차이가 Adam을 거치며 커져, 같은 시드에서도 결과가 달라집니다.
    torch.backends.cudnn.deterministic = True
    set_tf32()
    w_stats = w_projector.compute_w_stats(G, device)
    done = list(results)
    for start in range(0, len(todo), batch):
        chunk = todo[start:start + batch]
        images = np.stack([_load_target(os.path.join(data, name), height, width) for name in chunk])
        best = [None] * len(chunk)
        for yaw_index in range(yaw_search):
            yaw_px = yaw_index * width // yaw_search
            rolled = np.roll(images, yaw_px, axis=2)
            target = torch.from_numpy(rolled.transpose(0, 3, 1, 2).copy()).to(device)
            mask = torch.from_numpy(np.stack([presence_mask(image) for image in rolled])[:, None]).to(device)
            for restart in range(restarts):
                w_start = None
                if restart > 0:
                    w_start = w_stats.w_avg + torch.from_numpy(rng.standard_normal((len(chunk), 1, G.w_dim)).astype(np.float32)).to(device) * w_stats.w_std / np.sqrt(G.w_dim)
                result = w_projector.project(G, target, mask, num_steps=steps, w_start=w_start, w_stats=w_stats,
                                             lambda_struct=lambda_struct, exposure_align=exposure_align, w_radius=w_radius, device=device)
                score = (result.phys + lambda_struct * result.struct).cpu().numpy()
                for i in range(len(chunk)):
                    if best[i] is None or score[i] < best[i][0]:
                        best[i] = (score[i], dict(w=result.w[i, 0].cpu().numpy().astype(np.float32), log_s=np.float32(result.log_s[i].item()),
                                                  phys=np.float32(result.phys[i].item()), struct=np.float32(result.struct[i].item()), yaw_px=np.int64(yaw_px)))
        for i, name in enumerate(chunk):
            results[name] = best[i][1]
            done.append(name)
        print(f'{len(names) - len(todo) + start + len(chunk)}/{len(names)} phys {np.mean([results[n]["phys"] for n in chunk]):.4f} struct {np.mean([results[n]["struct"] for n in chunk]):.4f} log_s {np.mean([results[n]["log_s"] for n in chunk]):.3f}', flush=True)
        if (start // batch + 1) % save_every == 0:
            _save(outdir, done, results, meta, w_stats)
    _save(outdir, done, results, meta, w_stats)
    with open(os.path.join(outdir, 'pairs_meta.json'), 'rt') as f:
        summary = json.load(f)
    print(f"완료: {summary['num_pairs']}쌍, phys 중앙값 {summary['phys_median']:.4f}, σ(ln s) {summary['sigma_ln_s']:.3f}, w 거리 중앙값 {summary['w_distance_median']:.2f}, 상한에 닿은 짝 {summary['w_at_limit']:.0%}")
    return summary

#----------------------------------------------------------------------------

@click.command()
@click.option('--stage1_ckpt', required=True, help='Stage 1 스냅샷 (필수)', metavar='PKL')
@click.option('--data', required=True, help='Laval 512×1024 디렉토리 (필수)', metavar='DIR')
@click.option('--split', required=True, help='분할 JSON (필수)', metavar='JSON')
@click.option('--subsets', default='train,val', help='계산할 분할 [기본값: train,val]', metavar='LIST')
@click.option('--outdir', required=True, help='출력 디렉토리 (필수)', metavar='DIR')
@click.option('--batch', type=int, default=8, help='배치 크기 [기본값: 8]', metavar='INT')
@click.option('--steps', type=int, default=300, help='최적화 스텝 [기본값: 300]', metavar='INT')
@click.option('--yaw_search', type=int, default=1, help='시도할 yaw 수 [기본값: 1]', metavar='INT')
@click.option('--restarts', type=int, default=1, help='w 초기값 재시작 수 [기본값: 1]', metavar='INT')
@click.option('--limit', type=int, default=None, help='파일럿용 이미지 수', metavar='INT')
@click.option('--lambda_struct', type=float, default=1.0, help='구조 손실 가중치 [기본값: 1.0]', metavar='FLOAT')
@click.option('--exposure_align/--no-exposure_align', default=True, help='이미지별 노출 정렬 [기본값: True]')
@click.option('--w_radius', type=float, default=1.0, help='w와 W 평균의 거리 상한, w_std 단위. 큰 값이면 제한 없음 [기본값: 1.0]', metavar='FLOAT')
@click.option('--seed', type=int, default=0, help='랜덤 시드 [기본값: 0]', metavar='INT')
def main(stage1_ckpt, data, split, subsets, outdir, batch, steps, yaw_search, restarts, limit, lambda_struct, exposure_align, w_radius, seed):
    """Stage 1 Generator로 Laval 파노라마의 (w, s)를 사전 계산합니다."""
    precompute(stage1_ckpt, data, split, subsets.split(','), outdir, batch=batch, steps=steps, yaw_search=yaw_search, restarts=restarts,
               limit=limit, lambda_struct=lambda_struct, exposure_align=exposure_align, w_radius=w_radius, seed=seed)

#----------------------------------------------------------------------------

if __name__ == '__main__':
    main()
