"""
물리적 정합성 평가

Laval test 파노라마에서 NFoV 입력을 시뮬레이션하고, 입력만으로 추정한 파노라마를 정답과 비교합니다.
s도 NFoV만으로 구하므로 ΔEv는 정답을 보지 않은 절대 오차입니다. 정답의 바닥 결손은 예측에도 같이 적용합니다.

결과:
    <outdir>/pred/*.hdr, <outdir>/gt/*.hdr   evalglare 입력 (fisheye, 179 계수 반영)
    <outdir>/metrics.csv                     이미지×방향별 지표. 같은 outdir로 다시 실행하면 이어서 계산
    <outdir>/summary.json                    분할별 요약과 한계
    <outdir>/run_evalglare.sh                evalglare 실행 예시 (사용자가 실행)

사용법:
    python evaluate_physical.py --checkpoint <pkl> --data <laval> --split data_splits/laval_split.json --subset test \
        --outdir <dir> --vfov 55.1 --views 4 --sr swinir --sr_model <pth>
    # evalglare 실행 후 name,dgp_pred,dgp_gt 형식의 CSV로 등급 정확도 집계
    python evaluate_physical.py --outdir <dir> --dgp_csv <dir>/dgp.csv
"""

import csv
import json
import math
import os
import zlib

import click
import numpy as np
import torch

from inference.validation_pipeline import FISHEYE_VIEW, ValidationPipeline
from metrics.physical_metrics import PhysicalMetrics
from training.dataset import presence_mask
from utils.hdr_utils import erp_to_nfov, log_domain_resize, read_hdr_cdm2

LIMITATIONS = (
    '입력 영역 밖의 Ev(Laval 중앙값 75%, 화각 55.1°)는 모델 예측이라 절대 휘도가 보장되지 않는다. '
    '구조 정보 없이 입력 Ev와 노출만으로 추정한 기준 오차는 |ΔEv| 중앙값 34.5~38.9%이다. '
    '정답 Laval은 로그 도메인 리사이즈로 만들어졌다. 전체 해상도 이상치 56장 측정에서 선형 면적 평균 대비 '
    'Ev -6.34%(잡음을 줄여도 -4.46%), 눈부심 구간 에너지 유지율 0.697이었고, 이 편향은 ΔEv에 드러나지 않는다.'
)


METRIC_FIELDS = ['name', 'image', 'view', 'yaw', 'selected', 'ev_gt', 'ev_pred', 'delta_ev_rel', 'delta_ev_signed',
                 'rmse_transition', 'rmse_transition_pred', 'rmse_background', 'rmse_glare',
                 'peak_error_rel', 'pu21_psnr', 'hist_intersection', 'log_s']


def read_metric_rows(path):
    """이미 계산한 행을 읽습니다. 끊긴 마지막 행은 버립니다."""
    if not os.path.isfile(path):
        return []
    with open(path, 'rt', newline='') as f:
        rows = [row for row in csv.DictReader(f) if None not in row.values()]
    for row in rows:
        for key in METRIC_FIELDS[2:]:
            row[key] = int(row[key]) if key == 'view' else row[key] == 'True' if key == 'selected' else float(row[key])
    return rows


def aggregate(rows):
    def stat(key):
        values = np.array([row[key] for row in rows if row[key] is not None and not (isinstance(row[key], float) and math.isnan(row[key]))], dtype=np.float64)
        return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)), count=int(values.size)) if values.size else dict(median=None, p90=None, count=0)
    summary = {key: stat(key) for key in ('delta_ev_rel', 'delta_ev_signed', 'rmse_transition', 'rmse_transition_pred', 'rmse_background', 'rmse_glare', 'peak_error_rel', 'pu21_psnr', 'hist_intersection')}
    errors = np.array([row['delta_ev_rel'] for row in rows if not math.isnan(row['delta_ev_rel'])])
    summary['within_10_percent'] = float((errors < 10).mean()) if errors.size else None
    return summary


def evaluate(checkpoint, data, split, subset, outdir, vfov=55.1, views=4, sr='swinir', sr_model=None, tune='none', tune_steps=100,
             inv_steps=450, tta=False, limit=None, device=None, lambda_struct=1.0, seed=0, w_radius=1.0):
    device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
    # 이 설정이 없으면 GPU 연산의 미세한 차이가 Adam을 거치며 커져, 같은 시드에서도 log_s가 약 0.1까지 벌어집니다.
    torch.backends.cudnn.deterministic = True
    pipeline = ValidationPipeline.from_checkpoint(checkpoint, sr=sr, sr_model_path=sr_model, device=device)
    metrics = PhysicalMetrics()
    height = pipeline.G.img_resolution

    with open(split, 'rt') as f:
        split_data = json.load(f)
    names = split_data[subset][:limit]
    if not names:
        raise ValueError(f'분할 {subset}에 이미지가 없습니다: {split}')
    selected = set(split_data.get('test_selected', []))
    os.makedirs(os.path.join(outdir, 'pred'), exist_ok=True)
    os.makedirs(os.path.join(outdir, 'gt'), exist_ok=True)

    # 끊겨도 같은 outdir로 다시 실행하면 이어서 계산합니다.
    metrics_path = os.path.join(outdir, 'metrics.csv')
    rows = read_metric_rows(metrics_path)
    done = {row['name'] for row in rows}
    with open(metrics_path + '.tmp', 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(metrics_path + '.tmp', metrics_path)

    with open(metrics_path, 'at', newline='') as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
        for name in names:
            stem_base = os.path.splitext(name)[0]
            if all(f'{stem_base}_v{view}' in done for view in range(views)):
                continue
            gt = read_hdr_cdm2(os.path.join(data, name))
            if gt.shape[0] != height:
                gt = log_domain_resize(gt, height, 2 * height).astype(np.float32)
            gt_tensor = torch.from_numpy(gt.transpose(2, 0, 1)[None].copy()).to(device)
            valid = torch.from_numpy(presence_mask(gt)[None, None]).to(device)
            for view in range(views):
                stem = f'{stem_base}_v{view}'
                if stem in done:
                    continue
                yaw = view * 2 * math.pi / views
                if yaw > math.pi:
                    yaw -= 2 * math.pi
                nfov = erp_to_nfov(gt, vfov, azimuth=yaw, size=(192, 256))
                # 처리 순서나 재개 여부와 무관하게 같은 난수를 씁니다. 체크포인트끼리 비교할 때 난수 차이를 뺍니다.
                torch.manual_seed(zlib.crc32(f'{seed}:{stem}'.encode()))
                result = pipeline.estimate_from_nfov(nfov, vfov, azimuth=yaw, inv_steps=inv_steps, tune=tune, tune_steps=tune_steps, tta=tta, lambda_struct=lambda_struct, w_radius=w_radius)
                pred = result['panorama'] * valid

                ev = metrics.delta_ev(pred, gt_tensor, projection='equirect', valid=valid, yaw=yaw)
                rmse = metrics.rmse_transition_zone(pred, gt_tensor, valid)
                peak = metrics.peak_luminance_accuracy(pred, gt_tensor, valid=valid)
                hist = metrics.luminance_histogram_similarity(pred, gt_tensor, valid=valid)
                pu21 = metrics.pu21_psnr(pred, gt_tensor, valid)

                pipeline.save_radiance_hdr(pipeline.to_fisheye(pred, yaw)['fisheye'], os.path.join(outdir, 'pred', stem + '.hdr'))
                pipeline.save_radiance_hdr(pipeline.to_fisheye(gt_tensor * valid, yaw)['fisheye'], os.path.join(outdir, 'gt', stem + '.hdr'))

                row = dict(name=stem, image=name, view=view, yaw=yaw, selected=name in selected, ev_gt=ev['gt_ev'], ev_pred=ev['pred_ev'],
                           delta_ev_rel=ev['delta_ev_rel'], delta_ev_signed=ev['delta_ev_signed'],
                           rmse_transition=rmse['rmse_transition'], rmse_transition_pred=rmse['rmse_transition_pred'],
                           rmse_background=rmse['rmse_background'], rmse_glare=rmse['rmse_glare'],
                           peak_error_rel=peak['peak_error_rel'], pu21_psnr=pu21['pu21_psnr'], hist_intersection=hist['histogram_intersection'],
                           log_s=float(result['log_s'][0]))
                rows.append(row)
                writer.writerow(row)
                metrics_file.flush()
                print(f"{stem}: Ev 정답 {ev['gt_ev']:.1f} lx, 예측 {ev['pred_ev']:.1f} lx, ΔEv {ev['delta_ev_rel']:.1f}%", flush=True)

    summary = dict(checkpoint=checkpoint, subset=subset, vfov=vfov, views=views, sr=sr, tune=tune, tta=tta, w_radius=w_radius, num_images=len(names), all=aggregate(rows), limitations=LIMITATIONS)
    selected_rows = [row for row in rows if row['selected']]
    if selected_rows:
        summary['test_selected'] = aggregate(selected_rows)
    with open(os.path.join(outdir, 'summary.json'), 'wt') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    with open(os.path.join(outdir, 'run_evalglare.sh'), 'wt') as f:
        f.write('#!/bin/sh\n# evalglare 출력에서 DGP를 모아 name,dgp_pred,dgp_gt 형식의 CSV로 저장한 뒤 evaluate_physical.py --dgp_csv로 집계합니다.\n')
        for row in rows:
            f.write(f"evalglare {FISHEYE_VIEW} pred/{row['name']}.hdr\nevalglare {FISHEYE_VIEW} gt/{row['name']}.hdr\n")
    print(json.dumps(summary['all'], indent=1, ensure_ascii=False))
    return summary


def summarize_dgp(outdir, dgp_csv):
    with open(dgp_csv, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    result = PhysicalMetrics().dgp_class_accuracy([float(row['dgp_pred']) for row in rows], [float(row['dgp_gt']) for row in rows])
    with open(os.path.join(outdir, 'dgp_summary.json'), 'wt') as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    return result


@click.command()
@click.option('--outdir', required=True, help='출력 디렉토리', metavar='DIR')
@click.option('--checkpoint', default=None, help='Stage 2 스냅샷', metavar='PKL')
@click.option('--data', default=None, help='Laval 512×1024 디렉토리', metavar='DIR')
@click.option('--split', default=None, help='분할 JSON', metavar='JSON')
@click.option('--subset', default='test', help='평가 분할 [기본값: test]')
@click.option('--vfov', type=float, default=55.1, help='수직 화각 (도) [기본값: 55.1]')
@click.option('--views', type=int, default=4, help='이미지당 시선 방향 수 [기본값: 4]')
@click.option('--sr', type=click.Choice(['swinir', 'bicubic', 'none']), default='swinir', help='초해상도 방식 [기본값: swinir]')
@click.option('--sr_model', default=None, help='SwinIR 가중치 경로')
@click.option('--inv_steps', type=int, default=450, help='Inversion 스텝 수 [기본값: 450]')
@click.option('--w_radius', type=float, default=1.0, help='w와 W 평균의 거리 상한, w_std 단위 [기본값: 1.0]')
@click.option('--tune', type=click.Choice(['none', 'adapter', 'all']), default='none', help='입력에 맞춘 튜닝 [기본값: none]')
@click.option('--tune_steps', type=int, default=100, help='튜닝 스텝 수 [기본값: 100]')
@click.option('--tta', is_flag=True, help='Test-Time Adaptation 사용')
@click.option('--limit', type=int, default=None, help='이미지 수 제한')
@click.option('--seed', type=int, default=0, help='랜덤 시드 [기본값: 0]')
@click.option('--dgp_csv', default=None, help='evalglare 결과 CSV (name,dgp_pred,dgp_gt). 지정하면 등급 정확도만 집계')
def main(outdir, checkpoint, data, split, subset, vfov, views, sr, sr_model, inv_steps, w_radius, tune, tune_steps, tta, limit, seed, dgp_csv):
    """Laval test에서 NFoV 입력 기준 물리 지표를 계산합니다."""
    if dgp_csv is not None:
        summarize_dgp(outdir, dgp_csv)
        return
    if checkpoint is None or data is None or split is None:
        raise click.UsageError('--checkpoint, --data, --split이 필요합니다')
    evaluate(checkpoint, data, split, subset, outdir, vfov=vfov, views=views, sr=sr, sr_model=sr_model, inv_steps=inv_steps, tune=tune, tune_steps=tune_steps, tta=tta, limit=limit, seed=seed, w_radius=w_radius)


if __name__ == '__main__':
    main()
