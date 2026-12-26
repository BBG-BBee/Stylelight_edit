"""
물리적 정합성 평가

Laval test 파노라마에서 NFoV 입력을 시뮬레이션하고, 입력만으로 추정한 파노라마를 정답과 비교합니다.
s도 NFoV만으로 구하므로 ΔEv는 정답을 보지 않은 절대 오차입니다. 정답의 바닥 결손은 예측에도 같이 적용합니다.

추론은 입력 영역을 입력값으로 덮어쓰는데, 평가의 입력은 정답에서 잘라낸 것입니다. 모델이 직접 만든 결과도 볼 수 있도록
덮어쓴 뒤의 지표와 덮어쓰기 전의 지표(_model)를 함께 냅니다.

결과:
    <outdir>/pred/*.hdr, <outdir>/gt/*.hdr   evalglare 입력 (fisheye, 179 계수 반영)
    <outdir>/pred_model/*.hdr                덮어쓰기 전의 모델 출력
    <outdir>/metrics.csv                     이미지×방향별 지표. 같은 outdir로 다시 실행하면 이어서 계산
    <outdir>/settings.json                   평가 설정. 다르면 같은 outdir로 이어서 계산하지 않음
    <outdir>/summary.json                    분할별 요약과 한계
    <outdir>/run_evalglare.sh                evalglare 실행 예시 (사용자가 실행)

사용법:
    python evaluate_physical.py --checkpoint <pkl> --data <laval> --split data_splits/laval_split.json --subset test \
        --outdir <dir> --vfov 58.9 --views 4 --sr swinir --sr_model <pth>
    # evalglare 실행 후 name,dgp_pred,dgp_gt[,dgp_pred_model] 형식의 CSV로 DGP 차이와 등급 정확도 집계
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

from inference.validation_pipeline import FISHEYE_VIEW, TUNE_STEPS, ValidationPipeline
from metrics.physical_metrics import PhysicalMetrics
from torch_utils.misc import file_sha1
from training.dataset import presence_mask
from utils.hdr_utils import erp_to_nfov, log_domain_resize, read_hdr_cdm2

LIMITATIONS = (
    '입력 영역 밖의 Ev(Laval 중앙값 72%, 23mm 4:3의 수직 화각 58.9°)는 모델 예측이라 절대 휘도가 보장되지 않는다. '
    '구조 정보 없이 입력 Ev와 노출만으로 추정한 기준 오차는 |ΔEv| 중앙값 32.5~38.2%이다. '
    '정답 Laval은 로그 도메인 리사이즈로 만들어졌다. 전체 해상도 이상치 56장 측정에서 선형 면적 평균 대비 '
    'Ev -6.34%(잡음을 줄여도 -4.46%), 눈부심 구간 에너지 유지율 0.697이었고, 이 편향은 ΔEv에 드러나지 않는다.'
)


PRED_FIELDS = ['ev_pred', 'delta_ev_rel', 'delta_ev_signed', 'rmse_transition', 'rmse_transition_pred', 'rmse_background', 'rmse_glare',
               'peak_error_rel', 'pu21_psnr', 'hist_intersection']
METRIC_FIELDS = ['name', 'image', 'view', 'yaw', 'selected', 'ev_gt', *PRED_FIELDS, 'log_s', *(f'{key}_model' for key in PRED_FIELDS)]
DGP_MIN_EV = 380.0  # lx. DGP는 이보다 밝은 주광 환경에서 만든 지표라 따로 집계합니다.


def read_metric_rows(path):
    """이미 계산한 행을 읽습니다. 끊긴 마지막 행은 버립니다."""
    if not os.path.isfile(path):
        return []
    with open(path, 'rt', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is not None and list(reader.fieldnames) != METRIC_FIELDS:
            raise ValueError(f'{path}의 열이 지금 버전과 다릅니다. --outdir을 새로 지정하세요.')
        rows = [row for row in reader if None not in row.values()]
    for row in rows:
        for key in METRIC_FIELDS[2:]:
            row[key] = int(row[key]) if key == 'view' else row[key] == 'True' if key == 'selected' else float(row[key])
    return rows


def check_settings(outdir, settings, has_rows):
    """계산한 행이 있으면 같은 설정인지 확인하고, 없으면 설정을 기록합니다. 다른 모델의 수치가 새 결과로 보고되는 것을 막습니다."""
    path = os.path.join(outdir, 'settings.json')
    if not has_rows:
        with open(path, 'wt') as f:
            json.dump(settings, f, indent=1, ensure_ascii=False)
        return
    if not os.path.isfile(path):
        raise ValueError(f'{outdir}에 설정 기록(settings.json)이 없는 결과가 있습니다. --outdir을 새로 지정하세요.')
    with open(path, 'rt') as f:
        previous = json.load(f)
    changed = [f'{key} {previous.get(key)} → {value}' for key, value in settings.items() if previous.get(key) != value]
    if changed:
        raise ValueError(f"{outdir}는 다른 설정의 결과입니다 ({', '.join(changed)}). --outdir을 새로 지정하세요.")


def pred_metrics(metrics, pred, gt, valid, yaw):
    ev = metrics.delta_ev(pred, gt, projection='equirect', valid=valid, yaw=yaw)
    rmse = metrics.rmse_transition_zone(pred, gt, valid)
    return ev['gt_ev'], dict(
        ev_pred=ev['pred_ev'], delta_ev_rel=ev['delta_ev_rel'], delta_ev_signed=ev['delta_ev_signed'],
        rmse_transition=rmse['rmse_transition'], rmse_transition_pred=rmse['rmse_transition_pred'],
        rmse_background=rmse['rmse_background'], rmse_glare=rmse['rmse_glare'],
        peak_error_rel=metrics.peak_luminance_accuracy(pred, gt, valid=valid)['peak_error_rel'],
        pu21_psnr=metrics.pu21_psnr(pred, gt, valid)['pu21_psnr'],
        hist_intersection=metrics.luminance_histogram_similarity(pred, gt, valid=valid)['histogram_intersection'])


def aggregate(rows, suffix=''):
    """suffix='_model'이면 입력 영역을 덮어쓰기 전의 지표를 요약합니다."""
    def stat(key):
        key += suffix
        values = np.array([row[key] for row in rows if row[key] is not None and not (isinstance(row[key], float) and math.isnan(row[key]))], dtype=np.float64)
        return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)), count=int(values.size)) if values.size else dict(median=None, p90=None, count=0)
    summary = {key: stat(key) for key in ('delta_ev_rel', 'delta_ev_signed', 'rmse_transition', 'rmse_transition_pred', 'rmse_background', 'rmse_glare', 'peak_error_rel', 'pu21_psnr', 'hist_intersection')}
    errors = np.array([row['delta_ev_rel' + suffix] for row in rows if not math.isnan(row['delta_ev_rel' + suffix])])
    summary['within_10_percent'] = float((errors < 10).mean()) if errors.size else None
    return summary


def evaluate(checkpoint, data, split, subset, outdir, vfov=58.9, views=4, sr='swinir', sr_model=None, tune='none', tune_steps=None,
             inv_steps=450, tta=False, limit=None, device=None, lambda_struct=1.0, seed=0, w_radius=1.0):
    device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')
    # 이 설정이 없으면 GPU 연산의 미세한 차이가 Adam을 거치며 커져, 같은 시드에서도 log_s가 약 0.1까지 벌어집니다.
    torch.backends.cudnn.deterministic = True
    metrics_path = os.path.join(outdir, 'metrics.csv')
    rows = read_metric_rows(metrics_path)
    os.makedirs(outdir, exist_ok=True)
    # --limit은 뒤에 이미지를 더하는 것이라 달라도 됩니다. --views는 방향의 각도가 바뀌므로 같아야 합니다.
    check_settings(outdir, dict(
        checkpoint_sha1=file_sha1(checkpoint) if os.path.isfile(checkpoint) else checkpoint, subset=subset, vfov=vfov, views=views,
        sr=sr, sr_model=os.path.basename(sr_model) if sr == 'swinir' and sr_model else None, inv_steps=inv_steps, w_radius=w_radius, tune=tune,
        tune_steps=tune_steps if tune_steps is not None else TUNE_STEPS['adapter' if tta else tune], tta=tta, lambda_struct=lambda_struct, seed=seed), bool(rows))
    pipeline = ValidationPipeline.from_checkpoint(checkpoint, sr=sr, sr_model_path=sr_model, device=device)
    metrics = PhysicalMetrics()
    height = pipeline.G.img_resolution

    with open(split, 'rt') as f:
        split_data = json.load(f)
    names = split_data[subset][:limit]
    if not names:
        raise ValueError(f'분할 {subset}에 이미지가 없습니다: {split}')
    selected = set(split_data.get('test_selected', []))
    for folder in ('pred', 'pred_model', 'gt'):
        os.makedirs(os.path.join(outdir, folder), exist_ok=True)

    # 끊겨도 같은 outdir로 다시 실행하면 이어서 계산합니다.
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
                pred, model = result['panorama'] * valid, result['panorama_model'] * valid
                ev_gt, scores = pred_metrics(metrics, pred, gt_tensor, valid, yaw)
                _ev_gt, model_scores = pred_metrics(metrics, model, gt_tensor, valid, yaw)

                for folder, image in (('pred', pred), ('pred_model', model), ('gt', gt_tensor * valid)):
                    pipeline.save_radiance_hdr(pipeline.to_fisheye(image, yaw)['fisheye'], os.path.join(outdir, folder, stem + '.hdr'))

                row = dict(name=stem, image=name, view=view, yaw=yaw, selected=name in selected, ev_gt=ev_gt, **scores,
                           log_s=float(result['log_s'][0]), **{f'{key}_model': value for key, value in model_scores.items()})
                rows.append(row)
                writer.writerow(row)
                metrics_file.flush()
                print(f"{stem}: Ev 정답 {ev_gt:.1f} lx, 예측 {scores['ev_pred']:.1f} lx, ΔEv {scores['delta_ev_rel']:.1f}% (덮어쓰기 전 {model_scores['delta_ev_rel']:.1f}%)", flush=True)

    summary = dict(checkpoint=checkpoint, subset=subset, vfov=vfov, views=views, sr=sr, tune=tune, tta=tta, w_radius=w_radius, num_images=len({row['image'] for row in rows}), all=aggregate(rows), all_model=aggregate(rows, '_model'), limitations=LIMITATIONS)
    selected_rows = [row for row in rows if row['selected']]
    if selected_rows:
        summary['test_selected'] = aggregate(selected_rows)
        summary['test_selected_model'] = aggregate(selected_rows, '_model')
    with open(os.path.join(outdir, 'summary.json'), 'wt') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)

    with open(os.path.join(outdir, 'run_evalglare.sh'), 'wt') as f:
        f.write('#!/bin/sh\n# evalglare 출력에서 DGP를 모아 name,dgp_pred,dgp_gt[,dgp_pred_model] 형식의 CSV로 저장한 뒤 evaluate_physical.py --dgp_csv로 집계합니다.\n')
        for row in rows:
            f.write(''.join(f"evalglare {FISHEYE_VIEW} {folder}/{row['name']}.hdr\n" for folder in ('pred', 'gt', 'pred_model')))
    print(json.dumps(dict(all=summary['all'], all_model=summary['all_model']), indent=1, ensure_ascii=False))
    return summary


def dgp_stats(pred, gt):
    """DGP 차이(주 지표)와 등급 정확도. majority_accuracy는 정답에 가장 많은 등급만 답했을 때의 정확도입니다."""
    result = PhysicalMetrics().dgp_class_accuracy(pred, gt)
    pairs = np.array([(p, g) for p, g in zip(pred, gt) if p >= 0 and g >= 0], dtype=np.float64).reshape(-1, 2)
    diff = pairs[:, 0] - pairs[:, 1]
    result['dgp_diff'] = dict(abs_median=float(np.median(np.abs(diff))), abs_p90=float(np.percentile(np.abs(diff), 90)), signed_median=float(np.median(diff))) if diff.size else None
    counts = [sum(row.values()) for row in result['confusion_matrix'].values()]
    result['majority_accuracy'] = max(counts) / sum(counts) * 100 if sum(counts) else None
    return result


def summarize_dgp(outdir, dgp_csv):
    """evalglare 결과를 집계합니다. dgp_pred_model 열이 있으면 덮어쓰기 전의 결과도 냅니다."""
    with open(dgp_csv, 'rt', newline='') as f:
        rows = list(csv.DictReader(f))
    ev = {row['name']: row['ev_gt'] for row in read_metric_rows(os.path.join(outdir, 'metrics.csv'))}
    missing = [row['name'] for row in rows if row['name'] not in ev]
    if missing:
        raise ValueError(f'metrics.csv에 없는 이름이 있습니다. --outdir이 평가한 폴더인지 확인하세요: {missing[:3]}')
    bright = [row for row in rows if ev[row['name']] >= DGP_MIN_EV]

    def stats(column):
        read = lambda group, key: [float(row[key]) for row in group]
        return dict(dgp_stats(read(rows, column), read(rows, 'dgp_gt')), bright=dgp_stats(read(bright, column), read(bright, 'dgp_gt')))

    result = dict(stats('dgp_pred'), bright_min_ev=DGP_MIN_EV)
    if rows and 'dgp_pred_model' in rows[0]:
        result['model'] = stats('dgp_pred_model')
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
@click.option('--vfov', type=float, default=58.9, help='수직 화각 (도). 입력은 4:3으로 자름 [기본값: 58.9, 23mm]')
@click.option('--views', type=int, default=4, help='이미지당 시선 방향 수 [기본값: 4]')
@click.option('--sr', type=click.Choice(['swinir', 'bicubic', 'none']), default='swinir', help='초해상도 방식 [기본값: swinir]')
@click.option('--sr_model', default=None, help='SwinIR 가중치 경로')
@click.option('--inv_steps', type=int, default=450, help='Inversion 스텝 수 [기본값: 450]')
@click.option('--w_radius', type=float, default=1.0, help='w와 W 평균의 거리 상한, w_std 단위 [기본값: 1.0]')
@click.option('--tune', type=click.Choice(['none', 'adapter', 'all', 'pti']), default='none', help='입력에 맞춘 튜닝. pti는 StyleLight의 원래 방식 [기본값: none]')
@click.option('--tune_steps', type=int, default=None, help='튜닝 스텝 수 [기본값: pti 350, 나머지 100]')
@click.option('--tta', is_flag=True, help='Test-Time Adaptation 사용')
@click.option('--limit', type=int, default=None, help='이미지 수 제한')
@click.option('--seed', type=int, default=0, help='랜덤 시드 [기본값: 0]')
@click.option('--dgp_csv', default=None, help='evalglare 결과 CSV (name,dgp_pred,dgp_gt[,dgp_pred_model]). 지정하면 DGP 차이와 등급 정확도만 집계')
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
