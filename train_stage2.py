"""
Stage 2 학습 스크립트: 물리적 보정 (Physical Calibration)

Stage 1 Generator에 S2R-Adapter를 적용하고 Laval 실측 데이터로 어댑터만 학습합니다.

핵심 구성요소:
- L_phys: 사전 계산한 (w_i, 정답_i) 쌍에서 G(w_i)·s_i를 정답과 비교 (DTAM + PU21, cd/m² 기준)
- L_consist: 같은 w에서 Stage 1 G와 현재 G의 구조 비교
- L_GAN: 랜덤 z 출력의 적대적 손실
- S2R-Adapter: 2-브랜치 구조 (공유 + 전송). r1=1, r2=128

짝은 precompute_inversion.py로 먼저 계산합니다.

사용법:
    python train_stage2.py --stage1_ckpt <pkl> --data <laval> --pairs <dir>/pairs.npz \
        --split data_splits/laval_split.json --outdir ./training-runs-stage2 --batch 8 --batch-gpu 4
"""

import os
import click
import re
import json
import math
import tempfile

# CUDA 환경 설정
from setup_env import setup_cuda_environment
setup_cuda_environment(verbose=False)

import torch
import dnnlib

import legacy
from training import training_loop
from torch_utils import training_stats
from torch_utils import custom_ops
from torch_utils.misc import file_sha1

#----------------------------------------------------------------------------

class UserError(Exception):
    pass

#----------------------------------------------------------------------------

def setup_stage2_training_kwargs(
    # Stage 1 체크포인트와 데이터
    stage1_ckpt: str = None,
    data: str = None,
    pairs: str = None,
    split: str = None,

    # 일반 옵션
    gpus: int = 1,
    snap: int = 25,
    metrics: list = None,
    seed: int = 0,

    # 데이터셋
    subset: int = None,
    tilt_prob: float = 0.0,
    exposure_align: bool = True,
    pair_drop_worst: float = 0.0,

    # 학습 설정
    kimg: int = 1000,
    batch: int = None,
    batch_gpu: int = None,
    gamma: float = None,
    freezed: int = 0,
    resume: str = None,

    # S2R-Adapter 설정
    adapter_r1: int = 1,
    adapter_r2: int = 128,
    init_scale1: float = 1.0,
    init_scale2: float = 1.0,
    learn_scales: bool = False,

    # DTAM 설정
    dtam_t_onset: float = 300.0,
    dtam_t_peak: float = 1000.0,
    dtam_alpha: float = 9.0,
    dtam_gamma: float = 2.0,

    # 손실 가중치
    lambda_phys: float = 1.0,
    lambda_consist: float = 0.5,
    lambda_gan: float = 1.0,

    # 성능 옵션
    workers: int = 4,
    allow_tf32: bool = True,
    nobench: bool = False,
):
    """Stage 2 학습 설정 구성"""
    args = dnnlib.EasyDict()

    if gpus != 1:
        raise UserError('다중 GPU는 지원하지 않습니다. --gpus 1로 실행하세요')

    # ------------------------------------------
    # 입력 검증
    # ------------------------------------------
    for name, path in [('--stage1_ckpt', stage1_ckpt), ('--pairs', pairs), ('--split', split)]:
        if not os.path.isfile(path):
            raise UserError(f'{name}: file not found: {path}')
    if resume is not None and not os.path.isfile(resume):
        raise UserError(f'--resume: file not found: {resume}')

    # 짝은 같은 Stage 1 체크포인트로 계산한 것이어야 합니다.
    meta_path = os.path.join(os.path.dirname(pairs), 'pairs_meta.json')
    if not os.path.isfile(meta_path):
        raise UserError(f'--pairs: {meta_path} not found')
    with open(meta_path, 'rt') as f:
        meta = json.load(f)
    if meta['stage1_sha1'] != file_sha1(stage1_ckpt):
        raise UserError('--pairs가 다른 Stage 1 체크포인트로 계산되었습니다. precompute_inversion.py를 다시 실행하세요.')
    if meta.get('exposure_align', True) != exposure_align:
        raise UserError('--exposure_align 설정이 precompute_inversion.py 실행 때와 다릅니다.')

    with dnnlib.util.open_url(stage1_ckpt) as f:
        stage1 = legacy.load_network_pkl(f)
    res = stage1['G_ema'].img_resolution
    del stage1

    # ------------------------------------------
    # 일반 옵션
    # ------------------------------------------
    args.num_gpus = gpus
    args.image_snapshot_ticks = snap
    args.network_snapshot_ticks = snap
    args.metrics = metrics if metrics is not None else ['physval']
    args.random_seed = seed

    # ------------------------------------------
    # 데이터셋 설정 (Laval Photometric + 사전 계산한 짝)
    # ------------------------------------------
    args.training_set_kwargs = dnnlib.EasyDict(
        class_name='training.dataset.InversionPairDataset',
        path=data,
        pairs=pairs,
        split_json=split,
        split='train',
        drop_worst=pair_drop_worst,
        tilt_prob=tilt_prob,  # 판별자용 실제 이미지에만 적용. L_phys 짝에는 적용하지 않음.
        exposure_align=exposure_align,
        target_height=res,
        target_width=2 * res,
        use_labels=False,
        max_size=None,
        xflip=True,  # 판별자용 실제 이미지에만 적용
    )

    args.data_loader_kwargs = dnnlib.EasyDict(
        pin_memory=True,
        num_workers=workers,
    )
    if workers > 0:
        args.data_loader_kwargs.prefetch_factor = 2

    try:
        training_set = dnnlib.util.construct_class_by_name(**args.training_set_kwargs)
        args.training_set_kwargs.resolution = training_set.resolution
        args.training_set_kwargs.max_size = len(training_set)
        desc = f"stage2-{training_set.name}"
        del training_set
    except IOError as err:
        raise UserError(f'--data: {err}')

    if subset is not None:
        if not 1 <= subset <= args.training_set_kwargs.max_size:
            raise UserError(f'--subset must be between 1 and {args.training_set_kwargs.max_size}')
        desc += f'-subset{subset}'
        args.training_set_kwargs.max_size = subset
        args.training_set_kwargs.random_seed = seed

    # ------------------------------------------
    # Stage 1, S2R-Adapter 설정
    # ------------------------------------------
    args.stage1_pkl = stage1_ckpt
    args.adapter_kwargs = dnnlib.EasyDict(
        r1=adapter_r1,
        r2=adapter_r2,
        init_scale1=init_scale1,
        init_scale2=init_scale2,
    )
    args.learn_scales = learn_scales
    args.freeze_d_layers = freezed
    desc += f'-s2r_r1{adapter_r1}_r2{adapter_r2}'
    if learn_scales:
        desc += '-learnscale'
    if not exposure_align:
        desc += '-noalign'

    # ------------------------------------------
    # 최적화 설정
    # ------------------------------------------
    if batch is None:
        batch = max(2, 8 // gpus)
    args.batch_size = batch
    # 512×1024 학습 메모리를 5090에서 재기 전이라 4장씩 나눠 누적합니다.
    args.batch_gpu = batch_gpu if batch_gpu is not None else math.gcd(batch, 4)

    args.G_opt_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam',
        lr=0.001,
        betas=[0, 0.99],
        eps=1e-8,
    )
    args.D_opt_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam',
        lr=0.002,
        betas=[0, 0.99],
        eps=1e-8,
    )

    # R1 gamma (H×W 픽셀 수 기준)
    if gamma is None:
        gamma = 0.0002 * (res * 2 * res) / batch
    args.loss_kwargs = dnnlib.EasyDict(
        class_name='training.loss.Stage2Loss',
        r1_gamma=gamma,
        lambda_phys=lambda_phys,
        lambda_consist=lambda_consist,
        lambda_gan=lambda_gan,
        dtam_kwargs=dnnlib.EasyDict(T_onset=dtam_t_onset, T_peak=dtam_t_peak, alpha=dtam_alpha, gamma=dtam_gamma),
    )

    args.total_kimg = kimg
    args.ema_kimg = batch * 10 / 32
    args.ema_rampup = None

    desc += f'-dtam{int(dtam_t_onset)}-{int(dtam_t_peak)}-gamma{gamma:g}-kimg{kimg}'

    # ------------------------------------------
    # 재개와 성능 옵션
    # ------------------------------------------
    if resume is not None:
        args.resume_pkl = resume
        desc += '-resume'
    if nobench:
        args.cudnn_benchmark = False
    args.allow_tf32 = allow_tf32

    args.task_name = 'Stage2-HDR-Physical'

    return desc, args

#----------------------------------------------------------------------------

def subprocess_fn(rank, args, temp_dir):
    """각 GPU 프로세스에서 실행되는 함수"""
    dnnlib.util.Logger(
        file_name=os.path.join(args.run_dir, 'log.txt'),
        file_mode='a',
        should_flush=True,
    )

    # 분산 학습 초기화
    if args.num_gpus > 1:
        init_file = os.path.abspath(os.path.join(temp_dir, '.torch_distributed_init'))
        if os.name == 'nt':
            init_method = 'file:///' + init_file.replace('\\', '/')
            torch.distributed.init_process_group(
                backend='gloo',
                init_method=init_method,
                rank=rank,
                world_size=args.num_gpus,
            )
        else:
            init_method = f'file://{init_file}'
            torch.distributed.init_process_group(
                backend='nccl',
                init_method=init_method,
                rank=rank,
                world_size=args.num_gpus,
            )

    # torch_utils 초기화
    sync_device = torch.device('cuda', rank) if args.num_gpus > 1 else None
    training_stats.init_multiprocessing(rank=rank, sync_device=sync_device)
    if rank != 0:
        custom_ops.verbosity = 'none'

    # FP32 기본 dtype 설정
    torch.set_default_dtype(torch.float32)

    # Stage 2 학습 루프
    training_loop.training_loop(rank=rank, **args)

#----------------------------------------------------------------------------

class CommaSeparatedList(click.ParamType):
    name = 'list'

    def convert(self, value, param, ctx):
        if value is None or value.lower() == 'none' or value == '':
            return []
        return value.split(',')

#----------------------------------------------------------------------------

@click.command()
@click.pass_context

# 필수 옵션
@click.option('--stage1_ckpt', help='Stage 1 스냅샷 경로 (필수)', required=True, metavar='PKL')
@click.option('--data', help='Laval Photometric 512×1024 디렉토리 (필수)', required=True, metavar='PATH')
@click.option('--pairs', help='precompute_inversion.py 결과 pairs.npz (필수)', required=True, metavar='NPZ')
@click.option('--split', help='Laval 분할 JSON (필수)', required=True, metavar='JSON')
@click.option('--outdir', help='출력 디렉토리 (필수)', required=True, metavar='DIR')

# 일반 옵션
@click.option('--gpus', help='GPU 개수. 1만 지원 [기본값: 1]', type=int, default=1, metavar='INT')
@click.option('--snap', help='스냅샷 간격 [기본값: 25 ticks]', type=int, default=25, metavar='INT')
@click.option('--metrics', help='메트릭 목록 또는 "none" [기본값: physval]', type=CommaSeparatedList(), default='physval')
@click.option('--seed', help='랜덤 시드 [기본값: 0]', type=int, default=0, metavar='INT')
@click.option('-n', '--dry-run', help='학습 옵션만 출력하고 종료', is_flag=True)

# 데이터셋
@click.option('--subset', help='N개 항목만 사용', type=int, metavar='INT')
@click.option('--tilt_prob', help='판별자용 실제 이미지의 기울기 증강 확률. Stage 1과 같아야 합니다 [기본값: 0]', type=float, default=0.0, metavar='FLOAT')
@click.option('--exposure_align/--no-exposure_align', help='이미지별 노출 정렬 [기본값: True]', default=True)
@click.option('--pair_drop_worst', help='L_phys가 큰 짝을 제외할 비율 [기본값: 0]', type=float, default=0.0, metavar='FLOAT')

# 학습 설정
@click.option('--kimg', help='학습 기간 (kimg) [기본값: 1000]', type=int, default=1000, metavar='INT')
@click.option('--batch', help='배치 크기', type=int, metavar='INT')
@click.option('--batch-gpu', help='한 번에 GPU에 올리는 장수. 나머지는 나눠서 누적 [기본값: 4. --batch가 4의 배수가 아니면 최대공약수]', type=int, metavar='INT')
@click.option('--gamma', help='R1 gamma 오버라이드', type=float, metavar='FLOAT')
@click.option('--freezed', help='고정할 판별자 앞쪽 레이어 수 (Freeze-D) [기본값: 0]', type=int, default=0, metavar='INT')
@click.option('--resume', help='Stage 2 스냅샷에서 재개', type=str, metavar='PKL')

# S2R-Adapter 설정
@click.option('--adapter_r1', help='전송 브랜치 1 rank [기본값: 1]', type=int, default=1, metavar='INT')
@click.option('--adapter_r2', help='전송 브랜치 2 rank [기본값: 128]', type=int, default=128, metavar='INT')
@click.option('--init_scale1', help='scale1 초기값 [기본값: 1.0]', type=float, default=1.0, metavar='FLOAT')
@click.option('--init_scale2', help='scale2 초기값 [기본값: 1.0]', type=float, default=1.0, metavar='FLOAT')
@click.option('--learn_scales', help='scale1, scale2도 학습', is_flag=True)

# DTAM 설정
@click.option('--dtam_t_onset', help='DTAM T_onset (cd/m²) [기본값: 300]', type=float, default=300.0, metavar='FLOAT')
@click.option('--dtam_t_peak', help='DTAM T_peak (cd/m²) [기본값: 1000]', type=float, default=1000.0, metavar='FLOAT')
@click.option('--dtam_alpha', help='DTAM 가중치 증폭 계수 [기본값: 9.0]', type=float, default=9.0, metavar='FLOAT')
@click.option('--dtam_gamma', help='DTAM 곡률 [기본값: 2.0]', type=float, default=2.0, metavar='FLOAT')

# 손실 가중치
@click.option('--lambda_phys', help='Physical Loss 가중치 [기본값: 1.0]', type=float, default=1.0, metavar='FLOAT')
@click.option('--lambda_consist', help='Consistency Loss 가중치 [기본값: 0.5]', type=float, default=0.5, metavar='FLOAT')
@click.option('--lambda_gan', help='GAN Loss 가중치 [기본값: 1.0]', type=float, default=1.0, metavar='FLOAT')

# 성능 옵션
@click.option('--workers', help='DataLoader 워커 수 [기본값: 4]', type=int, default=4, metavar='INT')
@click.option('--nobench', help='cuDNN 벤치마킹 비활성화', is_flag=True)
@click.option('--allow-tf32/--no-allow-tf32', help='convolution과 행렬곱을 TF32로 계산. 값은 FP32로 저장 [기본값: True]', default=True)

def main(ctx, outdir, dry_run, **config_kwargs):
    """
    Stage 2 학습: 물리적 정합성 보정

    Stage 1 Generator에 S2R-Adapter를 적용하고 어댑터만 학습합니다.

    \b
    예시:
        # 짝 사전 계산
        python precompute_inversion.py --stage1_ckpt ./stage1.pkl --data ./data/laval --split data_splits/laval_split.json --outdir ./pairs

        # 학습
        python train_stage2.py --stage1_ckpt ./stage1.pkl --data ./data/laval --pairs ./pairs/pairs.npz --split data_splits/laval_split.json --outdir ./training-runs-stage2

        # 재개
        python train_stage2.py --stage1_ckpt ./stage1.pkl --data ./data/laval --pairs ./pairs/pairs.npz --split data_splits/laval_split.json --outdir ./training-runs-stage2 --resume ./network-snapshot-000100.pkl
    """
    dnnlib.util.Logger(should_flush=True)

    print()
    print('=' * 60)
    print('Stage 2: 물리적 정합성 보정')
    print('=' * 60)
    print()

    # 학습 옵션 설정
    try:
        run_desc, args = setup_stage2_training_kwargs(**config_kwargs)
    except UserError as err:
        ctx.fail(str(err))

    # 출력 디렉토리 설정
    prev_run_dirs = []
    if os.path.isdir(outdir):
        prev_run_dirs = [x for x in os.listdir(outdir) if os.path.isdir(os.path.join(outdir, x))]
    prev_run_ids = [re.match(r'^\d+', x) for x in prev_run_dirs]
    prev_run_ids = [int(x.group()) for x in prev_run_ids if x is not None]
    cur_run_id = max(prev_run_ids, default=-1) + 1
    args.run_dir = os.path.join(outdir, f'{cur_run_id:05d}-{run_desc}')
    assert not os.path.exists(args.run_dir)

    # 옵션 출력
    print('학습 옵션:')
    print(json.dumps(args, indent=2))
    print()
    print(f'출력 디렉토리:      {args.run_dir}')
    print(f'Stage 1 체크포인트: {args.stage1_pkl}')
    print(f'학습 데이터:        {args.training_set_kwargs.path}')
    print(f'학습 기간:          {args.total_kimg} kimg')
    print(f'GPU 개수:           {args.num_gpus}')
    print(f'항목 수:            {args.training_set_kwargs.max_size}')
    print(f'배치 크기:          {args.batch_size} (GPU당 {args.batch_gpu})')
    print(f'노출 정렬:          {args.training_set_kwargs.exposure_align}')
    print()

    # Dry run
    if dry_run:
        print('Dry run 완료; 종료합니다.')
        return

    # 출력 디렉토리 생성
    print('출력 디렉토리 생성 중...')
    os.makedirs(args.run_dir)
    with open(os.path.join(args.run_dir, 'training_options.json'), 'wt') as f:
        json.dump(args, f, indent=2)

    # 학습 시작
    print('프로세스 시작...')
    torch.multiprocessing.set_start_method('spawn')
    with tempfile.TemporaryDirectory() as temp_dir:
        if args.num_gpus == 1:
            subprocess_fn(rank=0, args=args, temp_dir=temp_dir)
        else:
            torch.multiprocessing.spawn(
                fn=subprocess_fn,
                args=(args, temp_dir),
                nprocs=args.num_gpus,
            )

    print()
    print('=' * 60)
    print('Stage 2 학습 완료!')
    print('=' * 60)
    print()
    print(f'체크포인트 위치: {args.run_dir}')
    print()
    print('다음 단계:')
    print('  python inference/validation_pipeline.py --checkpoint <stage2_checkpoint.pkl> --input <nfov_image>')
    print('  python evaluate_physical.py --checkpoint <stage2_checkpoint.pkl> --data <laval_dataset> --split data_splits/laval_split.json --outdir <dir>')
    print()

#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
