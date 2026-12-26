"""
Stage 1 학습 스크립트: 구조 학습 (Structure Learning)

Structured3D, Realsee3D(pseudo-HDR)와 소량의 실사 HDR을 섞어 HDR 파노라마 구조를 학습합니다.
데이터는 data_preprocessing/prepare_stage1.py ingest 결과를 사용합니다.
- DTAM: OFF (비활성화)
- 손실: GAN + R1 + PL
- 정밀도: FP32로 저장, TF32로 계산
- 출력: 합산 후 Softplus (비음수)

사용법:
    python train_stage1.py --data /path/to/stage1_root --outdir ./training-runs-stage1
    python train_stage1.py --data /path/to/stage1_root --outdir ./training-runs-stage1 --gpus 1 --batch 8 --batch-gpu 4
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

from training import training_loop
from torch_utils import training_stats
from torch_utils import custom_ops

#----------------------------------------------------------------------------

class UserError(Exception):
    pass

#----------------------------------------------------------------------------

def setup_stage1_training_kwargs(
    # 일반 옵션
    gpus: int = 1,
    snap: int = 100,
    metrics: list = None,
    seed: int = 0,

    # 데이터셋
    data: str = None,
    subset: int = None,
    mirror: bool = True,
    shares: str = None,
    tilt_prob: float = 0.0,

    # 학습 설정
    res: int = 512,
    output_scale: float = 10.0,
    kimg: int = 10000,
    batch: int = None,
    batch_gpu: int = None,
    gamma: float = None,

    # 재개
    resume: str = None,

    # 성능 옵션
    workers: int = 4,
    allow_tf32: bool = True,
    nobench: bool = False,
):
    """
    Stage 1 학습 설정 구성

    Stage 1 특징:
    - FP32로 저장, TF32로 계산 (FP16은 고휘도가 잘려 쓰지 않음)
    - 합산 후 Softplus (비음수 출력)
    - DTAM 비활성화 (구조 학습에 집중)
    - GAN + R1 + PL 손실. 랜덤 z에는 정답 짝이 없으므로 픽셀 손실은 쓰지 않음
    - ADA 없음 (색, 스케일, 회전 증강은 HDR과 ERP 기하를 해침). yaw 원형 이동은 D.forward가 항상 적용
    """
    args = dnnlib.EasyDict()

    # ------------------------------------------
    # 일반 옵션
    # ------------------------------------------
    if gpus != 1:
        raise UserError('다중 GPU는 지원하지 않습니다. --gpus 1로 실행하세요')
    args.num_gpus = gpus

    assert isinstance(snap, int) and snap >= 1
    args.image_snapshot_ticks = snap
    args.network_snapshot_ticks = snap

    args.metrics = metrics if metrics is not None else []

    assert isinstance(seed, int)
    args.random_seed = seed

    if res & (res - 1) != 0 or res < 16:
        raise UserError('--res must be a power of two')

    # ------------------------------------------
    # 데이터셋 설정
    # ------------------------------------------
    if data is None:
        raise UserError('--data is required')

    args.training_set_kwargs = dnnlib.EasyDict(
        class_name='training.dataset.HDRMixedDataset',
        path=data,
        target_height=res,
        target_width=2 * res,
        use_tilt_augment=(tilt_prob > 0),
        tilt_prob=tilt_prob,
        use_labels=False,
        max_size=None,
        xflip=mirror,
    )
    if shares is not None:
        try:
            args.training_set_kwargs.shares = {key: float(value) for key, value in (item.split('=') for item in shares.split(','))}
        except ValueError:
            raise UserError('--shares must look like structured3d=0.46,realsee=0.46,real=0.08')

    args.data_loader_kwargs = dnnlib.EasyDict(
        pin_memory=True,
        num_workers=workers,
    )
    if workers > 0:
        args.data_loader_kwargs.prefetch_factor = 2

    # 데이터셋 검증
    try:
        training_set = dnnlib.util.construct_class_by_name(**args.training_set_kwargs)
        args.training_set_kwargs.resolution = training_set.resolution
        args.training_set_kwargs.max_size = len(training_set)
        desc = f"stage1-{training_set.name}"
        del training_set
    except IOError as err:
        raise UserError(f'--data: {err}')

    if subset is not None:
        assert isinstance(subset, int)
        if not 1 <= subset <= args.training_set_kwargs.max_size:
            raise UserError(f'--subset must be between 1 and {args.training_set_kwargs.max_size}')
        desc += f'-subset{subset}'
        args.training_set_kwargs.max_size = subset
        args.training_set_kwargs.random_seed = seed

    if mirror:
        desc += '-mirror'

    # ------------------------------------------
    # 모델 설정 (FP16 없음 + Softplus)
    # ------------------------------------------
    desc += f"-{'tf32' if allow_tf32 else 'fp32'}-softplus-res{res}"
    channels_dict = {r: min(32768 // r, 512) for r in [2 ** i for i in range(2, int(round(torch.log2(torch.tensor(float(res))).item())) + 1)]}

    # Generator 설정
    args.G_kwargs = dnnlib.EasyDict(
        class_name='training.networks.Generator',
        z_dim=512,
        w_dim=512,
        mapping_kwargs=dnnlib.EasyDict(num_layers=8),
        synthesis_kwargs=dnnlib.EasyDict(
            # FP16을 쓰지 않음
            num_fp16_res=0,
            conv_clamp=None,
            # HDR 모드 설정
            hdr_mode=True,
            output_scale=output_scale,
            # 채널 설정
            channel_base=32768,
            channel_max=512,
            channels_dict=channels_dict,
        ),
    )

    # Discriminator 설정
    args.D_kwargs = dnnlib.EasyDict(
        class_name='training.networks.Discriminator',
        # FP16을 쓰지 않음
        num_fp16_res=0,
        conv_clamp=None,
        # 채널 설정
        channel_base=32768,
        channel_max=512,
        channels_dict=channels_dict,
        block_kwargs=dnnlib.EasyDict(),
        mapping_kwargs=dnnlib.EasyDict(),
        epilogue_kwargs=dnnlib.EasyDict(mbstd_group_size=4),
    )

    # ------------------------------------------
    # 최적화 설정
    # ------------------------------------------
    if batch is None:
        batch = max(2, 8 // gpus)

    args.batch_size = batch
    # 512×1024에서 2장의 최대 메모리가 6.2GB입니다. 8장은 계산상 약 24GB라 5090에서 확인한 뒤에 올리세요.
    args.batch_gpu = batch_gpu if batch_gpu is not None else math.gcd(batch, 4)

    # 학습률 설정
    args.G_opt_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam',
        lr=0.002,
        betas=[0, 0.99],
        eps=1e-8,
    )
    args.D_opt_kwargs = dnnlib.EasyDict(
        class_name='torch.optim.Adam',
        lr=0.002,
        betas=[0, 0.99],
        eps=1e-8,
    )

    # R1 gamma 설정 (H×W 픽셀 수 기준)
    if gamma is None:
        gamma = 0.0002 * (res * 2 * res) / batch
    args.loss_kwargs = dnnlib.EasyDict(
        class_name='training.loss.StyleGAN2Loss',
        r1_gamma=gamma,
    )

    # 학습 기간
    args.total_kimg = kimg
    args.ema_kimg = batch * 10 / 32
    args.ema_rampup = 0.05

    desc += f'-gamma{gamma:g}'
    desc += f'-kimg{kimg}'

    # ------------------------------------------
    # 재개
    # ------------------------------------------
    if resume is not None:
        args.resume_pkl = resume
        desc += '-resume'

    # ------------------------------------------
    # 성능 옵션
    # ------------------------------------------
    if nobench:
        args.cudnn_benchmark = False

    args.allow_tf32 = allow_tf32

    # 작업 이름
    args.task_name = 'Stage1-HDR-Structure'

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

    # 학습 루프 실행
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
@click.option('--data', help='prepare_stage1.py ingest 출력 경로 (필수)', required=True, metavar='PATH')
@click.option('--outdir', help='출력 디렉토리 (필수)', required=True, metavar='DIR')

# 일반 옵션
@click.option('--gpus', help='GPU 개수. 1만 지원 [기본값: 1]', type=int, default=1, metavar='INT')
@click.option('--snap', help='스냅샷 간격 [기본값: 100 ticks]', type=int, default=100, metavar='INT')
@click.option('--metrics', help='메트릭 목록 또는 "none" [기본값: none]', type=CommaSeparatedList(), default='none')
@click.option('--seed', help='랜덤 시드 [기본값: 0]', type=int, default=0, metavar='INT')
@click.option('-n', '--dry-run', help='학습 옵션만 출력하고 종료', is_flag=True)

# 데이터셋
@click.option('--subset', help='N개 항목만 사용 [기본값: 전체]', type=int, metavar='INT')
@click.option('--mirror/--no-mirror', help='x-flip 증강 [기본값: True]', default=True)
@click.option('--shares', help='소스별 비중 [기본값: structured3d=0.46,realsee=0.46,real=0.08]', type=str, metavar='LIST')
@click.option('--tilt_prob', help='기울기 증강 확률. 켜면 Stage 2의 --tilt_prob도 같은 값으로 맞춰야 합니다 [기본값: 0]', type=float, default=0.0, metavar='FLOAT')

# 학습 설정
@click.option('--res', help='출력 높이. 너비는 2배 [기본값: 512]', type=int, default=512, metavar='INT')
@click.option('--output_scale', help='G 출력 배율 [기본값: 10]', type=float, default=10.0, metavar='FLOAT')
@click.option('--kimg', help='학습 기간 (kimg) [기본값: 10000]', type=int, default=10000, metavar='INT')
@click.option('--batch', help='배치 크기 [기본값: GPU에 맞게 자동]', type=int, metavar='INT')
@click.option('--batch-gpu', help='한 번에 GPU에 올리는 장수. 나머지는 나눠서 누적 [기본값: 4. --batch가 4의 배수가 아니면 최대공약수]', type=int, metavar='INT')
@click.option('--gamma', help='R1 gamma 오버라이드', type=float, metavar='FLOAT')

# 재개
@click.option('--resume', help='스냅샷에서 재개 (kimg와 옵티마이저 상태 포함)', type=str, metavar='PKL')

# 성능 옵션
@click.option('--workers', help='DataLoader 워커 수 [기본값: 4]', type=int, default=4, metavar='INT')
@click.option('--nobench', help='cuDNN 벤치마킹 비활성화', is_flag=True)
@click.option('--allow-tf32/--no-allow-tf32', help='convolution과 행렬곱을 TF32로 계산. 값은 FP32로 저장 [기본값: True]', default=True)

def main(ctx, outdir, dry_run, **config_kwargs):
    """
    Stage 1 학습: HDR 파노라마 구조 학습

    pseudo-HDR 합성 파노라마와 실사 HDR을 섞어 기본 구조를 학습합니다.
    FP32로 저장하고 TF32로 계산하며, Softplus 출력을 사용합니다.

    \b
    예시:
        # 기본 학습 (1 GPU)
        python train_stage1.py --data ./data/stage1_root --outdir ./training-runs-stage1

        # 배치 8, 마이크로배치 4
        python train_stage1.py --data ./data/stage1_root --outdir ./training-runs-stage1 --batch 8 --batch-gpu 4

        # 스냅샷에서 재개
        python train_stage1.py --data ./data/stage1_root --outdir ./training-runs-stage1 --resume ./network-snapshot-000400.pkl
    """
    dnnlib.util.Logger(should_flush=True)

    # Stage 1 정보 출력
    print()
    print('=' * 60)
    print('Stage 1: HDR 파노라마 구조 학습')
    print('=' * 60)
    print()
    print('특징:')
    print('  - 데이터셋: Structured3D, Realsee3D (pseudo-HDR) + 실사 HDR')
    print('  - 정밀도: FP32로 저장, ' + ('TF32로 계산' if config_kwargs['allow_tf32'] else 'FP32로 계산'))
    print('  - 출력: 합산 후 Softplus (비음수)')
    print('  - DTAM: OFF (비활성화)')
    print('  - 손실: GAN + R1 + PL')
    print()

    # 학습 옵션 설정
    try:
        run_desc, args = setup_stage1_training_kwargs(**config_kwargs)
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
    print(f'출력 디렉토리:   {args.run_dir}')
    print(f'학습 데이터:     {args.training_set_kwargs.path}')
    print(f'학습 기간:       {args.total_kimg} kimg')
    print(f'GPU 개수:        {args.num_gpus}')
    print(f'항목 수:         {args.training_set_kwargs.max_size}')
    print(f'해상도:          {args.training_set_kwargs.resolution}')
    print(f'배치 크기:       {args.batch_size} (GPU당 {args.batch_gpu})')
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

    # Stage 1 설정 저장
    stage1_config = {
        'stage': 1,
        'description': 'Structure Learning with mixed pseudo-HDR and real HDR panoramas',
        'fp32': True,
        'allow_tf32': args.allow_tf32,
        'activation': 'softplus',
        'dtam_enabled': False,
        'loss_components': ['gan', 'r1', 'pl'],
    }
    with open(os.path.join(args.run_dir, 'stage1_config.json'), 'wt') as f:
        json.dump(stage1_config, f, indent=2)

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
    print('Stage 1 학습 완료!')
    print('=' * 60)
    print()
    print(f'체크포인트 위치: {args.run_dir}')
    print()
    print('다음 단계:')
    print('  python precompute_inversion.py --stage1_ckpt <stage1_checkpoint.pkl> --data <laval_dataset> --split data_splits/laval_split.json --outdir <pairs_dir>')
    print('  python train_stage2.py --stage1_ckpt <stage1_checkpoint.pkl> --data <laval_dataset> --pairs <pairs_dir>/pairs.npz --split data_splits/laval_split.json --outdir <outdir>')
    print()

#----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
