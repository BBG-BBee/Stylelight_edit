# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import os
import time
import copy
import json
import pickle
import psutil
import PIL.Image
import numpy as np
import torch
import dnnlib
from torch_utils import misc
from torch_utils import training_stats
from torch_utils.ops import conv2d_gradfix
from torch_utils.ops import grid_sample_gradfix

import legacy
from metrics import metric_main
from . import tonemapping
from . import s2r_adapter
#----------------------------------------------------------------------------

def setup_snapshot_image_grid(training_set, random_seed=0):
    """
    학습 중간에 생성된 이미지를 저장하기 위한 이미지 그리드를 설정합니다.
    """
    rnd = np.random.RandomState(random_seed)
    gw = np.clip(7680 // training_set.image_shape[2], 7, 32)
    gh = np.clip(4320 // training_set.image_shape[1], 4, 32)

    # 학습 샘플 중 무작위 부분집합을 보여줍니다.
    all_indices = list(range(len(training_set)))
    rnd.shuffle(all_indices)
    grid_indices = [all_indices[i % len(all_indices)] for i in range(gw * gh)]

    # 데이터를 로드합니다.
    items = [training_set[i] for i in grid_indices]
    return (gw, gh), np.stack([item[0] for item in items]), np.stack([item[1] for item in items])

#----------------------------------------------------------------------------

def save_image_grid(img, fname, grid_size):
    """
    HDR 이미지 그리드를 이미지별 노출 정규화 톤매핑으로 저장합니다. 모니터링 전용입니다.
    """
    img = tonemapping.hdr_to_uint8(torch.from_numpy(np.asarray(img, dtype=np.float32))).numpy()
    gw, gh = grid_size
    _N, C, H, W = img.shape
    img = img.reshape(gh, gw, C, H, W)
    img = img.transpose(0, 3, 1, 4, 2)
    img = img.reshape(gh * H, gw * W, C)
    PIL.Image.fromarray(img, 'RGB').save(fname)

def luminance_summary(img):
    """이미지 묶음의 휘도 분포를 요약합니다 (cd/m²)."""
    img = np.asarray(img, dtype=np.float32)
    lum = 0.2126 * img[:, 0] + 0.7152 * img[:, 1] + 0.0722 * img[:, 2]
    p50, p99, p999 = np.percentile(lum, [50, 99, 99.9])
    return f'median {p50:.3g} p99 {p99:.3g} p99.9 {p999:.3g} max {lum.max():.3g} negative {(lum < 0).mean():.3g}'

#----------------------------------------------------------------------------

def training_loop(
    run_dir                 = '.',      # Output directory.
    training_set_kwargs     = {},       # Options for training set.
    data_loader_kwargs      = {},       # Options for torch.utils.data.DataLoader.
    G_kwargs                = {},       # Options for generator network.
    D_kwargs                = {},       # Options for discriminator network.
    G_opt_kwargs            = {},       # Options for generator optimizer.
    D_opt_kwargs            = {},       # Options for discriminator optimizer.
    augment_kwargs          = None,     # Options for augmentation pipeline. None = disable.
    loss_kwargs             = {},       # Options for loss function.
    metrics                 = [],       # Metrics to evaluate during training.
    random_seed             = 0,        # Global random seed.
    num_gpus                = 1,        # Number of GPUs participating in the training.
    rank                    = 0,        # Rank of the current process in [0, num_gpus[.
    batch_size              = 4,        # Total batch size for one training iteration. Can be larger than batch_gpu * num_gpus.
    batch_gpu               = 4,        # Number of samples processed at a time by one GPU.
    ema_kimg                = 10,       # Half-life of the exponential moving average (EMA) of generator weights.
    ema_rampup              = None,     # EMA ramp-up coefficient.
    G_reg_interval          = 4,        # How often to perform regularization for G? None = disable lazy regularization.
    D_reg_interval          = 16,       # How often to perform regularization for D? None = disable lazy regularization.
    augment_p               = 0,        # Initial value of augmentation probability.
    ada_target              = None,     # ADA target value. None = fixed p.
    ada_interval            = 4,        # How often to perform ADA adjustment?
    ada_kimg                = 500,      # ADA adjustment speed, measured in how many kimg it takes for p to increase/decrease by one unit.
    total_kimg              = 25000,    # Total length of the training, measured in thousands of real images.
    kimg_per_tick           = 4,        # Progress snapshot interval.
    image_snapshot_ticks    = 50,       # How often to save image snapshots? None = disable.
    network_snapshot_ticks  = 50,       # How often to save network snapshots? None = disable.
    resume_pkl              = None,     # Network pickle to resume training from.
    cudnn_benchmark         = True,     # Enable torch.backends.cudnn.benchmark?
    allow_tf32              = False,    # Enable torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32?
    abort_fn                = None,     # Callback function for determining whether to abort training. Must return consistent results across ranks.
    progress_fn             = None,     # Callback function for updating training progress. Called for all ranks.
    task_name               = None,
    stage1_pkl              = None,     # Stage 2: Stage 1 network pickle. None = Stage 1 training.
    adapter_kwargs          = None,     # Stage 2: Options for apply_s2r_adapter_to_generator.
    learn_scales            = False,    # Stage 2: Train scale1 and scale2 together with the adapters?
    freeze_d_layers         = 0,        # Stage 2: Number of leading discriminator layers to keep fixed (Freeze-D).
):
    """
    메인 학습 루프 함수입니다.
    데이터 로딩, 네트워크 초기화, 그리고 반복적인 학습 단계(Phases) 실행을 담당합니다.
    효율성을 위해 정규화(R1, Path Length)는 매 스텝마다 하지 않고 설정된 간격(Lazy Regularization)에 따라 수행합니다.

    stage1_pkl을 주면 Stage 2로 동작합니다. Stage 1 G의 동결 사본을 기준으로 두고,
    G와 G_ema에 S2R-Adapter를 적용한 뒤 어댑터 파라미터만 학습합니다.
    """
    # 초기화.
    start_time = time.time()
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda', rank) if use_cuda else torch.device('cpu')
    np.random.seed(random_seed * num_gpus + rank)
    torch.manual_seed(random_seed * num_gpus + rank)
    torch.backends.cudnn.benchmark = cudnn_benchmark    # 학습 속도 향상.
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32  # PyTorch가 matmul에 내부적으로 tf32를 사용하도록 허용
    torch.backends.cudnn.allow_tf32 = allow_tf32        # PyTorch가 convolutions에 내부적으로 tf32를 사용하도록 허용
    conv2d_gradfix.enabled = True                       # 학습 속도 향상.
    grid_sample_gradfix.enabled = True                  # augmentation pipe 관련 에러 방지.
    is_stage2 = (stage1_pkl is not None)

    # 재개할 스냅샷 로드.
    resume_data = None
    cur_nimg = 0
    cur_tick = 0
    batch_idx = 0
    if resume_pkl is not None:
        if rank == 0:
            print(f'Resuming from "{resume_pkl}"')
        with dnnlib.util.open_url(resume_pkl) as f:
            resume_data = legacy.load_network_pkl(f)
        cur_nimg = resume_data.get('cur_nimg', 0)
        cur_tick = resume_data.get('cur_tick', 0)
        batch_idx = resume_data.get('batch_idx', 0)

    # 학습 데이터셋 로드.
    if rank == 0:
        print('Loading training set...')
        print('training_set_kwargs:',training_set_kwargs)
    training_set = dnnlib.util.construct_class_by_name(**training_set_kwargs) # training.dataset.Dataset의 서브클래스
    if hasattr(training_set, 'get_sample_weights'):
        training_set_sampler = misc.WeightedInfiniteSampler(training_set.get_sample_weights(), rank=rank, num_replicas=num_gpus, seed=random_seed + cur_nimg)
    else:
        training_set_sampler = misc.InfiniteSampler(dataset=training_set, rank=rank, num_replicas=num_gpus, seed=random_seed + cur_nimg)
    training_set_iterator = iter(torch.utils.data.DataLoader(dataset=training_set, sampler=training_set_sampler, batch_size=batch_size//num_gpus, **data_loader_kwargs))
    if rank == 0:
        print()
        print('Num images: ', len(training_set))
        print('Image shape:', training_set.image_shape)
        print('Label shape:', training_set.label_shape)
        if hasattr(training_set, 'sampling_report'):
            print('Sampling:   ', training_set.sampling_report())
        print()

    # 네트워크 구성.
    if rank == 0:
        print('Constructing networks...')
    G_stage1 = None
    if is_stage2:
        with dnnlib.util.open_url(stage1_pkl) as f:
            stage1_data = legacy.load_network_pkl(f)
        G_stage1 = copy.deepcopy(stage1_data['G_ema']).eval().requires_grad_(False).to(device)
        G = copy.deepcopy(stage1_data['G_ema']).train().requires_grad_(False)
        D = copy.deepcopy(stage1_data['D']).train().requires_grad_(False).to(device)
        torch.manual_seed(random_seed) # 어댑터 초기값은 모든 rank에서 같아야 합니다.
        s2r_adapter.apply_s2r_adapter_to_generator(G, **adapter_kwargs)
        s2r_adapter.freeze_non_adapter_parameters(G)
        if learn_scales:
            s2r_adapter.make_scales_learnable(G)
        G = G.requires_grad_(False).to(device)
        G.mapping.eval()
        torch.manual_seed(random_seed * num_gpus + rank)
        del stage1_data
    else:
        common_kwargs = dict(c_dim=training_set.label_dim, img_resolution=training_set.resolution, img_channels=3)
        G = dnnlib.util.construct_class_by_name(**G_kwargs, **common_kwargs, rank=rank).train().requires_grad_(False).to(device) # torch.nn.Module의 서브클래스
        D = dnnlib.util.construct_class_by_name(**D_kwargs, **common_kwargs).train().requires_grad_(False).to(device) # torch.nn.Module의 서브클래스
    G_ema = copy.deepcopy(G).eval()

    # 기존 스냅샷에서 재개.
    if (resume_data is not None) and (rank == 0):
        for name, module in [('G', G), ('D', D), ('G_ema', G_ema)]:
            misc.copy_params_and_buffers(resume_data[name], module, require_all=False)

    # 증강(Augmentation) 설정.
    if rank == 0:
        print('Setting up augmentation...')
    augment_pipe = None
    ada_stats = None
    if (augment_kwargs is not None) and (augment_p > 0 or ada_target is not None):
        augment_pipe = dnnlib.util.construct_class_by_name(**augment_kwargs).train().requires_grad_(False).to(device) # torch.nn.Module의 서브클래스
        augment_pipe.p.copy_(torch.as_tensor(augment_p))
        if ada_target is not None:
            ada_stats = training_stats.Collector(regex='Loss/signs/real')
        if (resume_data is not None) and (resume_data['augment_pipe'] is not None):
            misc.copy_params_and_buffers(resume_data['augment_pipe'], augment_pipe, require_all=False)

    # 학습 대상 파라미터.
    G_params = s2r_adapter.get_s2r_adapter_parameters(G) if is_stage2 else list(G.parameters())
    D_params = list(D.parameters())
    if freeze_d_layers > 0:
        frozen_prefixes = tuple(f'b{res}.' for res in D.block_resolutions if getattr(D, f'b{res}').first_layer_idx + getattr(D, f'b{res}').num_layers <= freeze_d_layers)
        D_params = [p for name, p in D.named_parameters() if not name.startswith(frozen_prefixes)]
    trainable_ids = {id(p) for p in G_params + D_params}

    # GPU 분산 처리.
    if rank == 0:
        print(f'Distributing across {num_gpus} GPUs...')
    ddp_modules = dict()
    for name, module in [('G_mapping', G.mapping), ('G_synthesis', G.synthesis), ('D', D), (None, G_ema), ('augment_pipe', augment_pipe)]:
        if (num_gpus > 1) and (module is not None) and len(list(module.parameters())) != 0:
            module.requires_grad_(False)
            params = [p for p in module.parameters() if id(p) in trainable_ids] or list(module.parameters())
            for p in params:
                p.requires_grad_(True)
            module = torch.nn.parallel.DistributedDataParallel(module, device_ids=[device], broadcast_buffers=False)
            module.requires_grad_(False)
        if name is not None:
            ddp_modules[name] = module

    # 학습 단계 설정.
    if rank == 0:
        print('Setting up training phases...')
    loss_extra = dict(G_stage1=G_stage1) if is_stage2 else dict()
    loss = dnnlib.util.construct_class_by_name(device=device, **ddp_modules, **loss_extra, **loss_kwargs) # training.loss.Loss의 서브클래스
    if (resume_data is not None) and hasattr(loss, 'pl_mean'):
        loss.pl_mean.copy_(torch.as_tensor(resume_data.get('pl_mean', 0.0), device=device))

    phases = []
    optimizers = dict()
    for name, module, params, opt_kwargs, reg_interval in [('G', G, G_params, G_opt_kwargs, None if is_stage2 else G_reg_interval), ('D', D, D_params, D_opt_kwargs, D_reg_interval)]:
        opt_kwargs = dnnlib.EasyDict(opt_kwargs, betas=[float(beta) for beta in opt_kwargs['betas']]) # 최신 torch는 정수와 실수가 섞인 betas를 거부합니다.
        if reg_interval is None:
            opt = dnnlib.util.construct_class_by_name(params=params, **opt_kwargs) # torch.optim.Optimizer의 서브클래스
            phases += [dnnlib.EasyDict(name=name+'both', module=module, params=params, opt=opt, interval=1)]
        else: # 게으른 정규화 (Lazy regularization).
            mb_ratio = reg_interval / (reg_interval + 1)
            opt_kwargs.lr = opt_kwargs.lr * mb_ratio
            opt_kwargs.betas = [beta ** mb_ratio for beta in opt_kwargs.betas]
            opt = dnnlib.util.construct_class_by_name(params, **opt_kwargs) # torch.optim.Optimizer의 서브클래스
            phases += [dnnlib.EasyDict(name=name+'main', module=module, params=params, opt=opt, interval=1)]
            phases += [dnnlib.EasyDict(name=name+'reg', module=module, params=params, opt=opt, interval=reg_interval)]
        optimizers[name] = opt
    for phase in phases:
        phase.start_event = None
        phase.end_event = None
        phase.timed = False # 이번 틱에서 두 이벤트가 모두 기록됐는지 여부.
        if (rank == 0) and use_cuda:
            phase.start_event = torch.cuda.Event(enable_timing=True)
            phase.end_event = torch.cuda.Event(enable_timing=True)

    # 옵티마이저 상태 복원. 같은 시점의 스냅샷일 때만 복원합니다.
    if resume_data is not None:
        state_path = os.path.join(os.path.dirname(resume_pkl), 'latest-state.pt')
        if os.path.isfile(state_path):
            state = torch.load(state_path, map_location=device, weights_only=True)
            if state['cur_nimg'] == cur_nimg:
                for name, opt in optimizers.items():
                    opt.load_state_dict(state[name])
            elif rank == 0:
                print(f'latest-state.pt의 시점({state["cur_nimg"]})이 스냅샷({cur_nimg})과 달라 옵티마이저 상태를 복원하지 않습니다.')
    del resume_data # 메모리 절약

    # 샘플 이미지 내보내기.
    grid_size = None
    grid_z = None
    grid_c = None
    if rank == 0:
        print('Exporting sample images...')
        grid_size, images, labels = setup_snapshot_image_grid(training_set=training_set)
        save_image_grid(images, os.path.join(run_dir, 'reals.png'), grid_size=grid_size)
        print('Real luminance:', luminance_summary(images))
        grid_z = torch.randn([labels.shape[0], G.z_dim], device=device).split(batch_gpu)
        grid_c = torch.from_numpy(labels).to(device).split(batch_gpu)
        images = torch.cat([G_ema(z=z, c=c, noise_mode='const').cpu() for z, c in zip(grid_z, grid_c)]).numpy()
        save_image_grid(images, os.path.join(run_dir, 'fakes_init.png'), grid_size=grid_size)
        print('Fake luminance:', luminance_summary(images))

    # 로그 초기화.
    if rank == 0:
        print('Initializing logs...')
    stats_collector = training_stats.Collector(regex='.*')
    stats_metrics = dict()
    stats_jsonl = None
    stats_tfevents = None
    if rank == 0:
        stats_jsonl = open(os.path.join(run_dir, 'stats.jsonl'), 'wt')
        try:
            import torch.utils.tensorboard as tensorboard
            stats_tfevents = tensorboard.SummaryWriter(run_dir)
        except ImportError as err:
            print('Skipping tfevents export:', err)

    # 학습 시작.
    if rank == 0:
        print(f'Training for {total_kimg} kimg...')
        print()
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    nonfinite_steps = 0
    if progress_fn is not None:
        progress_fn(cur_nimg // 1000, total_kimg)
    while True:
        # 학습 데이터 가져오기.
        with torch.autograd.profiler.record_function('data_fetch'):
            batch = next(training_set_iterator)
            phase_real_img = batch[0].to(device).to(torch.float32).split(batch_gpu)
            phase_real_c = batch[1].to(device).split(batch_gpu)
            phase_pair = [None] * len(phase_real_img)
            if len(batch) > 2:
                pair_chunks = {key: value.to(device).to(torch.float32).split(batch_gpu) for key, value in batch[2].items()}
                phase_pair = [{key: chunks[i] for key, chunks in pair_chunks.items()} for i in range(len(phase_real_img))]
            all_gen_z = torch.randn([len(phases) * batch_size, G.z_dim], device=device)
            all_gen_z = [phase_gen_z.split(batch_gpu) for phase_gen_z in all_gen_z.split(batch_size)]
            all_gen_c = [training_set.get_label(np.random.randint(len(training_set))) for _ in range(len(phases) * batch_size)]
            all_gen_c = torch.from_numpy(np.stack(all_gen_c)).to(device)
            all_gen_c = [phase_gen_c.split(batch_gpu) for phase_gen_c in all_gen_c.split(batch_size)]

        # 학습 단계 실행.
        for phase, phase_gen_z, phase_gen_c in zip(phases, all_gen_z, all_gen_c):
            if batch_idx % phase.interval != 0:
                continue

            # 그래디언트 누적 초기화.
            if phase.start_event is not None:
                phase.start_event.record(torch.cuda.current_stream(device))
            phase.opt.zero_grad(set_to_none=True)
            for param in phase.params:
                param.requires_grad_(True)

            # 여러 라운드에 걸쳐 그래디언트 누적.
            for round_idx, (real_img, real_c, gen_z, gen_c, pair) in enumerate(zip(phase_real_img, phase_real_c, phase_gen_z, phase_gen_c, phase_pair)):
                sync = (round_idx == batch_size // (batch_gpu * num_gpus) - 1)
                gain = phase.interval
                loss.accumulate_gradients(phase=phase.name, real_img=real_img, real_c=real_c, gen_z=gen_z, gen_c=gen_c, sync=sync, gain=gain, pair=pair)

            # 가중치 업데이트. 비유한 그래디언트가 있으면 그 스텝을 건너뜁니다.
            for param in phase.params:
                param.requires_grad_(False)
            with torch.autograd.profiler.record_function(phase.name + '_opt'):
                if all(param.grad is None or torch.isfinite(param.grad).all() for param in phase.params):
                    phase.opt.step()
                else:
                    nonfinite_steps += 1
            if phase.end_event is not None:
                phase.end_event.record(torch.cuda.current_stream(device))
                phase.timed = True

        # G_ema 업데이트.
        with torch.autograd.profiler.record_function('Gema'):
            ema_nimg = ema_kimg * 1000
            if ema_rampup is not None:
                ema_nimg = min(ema_nimg, cur_nimg * ema_rampup)
            ema_beta = 0.5 ** (batch_size / max(ema_nimg, 1e-8))
            for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                p_ema.copy_(p.lerp(p_ema, ema_beta))
            for b_ema, b in zip(G_ema.buffers(), G.buffers()):
                b_ema.copy_(b)

        # 상태 업데이트.
        cur_nimg += batch_size
        batch_idx += 1

        # ADA 휴리스틱 실행.
        if (ada_stats is not None) and (batch_idx % ada_interval == 0):
            ada_stats.update()
            adjust = np.sign(ada_stats['Loss/signs/real'] - ada_target) * (batch_size * ada_interval) / (ada_kimg * 1000)
            augment_pipe.p.copy_((augment_pipe.p + adjust).max(misc.constant(0, device=device)))

        # 유지보수 작업 수행 (틱당 한 번).
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue

        # 비유한 그래디언트가 반복되면 조용히 넘어가지 않고 중단합니다.
        training_stats.report0('Progress/nonfinite_steps', nonfinite_steps)
        if nonfinite_steps > 10:
            raise RuntimeError(f'이번 틱에서 비유한 그래디언트로 {nonfinite_steps}개 스텝을 건너뛰었습니다. 학습을 중단합니다.')
        nonfinite_steps = 0

        # 상태 라인 출력, stats_collector에 정보 누적.
        tick_end_time = time.time()
        fields = []
        fields += [f"tick {training_stats.report0('Progress/tick', cur_tick):<5d}"]
        fields += [f"kimg {training_stats.report0('Progress/kimg', cur_nimg / 1e3):<8.1f}"]
        fields += [f"time {dnnlib.util.format_time(training_stats.report0('Timing/total_sec', tick_end_time - start_time)):<12s}"]
        fields += [f"sec/tick {training_stats.report0('Timing/sec_per_tick', tick_end_time - tick_start_time):<7.1f}"]
        fields += [f"sec/kimg {training_stats.report0('Timing/sec_per_kimg', (tick_end_time - tick_start_time) / max(cur_nimg - tick_start_nimg, 1) * 1e3):<7.2f}"]
        fields += [f"maintenance {training_stats.report0('Timing/maintenance_sec', maintenance_time):<6.1f}"]
        fields += [f"cpumem {training_stats.report0('Resources/cpu_mem_gb', psutil.Process(os.getpid()).memory_info().rss / 2**30):<6.2f}"]
        fields += [f"gpumem {training_stats.report0('Resources/peak_gpu_mem_gb', torch.cuda.max_memory_allocated(device) / 2**30 if use_cuda else 0):<6.2f}"]
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        fields += [f"augment {training_stats.report0('Progress/augment', float(augment_pipe.p.cpu()) if augment_pipe is not None else 0):.3f}"]
        fields += [f"task {task_name}"]
        training_stats.report0('Timing/total_hours', (tick_end_time - start_time) / (60 * 60))
        training_stats.report0('Timing/total_days', (tick_end_time - start_time) / (24 * 60 * 60))
        if rank == 0:
            print(' '.join(fields))

        # 중단 확인.
        if (not done) and (abort_fn is not None) and abort_fn():
            done = True
            if rank == 0:
                print()
                print('Aborting...')

        # 이미지 스냅샷 저장.
        if (rank == 0) and (image_snapshot_ticks is not None) and (done or cur_tick % image_snapshot_ticks == 0):
            images = torch.cat([G_ema(z=z, c=c, noise_mode='const').cpu() for z, c in zip(grid_z, grid_c)]).numpy()
            save_image_grid(images, os.path.join(run_dir, f'fakes{cur_nimg//1000:06d}.png'), grid_size=grid_size)
            print('Fake luminance:', luminance_summary(images))

        # 네트워크 스냅샷 저장.
        snapshot_pkl = None
        snapshot_data = None
        if (network_snapshot_ticks is not None) and (done or cur_tick % network_snapshot_ticks == 0):
            snapshot_data = dict(training_set_kwargs=dict(training_set_kwargs), cur_nimg=cur_nimg, cur_tick=cur_tick, batch_idx=batch_idx, pl_mean=float(loss.pl_mean))
            if is_stage2:
                snapshot_data.update(stage1_pkl=stage1_pkl, adapter_kwargs=dict(adapter_kwargs))
            for name, module in [('G', G), ('D', D), ('G_ema', G_ema), ('augment_pipe', augment_pipe)]:
                if module is not None:
                    if num_gpus > 1:
                        misc.check_ddp_consistency(module, ignore_regex=r'.*\.w_avg')
                    module = copy.deepcopy(module).eval().requires_grad_(False).cpu()
                snapshot_data[name] = module
                del module # conserve memory
            snapshot_pkl = os.path.join(run_dir, f'network-snapshot-{cur_nimg//1000:06d}.pkl')
            if rank == 0:
                with open(snapshot_pkl, 'wb') as f:
                    pickle.dump(snapshot_data, f)
                state_path = os.path.join(run_dir, 'latest-state.pt')
                torch.save(dict(cur_nimg=cur_nimg, **{name: opt.state_dict() for name, opt in optimizers.items()}), state_path + '.tmp')
                os.replace(state_path + '.tmp', state_path)

        # 메트릭 평가.
        if (snapshot_data is not None) and (len(metrics) > 0):
            if rank == 0:
                print('Evaluating metrics...')
            for metric in metrics:
                result_dict = metric_main.calc_metric(metric=metric, G=snapshot_data['G_ema'],
                    dataset_kwargs=training_set_kwargs, num_gpus=num_gpus, rank=rank, device=device)
                if rank == 0:
                    metric_main.report_metric(result_dict, run_dir=run_dir, snapshot_pkl=snapshot_pkl)
                stats_metrics.update(result_dict.results)
        del snapshot_data # 메모리 절약

        # 통계 수집. 재개 직후처럼 이번 틱에 실행되지 않은 정규화 단계는 시간을 보고하지 않습니다.
        for phase in phases:
            value = []
            if phase.timed:
                phase.end_event.synchronize()
                value = phase.start_event.elapsed_time(phase.end_event)
                phase.timed = False
            training_stats.report0('Timing/' + phase.name, value)
        stats_collector.update()
        stats_dict = stats_collector.as_dict()
        if (rank == 0) and is_stage2:
            print('Stage 2 loss:', ' '.join(f"{name} {stats_collector.mean('Loss/G/' + name):.4f}" for name in ['phys', 'consist', 'gan']))

        # 로그 업데이트.
        timestamp = time.time()
        if stats_jsonl is not None:
            fields = dict(stats_dict, timestamp=timestamp)
            stats_jsonl.write(json.dumps(fields) + '\n')
            stats_jsonl.flush()
        if stats_tfevents is not None:
            global_step = int(cur_nimg / 1e3)
            walltime = timestamp - start_time
            for name, value in stats_dict.items():
                stats_tfevents.add_scalar(name, value.mean, global_step=global_step, walltime=walltime)
            for name, value in stats_metrics.items():
                stats_tfevents.add_scalar(f'Metrics/{name}', value, global_step=global_step, walltime=walltime)
            stats_tfevents.flush()
        if progress_fn is not None:
            progress_fn(cur_nimg // 1000, total_kimg)

        # 상태 업데이트.
        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break

    # 종료.
    if rank == 0:
        print()
        print('Exiting...')

#----------------------------------------------------------------------------
