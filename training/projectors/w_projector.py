# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
HDR GAN Inversion: 입력 HDR 이미지를 Generator의 W 공간에 역투영

마스크 영역에서 최적의 w와 이미지별 노출 배율 s를 찾습니다. 전체 파노라마(Stage 2 짝 사전 계산)와
NFoV 입력(추론)이 같은 함수를 쓰고, 마스크와 스텝 수만 다릅니다.

손실 구성:
    L = λ_phys * L_phys(G(w)·s, target, mask) + λ_struct * L_struct
    - L_phys: DTAM 가중 PU21 L1 손실 (cd/m² 기준)
    - L_struct: 톤매핑 후 VGG LPIPS. 마스크 밖 영역은 예측으로 채워 영향을 없앱니다.
      NFoV 입력은 입력 영역만 잘라 비교합니다(struct_crop). 전체를 줄이면 입력이 VGG 입력의 6% 남짓이 됩니다.

w는 W 공간에서만 탐색하고 노이즈는 'const'로 고정하므로, 반환한 w로 같은 출력을 재현할 수 있습니다.
"""

import numpy as np
import torch
import torch.nn.functional as F

import dnnlib
from training.dtam import rgb_to_luminance
from training.loss import PhysicalLoss
from training.s2r_adapter import get_s2r_adapter_parameters
from training.tonemapping import tonemap_ldr
from utils.hdr_utils import MIN_LUMINANCE

VGG16_URL = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/vgg16.pt'
_vgg16_cache = dict()
_lpips_cache = dict()


def load_vgg16(device):
    """LPIPS 특징 추출용 VGG16을 한 번만 불러옵니다."""
    key = str(device)
    if key not in _vgg16_cache:
        with dnnlib.util.open_url(VGG16_URL) as f:
            _vgg16_cache[key] = torch.jit.load(f, map_location=device).eval()
    return _vgg16_cache[key]


def load_lpips(device):
    """PTI의 구조 손실과 종료 기준에 쓰는 LPIPS(alex)를 한 번만 불러옵니다."""
    key = str(device)
    if key not in _lpips_cache:
        import lpips
        _lpips_cache[key] = lpips.LPIPS(net='alex', verbose=False).eval().requires_grad_(False).to(device)
    return _lpips_cache[key]


def compute_w_stats(G, device, num_samples=10000, seed=123):
    """W 공간의 평균과 표준편차. 여러 이미지를 처리할 때 한 번만 계산해 넘깁니다."""
    with torch.no_grad():
        z = torch.from_numpy(np.random.RandomState(seed).randn(num_samples, G.z_dim).astype(np.float32))
        w = torch.cat([G.mapping(batch.to(device), None)[:, :1] for batch in z.split(256)])
    w_avg = w.mean(dim=0, keepdim=True)
    w_std = ((w - w_avg).square().sum() / num_samples).sqrt().item()
    return dnnlib.EasyDict(w_avg=w_avg, w_std=w_std)


def estimate_log_s(pred, target, mask, eps=0.01):
    """
    노출 배율의 로그. 마스크 영역에서 sinθ 가중 log(Y_target + eps) - log(Y_pred + eps)의 평균입니다. (B,)

    입력의 휘도가 실측값이므로 s는 이미지별 절대 스케일을 정합니다.
    """
    H = pred.shape[2]
    sin_theta = torch.sin((torch.arange(H, device=pred.device, dtype=pred.dtype) + 0.5) / H * np.pi).view(1, 1, H, 1)
    area = sin_theta * mask
    log_ratio = torch.log(rgb_to_luminance(target).clamp(min=0) + eps) - torch.log(rgb_to_luminance(pred).clamp(min=0) + eps)
    return ((log_ratio * area).sum(dim=[1, 2, 3]) / area.sum(dim=[1, 2, 3]).clamp(min=1e-8)).detach()


def mask_window(mask):
    """
    마스크를 감싸는 가장 작은 창 (top, bottom, left, width). mask는 (H, W)입니다.

    ERP는 좌우가 이어지므로 창이 오른쪽 끝을 넘어 왼쪽으로 이어질 수 있습니다.
    """
    rows = torch.nonzero(mask.any(dim=1)).flatten().tolist()
    cols = torch.nonzero(mask.any(dim=0)).flatten().tolist()
    H, W = mask.shape
    if not rows:
        return 0, H, 0, W
    # 비어 있는 열이 가장 길게 이어진 구간의 바로 다음 열에서 시작합니다.
    gaps = [(cols[i] - cols[i - 1] - 1) % W for i in range(len(cols))]
    start = int(np.argmax(gaps))
    return rows[0], rows[-1] + 1, cols[start], W - gaps[start]


def _crop_window(image, window):
    top, bottom, left, width = window
    return torch.roll(image[:, :, top:bottom], shifts=-left, dims=3)[:, :, :, :width]


def _area_matrix(size_in, size_out, device):
    index = torch.arange(size_out)
    start, stop = index * size_in // size_out, -(-(index + 1) * size_in // size_out)
    column = torch.arange(size_in)
    inside = (column >= start[:, None]) & (column < stop[:, None])
    return (inside / (stop - start)[:, None]).to(device)


def _resize_area(image, size):
    """F.interpolate(mode='area')와 같은 값. 확대할 때도 gradient가 CUDA에서 결정적이도록 행렬 곱으로 계산합니다."""
    rows, cols = (_area_matrix(n_in, n_out, image.device) for n_in, n_out in zip(image.shape[2:], size))
    return rows @ image @ cols.T


def _vgg_features(vgg16, hdr, mask, reference=None, windows=None):
    """mask는 노출을 맞출 때 평균을 낼 영역입니다."""
    image = tonemap_ldr(hdr, valid=mask, reference=reference) * 255
    if windows is None:
        image = F.interpolate(image, size=(128, 256), mode='area')
    else:
        image = torch.cat([_resize_area(_crop_window(image[i:i + 1], window), (128, 256)) for i, window in enumerate(windows)])
    return vgg16(image, resize_images=False, return_lpips=True)


def project(
        G,
        target,                     # [B,C,H,W] HDR 이미지 (cd/m²)
        mask,                       # [B,1,H,W] 손실에 쓸 영역 (전체 파노라마는 결손 제외, NFoV는 입력 영역)
        *,
        num_steps=300,
        w_start=None,               # [B,1,C] 시작점. None이면 W 평균
        w_stats=None,               # compute_w_stats 결과. None이면 계산
        lambda_phys=1.0,
        lambda_struct=1.0,
        exposure_align=True,        # False면 s=1로 고정
        struct_crop=False,          # True면 구조 손실을 마스크를 감싼 영역만 잘라 계산 (NFoV 입력용)
        w_radius=1.0,               # |w - w_avg|의 상한 (w_std 단위). None이면 제약 없음
        initial_lr=0.01,
        noise_factor=0.05,
        lr_rampdown=0.25,
        lr_rampup=0.05,
        noise_ramp=0.75,
        device,
):
    """
    HDR GAN Inversion. 이미지별 손실의 합을 최적화하므로 배치 안의 이미지는 서로 독립입니다.

    마스크 안이라도 target의 값이 0인 픽셀(잘린 그림자)은 노출 배율 s와 VGG 노출 정규화에서 뺍니다. 둘 다 로그 평균이라
    0에 크게 끌려갑니다. 손실에는 그대로 넣어 어두운 곳으로 비교합니다.

    w는 W 분포의 전형 영역 안에서만 찾습니다. NFoV 입력은 구의 일부만 제약하므로, G의 표현 범위를 넘는
    입력에서 w가 분포 밖으로 나가면 입력 밖 출력이 무너집니다.

    Returns:
        EasyDict(w [B,1,C], log_s [B], phys [B], struct [B])
    """
    was_training = G.training
    G.eval()
    target = target.to(device).to(torch.float32)
    mask = mask.to(device).to(torch.float32)
    measured = mask * (rgb_to_luminance(target) > MIN_LUMINANCE)
    batch = target.shape[0]

    if w_stats is None:
        w_stats = compute_w_stats(G, device)
    if w_start is None:
        w_start = w_stats.w_avg.repeat([batch, 1, 1])
    w_opt = w_start.clone().detach().to(device).requires_grad_(True)
    optimizer = torch.optim.Adam([w_opt], betas=(0.9, 0.999), lr=initial_lr)

    phys_loss = PhysicalLoss().to(device)
    vgg16 = load_vgg16(device) if lambda_struct != 0 else None
    windows = [mask_window(m[0] > 0) for m in mask] if struct_crop else None

    def losses(w):
        pred = G.synthesis(w.repeat([1, G.num_ws, 1]), noise_mode='const')
        log_s = estimate_log_s(pred, target, measured) if exposure_align else torch.zeros(batch, device=device)
        scaled = pred * torch.exp(log_s).view(-1, 1, 1, 1)
        phys = phys_loss(scaled, target, mask, per_image=True)
        struct = torch.zeros(batch, device=device)
        if vgg16 is not None:
            composite = target * mask + scaled.detach() * (1 - mask)
            struct = (_vgg_features(vgg16, composite, measured, windows=windows) - _vgg_features(vgg16, scaled, measured, windows=windows)).square().sum(dim=1)
        return phys, struct, log_s

    for step in range(num_steps):
        t = step / num_steps
        lr_ramp = 0.5 - 0.5 * np.cos(min(1.0, (1.0 - t) / lr_rampdown) * np.pi)
        for param_group in optimizer.param_groups:
            param_group['lr'] = initial_lr * lr_ramp * min(1.0, t / lr_rampup)
        w_noise = torch.randn_like(w_opt) * w_stats.w_std * noise_factor * max(0.0, 1.0 - t / noise_ramp) ** 2

        phys, struct, _log_s = losses(w_opt + w_noise)
        loss = (lambda_phys * phys + lambda_struct * struct).sum()
        optimizer.zero_grad(set_to_none=True)
        w_opt.grad = torch.autograd.grad(loss, [w_opt])[0]
        optimizer.step()
        if w_radius is not None:
            with torch.no_grad():
                offset = w_opt - w_stats.w_avg
                w_opt.copy_(w_stats.w_avg + offset * (w_radius * w_stats.w_std / offset.norm(dim=2, keepdim=True).clamp(min=1e-8)).clamp(max=1.0))

    with torch.no_grad():
        phys, struct, log_s = losses(w_opt)
    G.train(was_training)
    return dnnlib.EasyDict(w=w_opt.detach(), log_s=log_s, phys=phys, struct=struct)


def tune_generator(
        G,
        w,                          # [B,1,C] project 결과
        log_s,                      # [B]
        target,                     # [B,C,H,W] HDR 이미지 (cd/m²)
        mask,                       # [B,1,H,W]
        *,
        teacher=None,               # [B,C,H,W] 입력 밖의 임시 정답 (cd/m²). None이면 튜닝 전 G(w)·s
        mode='adapter',             # 'adapter': S2R-Adapter만, 'all': synthesis 전체
        num_steps=100,
        lr=1e-3,
        lambda_phys=1.0,
        lambda_struct=1.0,
        device,
):
    """
    고정한 w에서 Generator를 입력에 맞춰 미세 조정합니다. G를 직접 수정하므로 복사본을 넘기세요.

    입력 밖은 임시 정답에 묶습니다. 입력만으로 맞추면 입력 밖을 잡아 주는 항이 없어 출력이 무너집니다.
    VGG 손실은 임시 정답의 노출 배율을 양쪽에 함께 씁니다. s가 고정이므로 전체 밝기 차이도 손실에 드러나야 합니다.

    Returns:
        G
    """
    if mode == 'adapter':
        params = get_s2r_adapter_parameters(G)
        if not params:
            raise ValueError('S2R-Adapter가 없는 Generator입니다. Stage 2 체크포인트를 쓰거나 mode를 바꾸세요.')
    elif mode == 'all':
        params = list(G.synthesis.parameters())
    else:
        raise ValueError(f'지원하지 않는 튜닝 방식입니다: {mode}')

    G.eval().requires_grad_(False)
    for param in params:
        param.requires_grad_(True)
    target = target.to(device).to(torch.float32)
    mask = mask.to(device).to(torch.float32)
    scale = torch.exp(log_s.to(device)).view(-1, 1, 1, 1)
    ws = w.to(device).repeat([1, G.num_ws, 1])
    phys_loss = PhysicalLoss().to(device)
    vgg16 = load_vgg16(device) if lambda_struct != 0 else None
    optimizer = torch.optim.Adam(params, betas=(0.9, 0.999), lr=lr)

    if teacher is None:
        with torch.no_grad():
            teacher = G.synthesis(ws, noise_mode='const') * scale
    pseudo_target = mask * target + (1 - mask) * teacher.to(device)

    for _step in range(num_steps):
        scaled = G.synthesis(ws, noise_mode='const') * scale
        loss = lambda_phys * phys_loss(scaled, pseudo_target)
        if vgg16 is not None:
            loss = loss + lambda_struct * (_vgg_features(vgg16, pseudo_target, None) - _vgg_features(vgg16, scaled, None, reference=pseudo_target)).square().sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for param in params:
        param.requires_grad_(False)
        param.grad = None
    return G


def pivotal_tuning(
        G,
        w,                          # [B,1,C] project 결과
        log_s,                      # [B]
        target,                     # [B,C,H,W] HDR 이미지 (cd/m²)
        mask,                       # [B,1,H,W]
        *,
        num_steps=350,
        lr=3e-4,
        lambda_phys=10.0,
        lambda_lpips=1.0,
        lpips_threshold=0.06,       # LPIPS가 이 값 이하가 되면 멈춤
        device,
):
    """
    StyleLight의 PTI(Pivotal Tuning Inversion). 고정한 w에서 G 전체를 입력 영역에 맞춥니다. G를 직접 수정하므로 복사본을 넘기세요.

    스텝, 학습률, 손실 가중치, 종료 기준은 초기 구현(PTI_utils/hyperparameters.py)과 같습니다. 노출 배율 s는 고정합니다.
    tune_generator와 달리 입력 밖을 묶지 않으므로 입력 밖도 함께 변합니다.

    Returns:
        G, 실제로 갱신한 스텝 수
    """
    params = list(G.synthesis.parameters())
    G.eval().requires_grad_(False)
    for param in params:
        param.requires_grad_(True)
    target = target.to(device).to(torch.float32)
    mask = mask.to(device).to(torch.float32)
    scale = torch.exp(log_s.to(device)).view(-1, 1, 1, 1)
    ws = w.to(device).repeat([1, G.num_ws, 1])
    windows = [mask_window(m[0] > 0) for m in mask]
    phys_loss = PhysicalLoss().to(device)
    lpips_loss = load_lpips(device)
    optimizer = torch.optim.Adam(params, lr=lr)

    def photo(image, i):
        image = _crop_window((image * mask)[i:i + 1], windows[i])
        return image / (1 + image) * 2 - 1

    steps = 0
    while steps < num_steps:
        scaled = G.synthesis(ws, noise_mode='const') * scale
        lpips = torch.stack([lpips_loss(photo(scaled, i), photo(target, i)).squeeze() for i in range(len(windows))]).mean()
        if lpips.item() <= lpips_threshold:
            break
        loss = lambda_phys * phys_loss(scaled, target, mask) + lambda_lpips * lpips
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        steps += 1

    for param in params:
        param.requires_grad_(False)
        param.grad = None
    return G, steps
