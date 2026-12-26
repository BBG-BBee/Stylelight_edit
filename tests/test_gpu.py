"""GPU 전용 확인. 클라우드에서 본 학습 전에 실행합니다: python -B -m pytest tests/test_gpu.py -q -s"""
import copy
import time

import pytest
import torch

from torch_utils.ops import conv2d_gradfix, grid_sample_gradfix
from training.loss import StyleGAN2Loss
from training.networks import Discriminator, Generator
from training.projectors import w_projector

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU가 없습니다')]

DEVICE = torch.device('cuda')
RES = 512


def test_build_supports_device_arch():
    major, minor = torch.cuda.get_device_capability()
    supported = torch.cuda.get_arch_list()
    assert f'sm_{major}{minor}' in supported or any(arch.startswith(f'sm_{major}') for arch in supported), supported


def test_grid_sample_second_order():
    grid_sample_gradfix.enabled = True
    x = torch.rand(1, 3, 16, 32, device=DEVICE, requires_grad=True)
    grid = torch.rand(1, 8, 8, 2, device=DEVICE) * 2 - 1
    y = grid_sample_gradfix.grid_sample(x, grid).square().sum()
    first = torch.autograd.grad(y, x, create_graph=True)[0]
    second = torch.autograd.grad(first.square().sum(), x)[0]
    assert torch.isfinite(second).all()
    assert second.abs().sum() > 0


def test_torchscript_vgg_loads_and_runs():
    vgg = w_projector.load_vgg16(DEVICE)
    features = vgg(torch.rand(1, 3, 128, 256, device=DEVICE) * 255, resize_images=False, return_lpips=True)
    assert torch.isfinite(features).all()


def test_inversion_is_exactly_reproducible():
    """
    평가와 짝 계산이 켜는 cudnn.deterministic에서 같은 시드의 inversion이 비트까지 같은지 봅니다.

    해상도 128 이상에서만 성립합니다. 64에서는 VGG 입력으로 키우는 area 보간의 gradient가 CUDA에서 비결정적입니다.
    """
    G = Generator(z_dim=64, c_dim=0, w_dim=64, img_resolution=128, img_channels=3, mapping_kwargs=dict(num_layers=2),
                  synthesis_kwargs=dict(num_fp16_res=0, conv_clamp=None, hdr_mode=True, output_scale=10.0, channel_base=1024, channel_max=32)).eval().requires_grad_(False).to(DEVICE)
    target = torch.rand(1, 3, 128, 256, device=DEVICE) * 50
    mask = torch.ones(1, 1, 128, 256, device=DEVICE)
    stats = w_projector.compute_w_stats(G, DEVICE, num_samples=256)
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        runs = []
        for _ in range(2):
            torch.manual_seed(0)
            runs.append(w_projector.project(G, target, mask, num_steps=30, w_stats=stats, device=DEVICE).w)
    finally:
        torch.backends.cudnn.deterministic = deterministic
    assert torch.equal(runs[0], runs[1])


def test_photo_inversion_is_exactly_reproducible():
    """사진 영역만 잘라 VGG 입력 크기로 키우는 경로도 비트까지 같아야 평가의 재현성이 유지됩니다."""
    G = Generator(z_dim=64, c_dim=0, w_dim=64, img_resolution=128, img_channels=3, mapping_kwargs=dict(num_layers=2),
                  synthesis_kwargs=dict(num_fp16_res=0, conv_clamp=None, hdr_mode=True, output_scale=10.0, channel_base=1024, channel_max=32)).eval().requires_grad_(False).to(DEVICE)
    target = torch.rand(1, 3, 128, 256, device=DEVICE) * 50
    mask = torch.zeros(1, 1, 128, 256, device=DEVICE)
    mask[:, :, 43:85, 102:154] = 1
    stats = w_projector.compute_w_stats(G, DEVICE, num_samples=256)
    deterministic = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic = True
    try:
        runs = []
        for _ in range(2):
            torch.manual_seed(0)
            runs.append(w_projector.project(G, target, mask, num_steps=30, w_stats=stats, struct_crop=True, device=DEVICE).w)
        tuned = []
        for _ in range(2):
            tuned.append(w_projector.pivotal_tuning(copy.deepcopy(G), runs[0], torch.zeros(1, device=DEVICE), target, mask, num_steps=10, device=DEVICE)[0])
    finally:
        torch.backends.cudnn.deterministic = deterministic
    assert torch.equal(runs[0], runs[1])
    assert all(torch.equal(p, q) for p, q in zip(tuned[0].parameters(), tuned[1].parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(tuned[0].parameters(), G.parameters()))


def test_full_resolution_step_with_regularization():
    """512×1024 FP32에서 네 학습 단계가 모두 유한한 gradient를 내는지 봅니다."""
    conv2d_gradfix.enabled = True
    grid_sample_gradfix.enabled = True
    torch.cuda.reset_peak_memory_stats()
    channels = {r: min(32768 // r, 512) for r in [2 ** i for i in range(2, 10)]}
    G = Generator(z_dim=512, c_dim=0, w_dim=512, img_resolution=RES, img_channels=3, mapping_kwargs=dict(num_layers=8),
                  synthesis_kwargs=dict(num_fp16_res=0, conv_clamp=None, hdr_mode=True, output_scale=10.0, channels_dict=channels)).train().requires_grad_(False).to(DEVICE)
    D = Discriminator(c_dim=0, img_resolution=RES, img_channels=3, num_fp16_res=0, conv_clamp=None, channels_dict=channels,
                      epilogue_kwargs=dict(mbstd_group_size=4)).train().requires_grad_(False).to(DEVICE)
    loss = StyleGAN2Loss(device=DEVICE, G_mapping=G.mapping, G_synthesis=G.synthesis, D=D, r1_gamma=13.0)

    batch = 2
    real_img = torch.rand(batch, 3, RES, 2 * RES, device=DEVICE) * 100
    real_c = torch.zeros(batch, 0, device=DEVICE)
    for phase, module in [('Gmain', G), ('Greg', G), ('Dmain', D), ('Dreg', D)]:
        start = time.time()
        module.requires_grad_(True)
        z = torch.randn(batch, G.z_dim, device=DEVICE)
        loss.accumulate_gradients(phase=phase, real_img=real_img, real_c=real_c, gen_z=z, gen_c=real_c, sync=True, gain=1)
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads, phase
        assert all(torch.isfinite(g).all() for g in grads), phase
        module.requires_grad_(False)
        module.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f'{phase}: {time.time() - start:.2f}s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}GB')

    with torch.no_grad():
        image = G(torch.randn(1, G.z_dim, device=DEVICE), real_c[:1], noise_mode='const')
    assert image.shape[2:] == (RES, 2 * RES)
    assert image.min() >= 0
