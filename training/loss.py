# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_utils import training_stats
from torch_utils import misc
from torch_utils.ops import conv2d_gradfix

from training.dtam import DTAM, rgb_to_luminance
from training.pu21 import PU21Encoder, PU21_NORM
from training.tonemapping import hdr_to_log_domain, tonemap_ldr


#----------------------------------------------------------------------------
# 물리적 정합성 손실 함수들
#----------------------------------------------------------------------------

class PhysicalLoss(nn.Module):
    """
    물리적 정합성 손실 함수

    L_phys = Σ_valid sinθ · W_DTAM(Y_gt) · |PU21(Y_pred) - PU21(Y_gt)| / Σ_valid sinθ

    sinθ는 ERP 픽셀의 입체각 가중치이고, PU21 값은 PU21(100 cd/m²)로 나누어 GAN 손실과 규모를 맞춘다.
    입력은 전체 ERP 파노라마여야 한다.

    Args:
        T_onset: DTAM 학습 시작 임계값 (cd/m²)
        T_peak: DTAM 최대 가중치 도달점 (cd/m²)
        alpha: DTAM 가중치 증폭 계수
        gamma: DTAM 곡률
    """

    def __init__(self,
                 T_onset: float = 300.0,
                 T_peak: float = 1000.0,
                 alpha: float = 9.0,
                 gamma: float = 2.0):
        super().__init__()
        self.dtam = DTAM(T_onset=T_onset, T_peak=T_peak, alpha=alpha, gamma=gamma)
        self.pu21 = PU21Encoder(extrapolate=True)

    def forward(self, pred_rgb, gt_rgb, valid=None, per_image=False):
        """
        Args:
            pred_rgb: 예측 RGB HDR (B, 3, H, W), cd/m²
            gt_rgb: 정답 RGB HDR (B, 3, H, W), cd/m²
            valid: (B, 1, H, W) 유효 픽셀 마스크. None이면 전체를 쓴다.
            per_image: True면 이미지별 손실 (B,)을 반환한다.

        Returns:
            loss: 스칼라 또는 (B,)
        """
        pred_lum = rgb_to_luminance(pred_rgb)
        gt_lum = rgb_to_luminance(gt_rgb)
        weight = self.dtam(gt_lum)
        diff = torch.abs(self.pu21(pred_lum) - self.pu21(gt_lum)) / PU21_NORM

        H = pred_rgb.shape[2]
        sin_theta = torch.sin((torch.arange(H, device=pred_rgb.device, dtype=pred_rgb.dtype) + 0.5) / H * np.pi).view(1, 1, H, 1)
        area = sin_theta.expand_as(gt_lum) if valid is None else sin_theta * valid
        loss = (area * weight * diff).sum(dim=[1, 2, 3]) / area.sum(dim=[1, 2, 3]).clamp(min=1e-8)
        return loss if per_image else loss.mean()


class ConsistencyLoss(nn.Module):
    """
    구조적 일관성 손실: L_consist = LPIPS(tm(G_stage1(w)), tm(G_stage2(w)))

    tm은 이미지별 노출을 정규화한 뒤 압축하므로 전역 휘도 스케일 변화에는 벌점을 주지 않고
    장면 구조의 변화만 측정한다. VRAM을 아끼기 위해 낮은 해상도에서 비교한다.

    Args:
        lpips_net: LPIPS 네트워크 타입 ('alex', 'vgg', 'squeeze')
        size: 비교 해상도 (H, W)
    """

    def __init__(self, lpips_net: str = 'alex', size=(256, 512)):
        super().__init__()
        import lpips
        self.size = size
        self.lpips = lpips.LPIPS(net=lpips_net, verbose=False).eval().requires_grad_(False)

    def forward(self, stage1_output, stage2_output):
        ref = F.interpolate(stage1_output, size=self.size, mode='area')
        cur = F.interpolate(stage2_output, size=self.size, mode='area')
        return self.lpips(tonemap_ldr(ref) * 2 - 1, tonemap_ldr(cur) * 2 - 1).mean()


#----------------------------------------------------------------------------

class Loss:
    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, sync, gain, pair=None): # to be overridden by subclass
        raise NotImplementedError()

#----------------------------------------------------------------------------

class StyleGAN2Loss(Loss):
    """Stage 1 손실: GAN + R1 + PL. 판별자와 PL은 hdr_to_log_domain 도메인에서 계산한다."""

    def __init__(self, device, G_mapping, G_synthesis, D, augment_pipe=None, style_mixing_prob=0.9, r1_gamma=10, pl_batch_shrink=2, pl_decay=0.01, pl_weight=2):
        super().__init__()
        self.device = device
        self.G_mapping = G_mapping
        self.G_synthesis = G_synthesis
        self.D = D
        self.augment_pipe = augment_pipe
        self.style_mixing_prob = style_mixing_prob
        self.r1_gamma = r1_gamma
        self.pl_batch_shrink = pl_batch_shrink
        self.pl_decay = pl_decay
        self.pl_weight = pl_weight
        self.pl_mean = torch.zeros([], device=device)

    def run_G(self, z, c, sync):
        """Mapping Network로 z를 w로 바꾸고 Synthesis Network로 HDR 이미지(cd/m²)를 생성합니다."""
        with misc.ddp_sync(self.G_mapping, sync):
            ws = self.G_mapping(z, None)
            if self.style_mixing_prob > 0:
                with torch.autograd.profiler.record_function('style_mixing'):
                    cutoff = torch.empty([], dtype=torch.int64, device=ws.device).random_(1, ws.shape[1])
                    cutoff = torch.where(torch.rand([], device=ws.device) < self.style_mixing_prob, cutoff, torch.full_like(cutoff, ws.shape[1]))
                    ws[:, cutoff:] = self.G_mapping(torch.randn_like(z), c, skip_w_avg_update=True)[:, cutoff:]
        with misc.ddp_sync(self.G_synthesis, sync):
            img = self.G_synthesis(ws)
        return img, ws

    def run_D(self, img_d, c, sync):
        """D 도메인으로 변환된 이미지를 판별합니다."""
        if self.augment_pipe is not None:
            img_d = self.augment_pipe(img_d)
        with misc.ddp_sync(self.D, sync):
            logits = self.D(img_d, c)
        return logits

    def _accumulate_real(self, img_d, real_c, sync, gain, do_Dmain, do_Dr1):
        """Dmain: 실제 이미지의 로짓을 최대화합니다. Dr1: R1 정규화를 적용합니다."""
        name = 'Dreal_Dr1' if do_Dmain and do_Dr1 else 'Dreal' if do_Dmain else 'Dr1'
        with torch.autograd.profiler.record_function(name + '_forward'):
            real_img_tmp = img_d.detach().requires_grad_(do_Dr1)
            real_logits = self.run_D(real_img_tmp, real_c, sync=sync)
            training_stats.report('Loss/scores/real', real_logits)
            training_stats.report('Loss/signs/real', real_logits.sign())

            loss_Dreal = 0
            if do_Dmain:
                loss_Dreal = torch.nn.functional.softplus(-real_logits) # -log(sigmoid(real_logits))
                training_stats.report('Loss/D/real', loss_Dreal)

            loss_Dr1 = 0
            if do_Dr1:
                with torch.autograd.profiler.record_function('r1_grads'), conv2d_gradfix.no_weight_gradients():
                    r1_grads = torch.autograd.grad(outputs=[real_logits.sum()], inputs=[real_img_tmp], create_graph=True, only_inputs=True)[0]
                r1_penalty = r1_grads.square().sum([1,2,3])
                loss_Dr1 = r1_penalty * (self.r1_gamma / 2)
                training_stats.report('Loss/r1_penalty', r1_penalty)
                training_stats.report('Loss/D/reg', loss_Dr1)

        with torch.autograd.profiler.record_function(name + '_backward'):
            (real_logits * 0 + loss_Dreal + loss_Dr1).mean().mul(gain).backward()

    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, sync, gain, pair=None):
        """각 학습 단계(phase)에 따라 손실을 계산하고 그래디언트를 누적합니다."""
        assert phase in ['Gmain', 'Greg', 'Gboth', 'Dmain', 'Dreg', 'Dboth']
        do_Gmain = (phase in ['Gmain', 'Gboth'])
        do_Dmain = (phase in ['Dmain', 'Dboth'])
        do_Gpl   = (phase in ['Greg', 'Gboth']) and (self.pl_weight != 0)
        do_Dr1   = (phase in ['Dreg', 'Dboth']) and (self.r1_gamma != 0)

        # Gmain: 생성된 이미지에 대한 로짓을 최대화합니다 (판별자를 속임).
        if do_Gmain:
            with torch.autograd.profiler.record_function('Gmain_forward'):
                gen_img, _gen_ws = self.run_G(gen_z, gen_c, sync=(sync and not do_Gpl))
                gen_logits = self.run_D(hdr_to_log_domain(gen_img), gen_c, sync=False)
                training_stats.report('Loss/scores/fake', gen_logits)
                training_stats.report('Loss/signs/fake', gen_logits.sign())
                loss_Gmain = torch.nn.functional.softplus(-gen_logits) # -log(sigmoid(gen_logits))
                training_stats.report('Loss/G/loss', loss_Gmain)
            with torch.autograd.profiler.record_function('Gmain_backward'):
                loss_Gmain.mean().mul(gain).backward()

        # Gpl: 경로 길이 정규화(Path length regularization)를 적용합니다.
        if do_Gpl:
            with torch.autograd.profiler.record_function('Gpl_forward'):
                batch_size = max(1, gen_z.shape[0] // self.pl_batch_shrink)
                gen_img, gen_ws = self.run_G(gen_z[:batch_size], gen_c[:batch_size], sync=sync)
                img_d = hdr_to_log_domain(gen_img)
                pl_noise = torch.randn_like(img_d) / np.sqrt(img_d.shape[2] * img_d.shape[3])
                with torch.autograd.profiler.record_function('pl_grads'), conv2d_gradfix.no_weight_gradients():
                    pl_grads = torch.autograd.grad(outputs=[(img_d * pl_noise).sum()], inputs=[gen_ws], create_graph=True, only_inputs=True)[0]
                pl_lengths = pl_grads.square().sum(2).mean(1).sqrt()
                pl_mean = self.pl_mean.lerp(pl_lengths.mean(), self.pl_decay)
                self.pl_mean.copy_(pl_mean.detach())
                pl_penalty = (pl_lengths - pl_mean).square()
                training_stats.report('Loss/pl_penalty', pl_penalty)
                loss_Gpl = pl_penalty * self.pl_weight
                training_stats.report('Loss/G/reg', loss_Gpl)
            with torch.autograd.profiler.record_function('Gpl_backward'):
                (img_d[:, 0, 0, 0] * 0 + loss_Gpl).mean().mul(gain).backward()

        # Dmain: 생성된 이미지에 대한 로짓을 최소화합니다.
        if do_Dmain:
            with torch.autograd.profiler.record_function('Dgen_forward'):
                gen_img, _gen_ws = self.run_G(gen_z, gen_c, sync=False)
                gen_logits = self.run_D(hdr_to_log_domain(gen_img), gen_c, sync=False) # Gets synced by loss_Dreal.
                training_stats.report('Loss/scores/fake', gen_logits)
                training_stats.report('Loss/signs/fake', gen_logits.sign())
                loss_Dgen = torch.nn.functional.softplus(gen_logits) # -log(1 - sigmoid(gen_logits))
                training_stats.report('Loss/D/fake', loss_Dgen)
            with torch.autograd.profiler.record_function('Dgen_backward'):
                loss_Dgen.mean().mul(gain).backward()

        if do_Dmain or do_Dr1:
            self._accumulate_real(hdr_to_log_domain(real_img), real_c, sync, gain, do_Dmain, do_Dr1)

#----------------------------------------------------------------------------

class Stage2Loss(StyleGAN2Loss):
    """
    Stage 2 손실: L_total = λ_phys·L_phys + λ_consist·L_consist + λ_gan·L_gan

    - L_phys: 사전 계산한 (w_i, 정답_i) 쌍에서 G(w_i)·s_i를 정답과 비교한다 (cd/m² 기준).
    - L_consist: 같은 w에서 Stage 1 G와 현재 G를 비교한다.
    - L_gan: 랜덤 z의 출력에 현재 배치의 노출 s와 결손 마스크를 입혀 판별한다.
      s는 이미지별 노출 배율이며, 추론에서는 NFoV 입력으로 구한다.

    pair는 InversionPairDataset이 공급하는 dict(w, log_s, img, valid, valid_d)이다.
    """

    def __init__(self, device, G_mapping, G_synthesis, D, G_stage1, augment_pipe=None, r1_gamma=10,
                 lambda_phys=1.0, lambda_consist=0.5, lambda_gan=1.0,
                 dtam_kwargs=None, lpips_net='alex'):
        super().__init__(device, G_mapping, G_synthesis, D, augment_pipe=augment_pipe, style_mixing_prob=0, r1_gamma=r1_gamma, pl_weight=0)
        self.G_stage1 = G_stage1
        self.lambda_phys = lambda_phys
        self.lambda_consist = lambda_consist
        self.lambda_gan = lambda_gan
        self.physical_loss = PhysicalLoss(**(dtam_kwargs or {})).to(device)
        self.consistency_loss = ConsistencyLoss(lpips_net=lpips_net).to(device)

    def _exposure(self, pair):
        return torch.exp(pair['log_s']).view(-1, 1, 1, 1)

    def _fake(self, gen_z, pair, sync):
        with torch.no_grad():
            with misc.ddp_sync(self.G_mapping, False):
                ws = self.G_mapping(gen_z, None)
        with misc.ddp_sync(self.G_synthesis, sync):
            fake = self.G_synthesis(ws, noise_mode='const')
        return fake, ws, hdr_to_log_domain(fake * self._exposure(pair) * pair['valid_d'])

    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gen_c, sync, gain, pair=None):
        assert phase in ['Gmain', 'Gboth', 'Dmain', 'Dreg', 'Dboth']
        assert pair is not None
        do_Gmain = (phase in ['Gmain', 'Gboth'])
        do_Dmain = (phase in ['Dmain', 'Dboth'])
        do_Dr1   = (phase in ['Dreg', 'Dboth']) and (self.r1_gamma != 0)

        if do_Gmain:
            # L_gan + L_consist: 랜덤 z
            with torch.autograd.profiler.record_function('Gmain_forward'):
                fake, ws, fake_d = self._fake(gen_z, pair, sync=False)
                gen_logits = self.run_D(fake_d, gen_c, sync=False)
                training_stats.report('Loss/scores/fake', gen_logits)
                training_stats.report('Loss/signs/fake', gen_logits.sign())
                loss_gan = torch.nn.functional.softplus(-gen_logits).mean()
                training_stats.report('Loss/G/gan', loss_gan)
                with torch.no_grad():
                    ref = self.G_stage1.synthesis(ws, noise_mode='const')
                loss_consist = self.consistency_loss(ref, fake)
                training_stats.report('Loss/G/consist', loss_consist)
            with torch.autograd.profiler.record_function('Gmain_backward'):
                (self.lambda_gan * loss_gan + self.lambda_consist * loss_consist).mul(gain).backward()

            # L_phys: 사전 계산한 (w, 정답) 쌍
            with torch.autograd.profiler.record_function('Gphys_forward'):
                w = pair['w'].unsqueeze(1).repeat([1, ws.shape[1], 1])
                with misc.ddp_sync(self.G_synthesis, sync):
                    pred = self.G_synthesis(w, noise_mode='const')
                loss_phys = self.physical_loss(pred * self._exposure(pair), pair['img'], pair['valid'])
                training_stats.report('Loss/G/phys', loss_phys)
            with torch.autograd.profiler.record_function('Gphys_backward'):
                (self.lambda_phys * loss_phys).mul(gain).backward()

        if do_Dmain:
            with torch.autograd.profiler.record_function('Dgen_forward'):
                with torch.no_grad():
                    _fake, _ws, fake_d = self._fake(gen_z, pair, sync=False)
                gen_logits = self.run_D(fake_d, gen_c, sync=False) # Gets synced by loss_Dreal.
                training_stats.report('Loss/scores/fake', gen_logits)
                training_stats.report('Loss/signs/fake', gen_logits.sign())
                loss_Dgen = torch.nn.functional.softplus(gen_logits)
                training_stats.report('Loss/D/fake', loss_Dgen)
            with torch.autograd.profiler.record_function('Dgen_backward'):
                loss_Dgen.mean().mul(gain).backward()

        if do_Dmain or do_Dr1:
            self._accumulate_real(hdr_to_log_domain(real_img * pair['valid_d']), real_c, sync, gain, do_Dmain, do_Dr1)

#----------------------------------------------------------------------------
