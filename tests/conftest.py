import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
sys.dont_write_bytecode = True

TINY_CHANNELS = {4: 32, 8: 32, 16: 32, 32: 32, 64: 16}


def make_G(res=64, output_scale=10.0, w_dim=32):
    from training.networks import Generator
    channels = {r: c for r, c in TINY_CHANNELS.items() if r <= res}
    return Generator(z_dim=32, c_dim=0, w_dim=w_dim, img_resolution=res, img_channels=3,
                     mapping_kwargs=dict(num_layers=2),
                     synthesis_kwargs=dict(num_fp16_res=0, conv_clamp=None, hdr_mode=True, output_scale=output_scale, channels_dict=channels))


def make_D(res=64):
    from training.networks import Discriminator
    channels = {r: c for r, c in TINY_CHANNELS.items() if r <= res}
    return Discriminator(c_dim=0, img_resolution=res, img_channels=3, num_fp16_res=0, conv_clamp=None,
                         channels_dict=channels, epilogue_kwargs=dict(mbstd_group_size=4))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    yield
