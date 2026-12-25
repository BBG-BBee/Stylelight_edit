import math

import numpy as np
import pytest
import torch

from metrics.physical_metrics import PhysicalMetrics


def uniform(h, w, value=1000.0):
    return torch.full((1, 3, h, w), value, dtype=torch.float32)


@pytest.mark.parametrize('h,w,projection', [(512, 1024, 'equirect'), (128, 256, 'equirect'), (1024, 1024, 'fisheye'), (256, 256, 'fisheye')])
def test_uniform_ev_is_pi_l(h, w, projection):
    ev = PhysicalMetrics().compute_vertical_illuminance(uniform(h, w), projection=projection)
    assert abs(ev.item() / (math.pi * 1000.0) - 1) < 2e-3


def test_equirect_requires_2_to_1():
    with pytest.raises(AssertionError):
        PhysicalMetrics().compute_vertical_illuminance(uniform(64, 64))


def test_direction_response_equirect_and_yaw():
    m = PhysicalMetrics()
    img = torch.zeros(1, 3, 256, 512)
    img[:, :, 124:132, 252:260] = 1000.0  # 정면 패치
    front = m.compute_vertical_illuminance(img).item()
    side = m.compute_vertical_illuminance(img, yaw=math.pi / 3).item()
    back = m.compute_vertical_illuminance(img, yaw=math.pi).item()
    assert abs(side / front - 0.5) < 0.01
    assert back == 0.0


def test_valid_mask_excludes_pixels():
    m = PhysicalMetrics()
    img = uniform(64, 128)
    valid = torch.ones(1, 1, 64, 128)
    valid[:, :, 32:] = 0
    assert abs(m.compute_vertical_illuminance(img, valid=valid).item() / (math.pi * 1000 / 2) - 1) < 0.01


def test_rmse_empty_zone_is_nan_with_count():
    m = PhysicalMetrics()
    r = m.rmse_transition_zone(uniform(8, 16, 100.0), uniform(8, 16, 100.0))
    assert math.isnan(r['rmse_transition']) and r['pixel_count_transition'] == 0


def test_rmse_pred_zone_reports_false_transition():
    m = PhysicalMetrics()
    r = m.rmse_transition_zone(uniform(8, 16, 500.0), uniform(8, 16, 100.0))
    assert math.isnan(r['rmse_transition'])
    assert abs(r['rmse_transition_pred'] - 400.0) < 1e-3


@pytest.mark.parametrize('value,cls', [(0.0, 'imperceptible'), (0.349, 'imperceptible'), (0.35, 'perceptible'), (0.40, 'disturbing'), (0.45, 'intolerable'), (1.0, 'intolerable'), (float('nan'), 'invalid'), (-0.1, 'invalid')])
def test_dgp_classes(value, cls):
    assert PhysicalMetrics().classify_dgp(value) == cls


def test_dgp_accuracy_excludes_invalid_and_empty():
    m = PhysicalMetrics()
    r = m.dgp_class_accuracy([0.1, float('nan')], [0.1, 0.5])
    assert r['accuracy'] == 100.0 and r['num_invalid'] == 1
    assert math.isnan(r['class_accuracy']['intolerable'])
    assert math.isnan(m.dgp_class_accuracy([], [])['accuracy'])


def test_pu21_psnr_peak_is_fixed():
    m = PhysicalMetrics()
    a = uniform(16, 32, 100.0)
    b = uniform(16, 32, 110.0)
    base = m.pu21_psnr(a, b)['pu21_psnr']
    a2, b2 = a.clone(), b.clone()
    a2[:, :, 0, 0] = 1e5
    b2[:, :, 0, 0] = 1e5
    assert abs(m.pu21_psnr(a2, b2)['pu21_psnr'] - base) < 0.1


def test_radiance_luma_option():
    img = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
    assert abs(PhysicalMetrics(luma='radiance').rgb_to_luminance(img).item() - 0.265) < 1e-6
    assert abs(PhysicalMetrics().rgb_to_luminance(img).item() - 0.2126) < 1e-6


def test_evaluate_runs_and_summarizes():
    r = PhysicalMetrics().evaluate(uniform(32, 64, 500.0), uniform(32, 64, 400.0))
    assert abs(r['summary']['delta_ev_rel'] - 25.0) < 0.1
    assert np.isfinite(r['summary']['pu21_psnr'])
