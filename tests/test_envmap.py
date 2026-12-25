import numpy as np

from skylibs.envmap import EnvironmentMap, rotation_matrix


def _rotate(data, **kwargs):
    env = EnvironmentMap(data.copy(), 'latlong')
    env.rotate('DCM', rotation_matrix(**kwargs))
    return env.data


def test_identity_keeps_impulse_peak():
    data = np.zeros((64, 128, 3), dtype=np.float32)
    data[20, 50] = 1e5
    out = _rotate(data, azimuth=0, elevation=0, roll=0)
    assert out.max() > 0.99 * 1e5


def test_half_turn_keeps_seam_line():
    data = np.zeros((64, 128, 3), dtype=np.float32)
    data[:, 64] = 1000.0
    out = _rotate(data, azimuth=np.pi, elevation=0, roll=0)
    profile = out[32, :, 0]
    assert abs(profile.max() - 1000.0) < 1.0 or abs(profile[0] + profile[-1] - 1000.0) < 1.0
    assert abs(profile.sum() - 1000.0) < 1.0


def test_rotation_has_no_nan_or_negative_and_keeps_energy():
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 100, (64, 128, 3)).astype(np.float32)
    out = _rotate(data, azimuth=0, elevation=0.2, roll=0.1)
    assert np.isfinite(out).all()
    assert out.min() >= 0
    lat = np.pi / 2 - (np.arange(64) + 0.5) / 64 * np.pi
    weight = np.cos(lat)[:, None, None]
    assert abs((out * weight).sum() / (data * weight).sum() - 1) < 0.01


def test_rotate_supports_extra_channel():
    data = np.ones((32, 64, 4), dtype=np.float32)
    out = _rotate(data, azimuth=0, elevation=0.1, roll=0.0)
    assert out.shape == (32, 64, 4)
