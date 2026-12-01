import numpy as np

from vlzsreid.retrieval.tcfg import combine_score, spatial_kernel, temporal_encoding, time_kernel


def test_temporal_encoding_shape_and_range():
    scalar = temporal_encoding(10.0, dt=16)
    assert scalar.shape == (16,)
    assert np.all(scalar >= -1.0) and np.all(scalar <= 1.0)

    batch = temporal_encoding(np.array([0.0, 10.0, 100.0]), dt=16)
    assert batch.shape == (3, 16)
    assert np.allclose(batch[0], temporal_encoding(0.0, dt=16))


def test_time_kernel_plateau_and_tails():
    # Inside the transition window: 1.
    assert time_kernel(0.0, -40.0, 40.0, 20.0, slack=10.0) == 1.0
    assert time_kernel(30.0, -40.0, 40.0, 20.0, slack=10.0) == 1.0
    # Early within slack: allowed (overlapping cameras / async workers).
    assert time_kernel(-45.0, -40.0, 40.0, 20.0, slack=10.0) > 0.0
    # Too early: rejected.
    assert time_kernel(-60.0, -40.0, 40.0, 20.0, slack=10.0) == 0.0
    # Late: decays but stays positive.
    late = time_kernel(100.0, -40.0, 40.0, 20.0, slack=10.0)
    assert 0.0 < late < 1.0


def test_spatial_kernel():
    assert spatial_kernel(None) == 1.0
    assert spatial_kernel(0.0, mu_s=5.0, sigma_s=5.0) == 1.0
    assert spatial_kernel(5.0, mu_s=5.0, sigma_s=5.0) == 1.0
    assert 0.0 < spatial_kernel(10.0, mu_s=5.0, sigma_s=5.0) < 1.0


def test_combine_score_parts():
    score, parts = combine_score(
        0.9,
        1.0,
        10.0,
        min_time=-40.0,
        max_time=40.0,
        sigma_time=20.0,
        mu_s=5.0,
        sigma_s=5.0,
        slack=10.0,
    )
    assert 0.0 < score <= 0.9
    assert parts["appearance"] == 0.9
    assert parts["temporal"] == 1.0
    assert parts["spatial"] < 1.0
