"""Unit tests for :mod:`lcmf.preprocess`."""

from __future__ import annotations

import numpy as np
import pytest

from lcmf.preprocess import (
    fit_plane_ransac,
    interpolate_pose,
    interpolate_poses,
    open3d_available,
    remove_ground,
    voxel_downsample,
    voxel_downsample_o3d,
)

RNG = np.random.default_rng(99)


# ---------------------------------------------------------------------------
# Voxel downsampling
# ---------------------------------------------------------------------------
def test_voxel_downsample_is_deterministic():
    pts = RNG.normal(size=(5000, 5))
    a = voxel_downsample(pts, 0.5)
    b = voxel_downsample(pts, 0.5)
    np.testing.assert_array_equal(a, b)


def test_voxel_downsample_is_permutation_invariant():
    """Different input orderings must produce the same set of voxel centroids."""
    pts = RNG.normal(size=(3000, 3)) * 2.0
    order = RNG.permutation(pts.shape[0])
    a = voxel_downsample(pts, 0.4)
    b = voxel_downsample(pts[order], 0.4)
    # np.unique sorts by voxel key, so the two outputs line up exactly.
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_voxel_downsample_computes_the_mean_of_each_voxel():
    pts = np.array(
        [
            [0.05, 0.05, 0.05],
            [0.15, 0.15, 0.15],  # same 0.2 m voxel as the first point
            [5.0, 5.0, 5.0],
        ]
    )
    out = voxel_downsample(pts, 0.2)
    assert out.shape == (2, 3)
    np.testing.assert_allclose(out[0], [0.1, 0.1, 0.1], atol=1e-12)
    np.testing.assert_allclose(out[1], [5.0, 5.0, 5.0], atol=1e-12)


def test_voxel_downsample_carries_extra_columns():
    pts = np.array([[0.0, 0.0, 0.0, 10.0], [0.0, 0.0, 0.0, 20.0]])
    out = voxel_downsample(pts, 0.5)
    assert out.shape == (1, 4)
    np.testing.assert_allclose(out[0], [0.0, 0.0, 0.0, 15.0])


def test_voxel_downsample_never_grows_the_cloud():
    pts = RNG.normal(size=(2000, 3))
    out = voxel_downsample(pts, 0.25)
    assert 0 < out.shape[0] <= pts.shape[0]


def test_voxel_downsample_rejects_bad_arguments():
    with pytest.raises(ValueError):
        voxel_downsample(np.zeros((4, 2)), 0.5)
    with pytest.raises(ValueError):
        voxel_downsample(np.zeros((4, 3)), 0.0)


def test_voxel_downsample_handles_empty_input():
    assert voxel_downsample(np.zeros((0, 3)), 0.5).shape == (0, 3)


def test_open3d_available_returns_a_bool():
    assert isinstance(open3d_available(), bool)


@pytest.mark.skipif(not open3d_available(), reason="open3d is not installed")
def test_voxel_downsample_matches_open3d_within_two_percent():
    """Our hash-grid and Open3D's voxel grid use different origins, so compare counts."""
    pts = RNG.normal(size=(20000, 3)) * 5.0
    mine = voxel_downsample(pts, 0.3)
    theirs = voxel_downsample_o3d(pts, 0.3)
    ratio = mine.shape[0] / theirs.shape[0]
    assert 0.98 <= ratio <= 1.02, f"point counts differ by more than 2% (ratio {ratio:.4f})"


# ---------------------------------------------------------------------------
# Pose interpolation
# ---------------------------------------------------------------------------
def test_interpolate_poses_matches_the_scalar_implementation():
    times = np.array([0.0, 0.5, 1.0, 1.5])
    translations = RNG.normal(size=(4, 3))
    quats = RNG.normal(size=(4, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    queries = np.array([0.0, 0.25, 0.5, 0.9, 1.5, 2.0])

    R, t = interpolate_poses(times, translations, quats, queries)
    for i, q in enumerate(queries):
        lo = int(np.clip(np.searchsorted(times, q, side="right") - 1, 0, len(times) - 2))
        hi = lo + 1
        span = times[hi] - times[lo]
        alpha = float(np.clip((q - times[lo]) / span, 0.0, 1.0))
        exp_t, exp_q = interpolate_pose(translations[lo], quats[lo], translations[hi], quats[hi], alpha)
        np.testing.assert_allclose(t[i], exp_t, atol=1e-9)
        from lcmf.geometry import quat_to_rotmat

        np.testing.assert_allclose(R[i], quat_to_rotmat(exp_q), atol=1e-9)


def test_interpolate_poses_clamps_outside_the_sampled_range():
    times = np.array([0.0, 1.0])
    translations = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    quats = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
    _R, t = interpolate_poses(times, translations, quats, np.array([-5.0, 99.0]))
    np.testing.assert_allclose(t[0], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(t[1], [10.0, 0.0, 0.0], atol=1e-12)


def test_interpolate_poses_needs_two_poses():
    with pytest.raises(ValueError):
        interpolate_poses([0.0], np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.array([0.0]))


# ---------------------------------------------------------------------------
# Ground removal
# ---------------------------------------------------------------------------
def test_remove_ground_with_z_threshold():
    pts = np.array([[0.0, 0.0, -1.8], [1.0, 0.0, -1.5], [2.0, 0.0, 0.5], [3.0, 0.0, 2.0]])
    mask = remove_ground(pts, -1.0, method="z")
    assert mask.tolist() == [False, False, True, True]


def test_remove_ground_z_requires_a_threshold():
    with pytest.raises(ValueError):
        remove_ground(np.zeros((3, 3)), None, method="z")


def test_remove_ground_rejects_unknown_method():
    with pytest.raises(ValueError):
        remove_ground(np.zeros((3, 3)), method="magic")


def test_fit_plane_ransac_recovers_a_known_plane():
    rng = np.random.default_rng(5)
    n = 2000
    xy = rng.uniform(-10, 10, size=(n, 2))
    z = -1.5 + 0.02 * xy[:, 0]  # a very slightly tilted ground plane
    pts = np.stack([xy[:, 0], xy[:, 1], z], axis=1)
    outliers = rng.uniform(-10, 10, size=(200, 3)) + np.array([0, 0, 5.0])
    all_pts = np.vstack([pts, outliers])

    normal, offset, inliers = fit_plane_ransac(all_pts, distance_threshold=0.05, num_iterations=200, seed=1)
    insiders = int(inliers.sum())
    assert insiders >= n * 0.9
    # The plane normal should be close to the analytic one: -0.02 x - z = 1.5.
    expected = np.array([-0.02, 0.0, -1.0])
    expected = expected / np.linalg.norm(expected)
    assert abs(float(normal @ expected)) > 0.999


def test_remove_ground_ransac_keeps_points_above_a_flat_ground():
    rng = np.random.default_rng(11)
    ground = np.stack(
        [rng.uniform(-20, 20, 4000), rng.uniform(-20, 20, 4000), rng.normal(-1.7, 0.02, 4000)], axis=1
    )
    wall = np.stack(
        [np.full(200, 8.0), rng.uniform(-5, 5, 200), rng.uniform(0.0, 4.0, 200)], axis=1
    )
    pts = np.vstack([ground, wall])
    keep = remove_ground(pts, method="ransac", distance_threshold=0.05, num_iterations=200)
    assert keep.sum() >= 190  # the wall survives
    # The vast majority of ground points are dropped.
    assert keep[:4000].sum() < 200


def test_remove_ground_needs_three_points_for_ransac():
    with pytest.raises(ValueError):
        remove_ground(np.zeros((2, 3)), method="ransac")


def test_remove_ground_handles_empty_input():
    assert remove_ground(np.zeros((0, 3)), method="ransac").shape == (0,)
