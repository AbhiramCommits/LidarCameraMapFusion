"""Unit tests for :mod:`lcmf.geometry`.

Every numeric expectation in this file is either hand-computed in the test body
or derived from an independent formulation (a brute-force loop, ``numpy.linalg``,
or the box's corner geometry) so that the tests are checking the implementation
rather than restating it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lcmf.geometry import (
    TransformLookupError,
    TransformTree,
    box_to_corners,
    clip_to_frustum,
    compose,
    interpolate_pose,
    invert_transform,
    make_transform,
    points_in_box,
    project_to_image,
    quat_multiply,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
    slerp,
    transform_points,
)

RNG = np.random.default_rng(20240607)


def random_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Uniformly-distributed random unit quaternion (w, x, y, z)."""
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------
def test_quat_normalize_scales_to_unit_length():
    q = quat_normalize([2.0, 0.0, 0.0, 0.0])
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0])


def test_quat_normalize_rejects_zero():
    with pytest.raises(ValueError):
        quat_normalize([0.0, 0.0, 0.0, 0.0])


def test_quat_to_rotmat_is_orthonormal_with_unit_determinant():
    for _ in range(25):
        R = quat_to_rotmat(random_quaternion(RNG))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_quat_to_rotmat_known_90_degree_yaw():
    """A rotation of +90 degrees about z maps x -> y, y -> -x."""
    q = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
    R = quat_to_rotmat(q)
    np.testing.assert_allclose(R @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(R @ np.array([0.0, 1.0, 0.0]), [-1.0, 0.0, 0.0], atol=1e-12)


def test_quaternion_rotmat_round_trip_random_rotations():
    """``rotmat_to_quat(quat_to_rotmat(q)) == q`` and the recovered R matches."""
    for _ in range(50):
        q = random_quaternion(RNG)
        R = quat_to_rotmat(q)
        q2 = rotmat_to_quat(R)
        np.testing.assert_allclose(quat_to_rotmat(q2), R, atol=1e-12)


def test_rotmat_to_quat_handles_180_degree_rotations():
    """The branch-on-largest-diagonal method must not blow up at pi."""
    for axis in np.eye(3):
        q = np.concatenate([[0.0], axis])
        R = quat_to_rotmat(q)
        np.testing.assert_allclose(quat_to_rotmat(rotmat_to_quat(R)), R, atol=1e-12)


def test_quat_multiply_matches_matrix_product():
    a = random_quaternion(RNG)
    b = random_quaternion(RNG)
    np.testing.assert_allclose(
        quat_to_rotmat(quat_multiply(a, b)), quat_to_rotmat(a) @ quat_to_rotmat(b), atol=1e-12
    )


def test_slerp_endpoints_and_midpoint():
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0]
    np.testing.assert_allclose(slerp(q0, q1, 0.0), q0, atol=1e-12)
    np.testing.assert_allclose(slerp(q0, q1, 1.0), q1, atol=1e-12)
    # Half way between identity and a 90 degree rotation is 45 degrees.
    expected = [math.cos(math.pi / 8), 0.0, math.sin(math.pi / 8), 0.0]
    np.testing.assert_allclose(slerp(q0, q1, 0.5), expected, atol=1e-12)


def test_slerp_takes_the_short_arc():
    q0 = [1.0, 0.0, 0.0, 0.0]
    # -q0 encodes the identity rotation too; slerp must not travel 360 degrees.
    q1_neg = [-1.0, 0.0, 0.0, 0.0]
    mid = slerp(q0, q1_neg, 0.5)
    np.testing.assert_allclose(np.abs(mid), [1.0, 0.0, 0.0, 0.0], atol=1e-9)


# ---------------------------------------------------------------------------
# Homogeneous transforms
# ---------------------------------------------------------------------------
def test_invert_transform_matches_numpy_linalg_inverse():
    for _ in range(20):
        T = make_transform(RNG.normal(size=3), random_quaternion(RNG))
        np.testing.assert_allclose(invert_transform(T), np.linalg.inv(T), atol=1e-10)


def test_transform_round_trip_restores_original_points():
    pts = RNG.normal(size=(64, 3)) * 5.0
    T = make_transform([1.5, -2.0, 3.25], random_quaternion(RNG))

    there = transform_points(T, pts)
    back = transform_points(invert_transform(T), there)
    np.testing.assert_allclose(back, pts, atol=1e-9)


def test_compose_is_associative_and_matches_matrix_product():
    A = make_transform(RNG.normal(size=3), random_quaternion(RNG))
    B = make_transform(RNG.normal(size=3), random_quaternion(RNG))
    C = make_transform(RNG.normal(size=3), random_quaternion(RNG))

    assert np.allclose(compose(A, B, C), A @ B @ C)
    assert np.allclose(compose(A, B, C), compose(A, compose(B, C)))
    assert np.allclose(compose(A, B, C), compose(compose(A, B), C))
    assert np.allclose(compose(), np.eye(4))


def test_compose_of_forward_and_inverse_is_identity():
    T = make_transform([4.0, 5.0, 6.0], random_quaternion(RNG))
    np.testing.assert_allclose(compose(T, invert_transform(T)), np.eye(4), atol=1e-12)


def test_transform_points_rejects_wrong_shape():
    with pytest.raises(ValueError):
        transform_points(np.eye(4), np.zeros((4, 2)))
    with pytest.raises(ValueError):
        invert_transform(np.eye(3))


def test_transform_points_handles_empty_input():
    out = transform_points(np.eye(4), np.zeros((0, 3)))
    assert out.shape == (0, 3)


def test_interpolate_pose_midpoint_is_geometric_midpoint():
    p0, p1 = [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    t, q = interpolate_pose(p0, q0, p1, q1, 0.25)
    np.testing.assert_allclose(t, [2.5, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(q, slerp(q0, q1, 0.25), atol=1e-12)


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------
K_TEST = np.array([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]])


def test_project_to_image_hand_computed_pixel():
    """Point (1, 2, 4) in the camera frame -> u = 320 + 1000*1/4, v = 240 + 1000*2/4."""
    uv, depth = project_to_image(np.array([[1.0, 2.0, 4.0]]), K_TEST)
    assert uv.shape == (1, 2)
    np.testing.assert_allclose(uv[0], [570.0, 740.0], atol=1e-9)
    np.testing.assert_allclose(depth, [4.0])


def test_project_to_image_centre_of_image_is_principal_point():
    uv, depth = project_to_image(np.array([[0.0, 0.0, 7.5]]), K_TEST)
    np.testing.assert_allclose(uv[0], [320.0, 240.0], atol=1e-12)
    np.testing.assert_allclose(depth, [7.5])


def test_clip_to_frustum_excludes_points_behind_the_camera():
    pts = np.array(
        [
            [0.0, 0.0, 5.0],  # dead centre, in front
            [0.0, 0.0, -5.0],  # behind the camera
            [0.0, 0.0, 0.5],  # in front but closer than min_depth
            [10.0, 0.0, 5.0],  # projects far outside the image on the right
            [0.0, -50.0, 5.0],  # far above the image
        ]
    )
    mask = clip_to_frustum(pts, K_TEST, 640, 480, min_depth=1.0, max_depth=80.0)
    assert mask.tolist() == [True, False, False, False, False]


def test_clip_to_frustum_respects_max_depth():
    pts = np.array([[0.0, 0.0, 100.0]])
    assert not clip_to_frustum(pts, K_TEST, 640, 480, max_depth=80.0)[0]


def test_clip_to_frustum_boundary_pixel_is_inclusive():
    pts = np.array([[0.0, 0.0, 1.0]])
    assert clip_to_frustum(pts, K_TEST, 640, 480)[0]


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------
def test_box_to_corners_geometry_is_exact():
    """An axis-aligned 4x2x1.6 box at the origin has the expected extents."""
    corners = box_to_corners([0.0, 0.0, 0.0], [2.0, 4.0, 1.6], 0.0)
    assert corners.shape == (8, 3)
    # size = (width, length, height) => x extent 4, y extent 2, z extent 1.6
    np.testing.assert_allclose(corners[:, 0].max() - corners[:, 0].min(), 4.0, atol=1e-12)
    np.testing.assert_allclose(corners[:, 1].max() - corners[:, 1].min(), 2.0, atol=1e-12)
    np.testing.assert_allclose(corners[:, 2].max() - corners[:, 2].min(), 1.6, atol=1e-12)
    np.testing.assert_allclose(corners.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)


def test_box_to_corners_yaw_rotates_about_z_only():
    corners = box_to_corners([1.0, 2.0, 3.0], [2.0, 4.0, 1.6], math.pi / 2.0)
    np.testing.assert_allclose(corners.mean(axis=0), [1.0, 2.0, 3.0], atol=1e-12)
    # After a 90 degree yaw the 4 m length runs along y.
    np.testing.assert_allclose(corners[:, 1].max() - corners[:, 1].min(), 4.0, atol=1e-9)
    np.testing.assert_allclose(corners[:, 0].max() - corners[:, 0].min(), 2.0, atol=1e-9)


def brute_force_points_in_box(pts, center, size, yaw):
    """Independent containment check built from the box's corner geometry.

    The three box axes are recovered from the corner set, so this does not reuse
    the rotation shortcut that :func:`points_in_box` uses.
    """
    corners = box_to_corners(center, size, yaw)
    center = np.asarray(center, dtype=float)
    x_axis = corners[0] - corners[3]
    y_axis = corners[0] - corners[1]
    z_axis = corners[0] - corners[4]
    axes = np.stack([x_axis, y_axis, z_axis])
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    half = np.array([np.linalg.norm(x_axis), np.linalg.norm(y_axis), np.linalg.norm(z_axis)]) / 2.0
    local = (pts - center) @ axes.T
    return np.all(np.abs(local) <= half[None, :] + 1e-12, axis=1), local, half


def test_points_in_box_matches_brute_force_for_random_yaw():
    center = [3.0, -2.0, 1.0]
    size = [2.0, 4.5, 1.7]
    for yaw in (0.0, 0.4, -1.1, 2.7, math.pi):
        pts = RNG.normal(size=(500, 3)) * 3.0 + np.asarray(center)
        got = points_in_box(pts, center, size, yaw)
        want, _, _ = brute_force_points_in_box(pts, center, size, yaw)
        np.testing.assert_array_equal(got, want)


def test_points_in_box_is_translation_and_rotation_invariant():
    pts = RNG.normal(size=(200, 3)) * 2.0
    base = points_in_box(pts, [0.0, 0.0, 0.0], [2.0, 4.0, 1.5], 0.0)
    moved = points_in_box(pts + [5.0, -3.0, 0.5], [5.0, -3.0, 0.5], [2.0, 4.0, 1.5], 0.0)
    np.testing.assert_array_equal(base, moved)


def test_points_in_box_empty_input():
    mask = points_in_box(np.zeros((0, 3)), [0, 0, 0], [1, 1, 1], 0.0)
    assert mask.shape == (0,)


# ---------------------------------------------------------------------------
# TransformTree
# ---------------------------------------------------------------------------
def _simple_tree() -> TransformTree:
    tree = TransformTree()
    tree.add_transform("ego", "lidar", make_transform([0.0, 0.0, 2.0], [1, 0, 0, 0]))
    tree.add_transform("ego", "cam", make_transform([1.0, 0.0, 1.0], [1, 0, 0, 0]))
    tree.add_timed_transform(
        "global",
        "ego",
        [0.0, 1.0],
        [make_transform([0.0, 0.0, 0.0], [1, 0, 0, 0]), make_transform([10.0, 0.0, 0.0], [1, 0, 0, 0])],
    )
    return tree


def test_transform_tree_lookup_chains_and_inverts():
    tree = _simple_tree()
    # lidar -> global at t=0 is just the mounting offset.
    np.testing.assert_allclose(tree.lookup("lidar", "global", 0.0)[:3, 3], [0.0, 0.0, 2.0], atol=1e-12)
    # at t=1 the ego has moved 10 m in x.
    np.testing.assert_allclose(tree.lookup("lidar", "global", 1.0)[:3, 3], [10.0, 0.0, 2.0], atol=1e-12)


def test_transform_tree_lookup_to_self_is_identity():
    tree = _simple_tree()
    np.testing.assert_allclose(tree.lookup("lidar", "lidar", 0.5), np.eye(4))


def test_transform_tree_lookup_between_two_sensors():
    tree = _simple_tree()
    T = tree.lookup("lidar", "cam")
    # cam sits at (1, 0, 1), lidar at (0, 0, 2) -> lidar origin is (0,0,2) in
    # the cam frame, i.e. 1 m below and 1 m behind.
    np.testing.assert_allclose(T[:3, 3], [-1.0, 0.0, 1.0], atol=1e-12)


def test_transform_tree_interpolates_timed_edges():
    tree = _simple_tree()
    np.testing.assert_allclose(tree.lookup("ego", "global", 0.25)[:3, 3], [2.5, 0.0, 0.0], atol=1e-9)


def test_transform_tree_clamps_outside_the_sampled_range():
    tree = _simple_tree()
    np.testing.assert_allclose(tree.lookup("ego", "global", -5.0)[:3, 3], [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(tree.lookup("ego", "global", 99.0)[:3, 3], [10.0, 0.0, 0.0], atol=1e-12)


def test_transform_tree_unreachable_frame_raises_clear_error():
    tree = _simple_tree()
    with pytest.raises(TransformLookupError) as excinfo:
        tree.lookup("lidar", "not_a_frame", 0.0)
    assert "not_a_frame" in str(excinfo.value)
    assert "lidar" in str(excinfo.value)


def test_transform_tree_disconnected_frames_raise():
    tree = TransformTree()
    tree.add_transform("a", "b", np.eye(4))
    tree.add_transform("c", "d", np.eye(4))
    with pytest.raises(TransformLookupError):
        tree.lookup("b", "c", 0.0)


def test_transform_tree_timed_lookup_requires_timestamp():
    tree = _simple_tree()
    with pytest.raises(TransformLookupError):
        tree.lookup("ego", "global")


def test_transform_tree_frames_property():
    tree = _simple_tree()
    assert tree.frames == {"ego", "lidar", "cam", "global"}


def test_transform_tree_from_calibrations_matches_manual_chain():
    calib = {"lidar": make_transform([0, 0, 2], [1, 0, 0, 0])}
    poses = [make_transform([1, 2, 3], [1, 0, 0, 0])]
    tree = TransformTree.from_calibrations(calib, [0.0], poses)
    np.testing.assert_allclose(
        tree.lookup("lidar", "global", 0.0),
        compose(poses[0], calib["lidar"]),
        atol=1e-12,
    )
