"""Unit tests for :mod:`lcmf.fusion` and :mod:`lcmf.preprocess` behaviour that
belongs to the projection/association stage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lcmf.fusion import (
    BoxEgo,
    associate_points_to_boxes,
    bbox2d_from_points,
    bbox_iou,
    corners_to_bbox2d,
    expected_points_at_range,
    make_camera_projector,
    per_object_features,
    project_box_corners,
    project_lidar_to_camera,
    transfer_boxes_to_frame,
)
from lcmf.geometry import (
    TransformTree,
    box_to_corners,
    make_transform,
    rotmat_to_quat,
    transform_points,
)
from lcmf.preprocess import ego_motion_compensate, frustum_crop
from lcmf.readers.base import BoundingBox3D, EgoPose

RNG = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def forward_camera_tree(
    translation=(0.0, 0.0, 0.0), yaw_deg: float = 0.0, with_global: bool = True
) -> TransformTree:
    """A tree with a camera looking along the ego +x axis."""
    base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R = yaw @ base
    tree = TransformTree()
    tree.add_transform("ego", "cam", make_transform(translation, rotmat_to_quat(R)))
    tree.add_transform("ego", "lidar", make_transform([0.0, 0.0, 1.84], [1, 0, 0, 0]))
    if with_global:
        tree.add_timed_transform("global", "ego", [0.0], [np.eye(4)])
    return tree


K_TEST = np.array([[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]])
IMAGE = (1600, 900)


def test_project_lidar_to_camera_hand_computed_pixel():
    """A point 10 m straight ahead of the lidar lands on the camera principal point."""
    tree = forward_camera_tree(with_global=False)
    pts_lidar = np.array([[10.0, 0.0, -1.84]])  # back to ego (10, 0, 0)
    out = project_lidar_to_camera(pts_lidar, tree, "lidar", "cam", K_TEST, IMAGE, timestamp=0.0)
    np.testing.assert_allclose(out["uv"][0], [800.0, 450.0], atol=1e-6)
    np.testing.assert_allclose(out["depth"][0], 10.0, atol=1e-9)
    assert out["keep_mask"][0]
    assert out["transform"].shape == (4, 4)


def test_project_lidar_to_camera_masks_points_behind_the_camera():
    tree = forward_camera_tree(with_global=False)
    pts_lidar = np.array([[10.0, 0.0, -1.84], [-10.0, 0.0, -1.84]])
    out = project_lidar_to_camera(pts_lidar, tree, "lidar", "cam", K_TEST, IMAGE, timestamp=0.0)
    assert out["keep_mask"].tolist() == [True, False]


def test_projection_transform_inverts_back_to_the_original_point():
    """Composing the reported transform with its inverse recovers the input."""
    from lcmf.geometry import invert_transform

    tree = forward_camera_tree(translation=(1.7, 0.0, 1.55))
    pts_lidar = RNG.normal(size=(32, 3)) * 3.0 + np.array([10.0, 0.0, -1.84])
    out = project_lidar_to_camera(pts_lidar, tree, "lidar", "cam", K_TEST, IMAGE, timestamp=0.0)
    back = transform_points(invert_transform(out["transform"]), out["pts_cam"])
    np.testing.assert_allclose(back, pts_lidar, atol=1e-9)


def test_frustum_crop_mask_matches_projection_mask():
    tree = forward_camera_tree(with_global=False)
    pts_lidar = RNG.normal(size=(500, 5)) * 8.0
    mask = frustum_crop(
        pts_lidar, tree, "cam", K_TEST, IMAGE, lidar_frame="lidar", min_depth=1.0, max_depth=80.0
    )
    direct = project_lidar_to_camera(pts_lidar, tree, "lidar", "cam", K_TEST, IMAGE, timestamp=0.0)
    np.testing.assert_array_equal(mask, direct["keep_mask"])


def test_transfer_boxes_to_frame_moves_and_rotates_yaw():
    tree = TransformTree()
    # ego at (10, 5) heading +90 degrees, i.e. facing +y.
    heading = math.pi / 2.0
    tree.add_timed_transform(
        "global",
        "ego",
        [0.0],
        [make_transform([10.0, 5.0, 0.0], [math.cos(heading / 2), 0, 0, math.sin(heading / 2)])],
    )
    box = BoundingBox3D(
        track_id="t",
        category="vehicle.car",
        center=np.array([10.0, 15.0, 0.9]),  # 10 m ahead of the ego
        size=np.array([1.9, 4.6, 1.7]),
        yaw=heading,
    )
    out = transfer_boxes_to_frame([box], tree, "global", "ego", 0.0)[0]
    np.testing.assert_allclose(out.center, [10.0, 0.0, 0.9], atol=1e-9)
    assert np.isclose(out.yaw, 0.0, atol=1e-9)


def test_associate_points_to_boxes_assigns_only_contained_points():
    boxes = [
        BoxEgo(center=np.array([10.0, 0.0, 0.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0),
        BoxEgo(center=np.array([-10.0, 0.0, 0.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0),
    ]
    pts = np.array(
        [
            [10.0, 0.0, 0.0],  # in box 0
            [-10.0, 0.0, 0.0],  # in box 1
            [0.0, 0.0, 0.0],  # in neither
            [11.9, 0.9, 0.9],  # inside box 0
        ]
    )
    per_box, point_box = associate_points_to_boxes(pts, boxes)
    assert sorted(per_box[0].tolist()) == [0, 3]
    assert sorted(per_box[1].tolist()) == [1]
    assert point_box.tolist() == [0, 1, -1, 0]


def test_associate_points_to_boxes_handles_rotation():
    box = BoxEgo(center=np.array([0.0, 0.0, 0.0]), size=np.array([2.0, 8.0, 2.0]), yaw=math.pi / 2)
    # After a 90 degree yaw the 8 m length runs along y.
    pts = np.array([[0.0, 3.5, 0.0], [3.5, 0.0, 0.0]])
    per_box, point_box = associate_points_to_boxes(pts, [box])
    assert per_box[0].tolist() == [0]
    assert point_box.tolist() == [0, -1]


def test_associate_points_to_overlapping_boxes_picks_nearest_centre():
    boxes = [
        BoxEgo(center=np.array([0.0, 0.0, 0.0]), size=np.array([2.0, 2.0, 2.0]), yaw=0.0),
        BoxEgo(center=np.array([0.5, 0.0, 0.0]), size=np.array([2.0, 2.0, 2.0]), yaw=0.0),
    ]
    pts = np.array([[0.6, 0.0, 0.0]])
    _, point_box = associate_points_to_boxes(pts, boxes)
    assert point_box.tolist() == [1]


def test_per_object_features_counts_points_and_range():
    boxes = [BoxEgo(center=np.array([20.0, 0.0, 0.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0,
                    track_id="a", category="vehicle.car")]
    # 50 points spread on the rear face of the box.
    pts = np.stack(
        [
            np.full(50, 18.0),
            RNG.uniform(-1.0, 1.0, 50),
            RNG.uniform(-1.0, 1.0, 50),
        ],
        axis=1,
    )
    assoc = associate_points_to_boxes(pts, boxes)
    feats = per_object_features(boxes, assoc, points_ego=pts)
    assert len(feats) == 1
    assert feats[0]["num_lidar_points"] == 50
    assert np.isclose(feats[0]["range_m"], 20.0, atol=1e-9)
    assert feats[0]["mean_depth"] < 20.0  # observed points sit on the near face
    assert feats[0]["occlusion_ratio"] > 0.0


def test_per_object_features_marks_visibility_with_a_camera():
    tree = forward_camera_tree(with_global=False)
    projector = make_camera_projector(tree, "cam", K_TEST, IMAGE)
    box = BoxEgo(center=np.array([15.0, 0.0, 0.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0,
                 track_id="a", category="vehicle.car")
    pts = box_to_corners(box.center, box.size, box.yaw)
    assoc = associate_points_to_boxes(pts, [box])
    feats = per_object_features([box], assoc, projector=projector, points_ego=pts)
    assert feats[0]["visible"] is True
    assert feats[0]["bbox2d"] is not None
    x1, y1, x2, y2 = feats[0]["bbox2d"]
    assert 0.0 <= x1 < x2 <= IMAGE[0]
    assert 0.0 <= y1 < y2 <= IMAGE[1]


def test_per_object_features_without_camera_is_not_visible():
    box = BoxEgo(center=np.array([15.0, 0.0, 0.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0)
    pts = box_to_corners(box.center, box.size, box.yaw)
    assoc = associate_points_to_boxes(pts, [box])
    feats = per_object_features([box], assoc, points_ego=pts)
    assert feats[0]["visible"] is False
    assert feats[0]["bbox2d"] is None


def test_projected_box_corners_iou_with_points_derived_hull():
    """Ground-truth corner boxes and the points-derived hull agree on synthetic data."""
    tree = forward_camera_tree(with_global=False)
    projector = make_camera_projector(tree, "cam", K_TEST, IMAGE)
    box = BoxEgo(center=np.array([12.0, 0.0, 0.0]), size=np.array([1.9, 4.6, 1.7]), yaw=0.0)

    # Sample points on every face of the box (a dense, noise-free point cloud).
    surface = _sample_box_surface(box, per_edge=12)
    assoc = associate_points_to_boxes(surface, [box])
    feats = per_object_features([box], assoc, projector=projector, points_ego=surface)
    _, uv, depth = project_box_corners(box, projector)
    bbox_from_corners = corners_to_bbox2d(uv, depth, IMAGE)

    # Recompute the points hull directly from the projected surface points.
    puv, _pdepth, pmask = projector.project(surface)
    bbox_from_points = bbox2d_from_points(puv[pmask])
    assert bbox_from_corners is not None and bbox_from_points is not None
    assert bbox_iou(bbox_from_corners, bbox_from_points) > 0.5


def _sample_box_surface(box: BoxEgo, per_edge: int = 10) -> np.ndarray:
    """Dense sample of the six faces of an oriented box (used as fake LiDAR returns)."""
    corners = box_to_corners(box.center, box.size, box.yaw)
    length = box.size[1]
    width = box.size[0]
    height = box.size[2]
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    faces = []
    for u in np.linspace(-0.5, 0.5, per_edge):
        for v in np.linspace(-0.5, 0.5, per_edge):
            faces.append([u * length, v * width, -0.5 * height])
            faces.append([u * length, v * width, 0.5 * height])
            faces.append([u * length, -0.5 * width, v * height])
            faces.append([u * length, 0.5 * width, v * height])
            faces.append([-0.5 * length, u * width, v * height])
            faces.append([0.5 * length, u * width, v * height])
    local = np.array(faces)
    assert corners.shape == (8, 3)
    return local @ rot.T + box.center


def test_bbox_iou_against_hand_computed_values():
    a = np.array([0.0, 0.0, 9.0, 9.0])  # 10x10
    b = np.array([0.0, 0.0, 9.0, 9.0])
    assert np.isclose(bbox_iou(a, b), 1.0)
    # Disjoint boxes.
    assert bbox_iou(a, np.array([100.0, 100.0, 110.0, 110.0])) == 0.0
    # Half-overlap: intersection is 5x10 = 50, union = 100 + 100 - 50 = 150.
    assert np.isclose(bbox_iou(a, np.array([5.0, 0.0, 14.0, 9.0])), 50.0 / 150.0)


def test_bbox_iou_handles_none():
    assert bbox_iou(None, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0


def test_expected_points_at_range_follows_inverse_square():
    assert np.isclose(expected_points_at_range(20.0), 150.0)
    assert np.isclose(expected_points_at_range(40.0), 150.0 / 4.0)
    assert np.isclose(expected_points_at_range(10.0), 150.0 * 4.0)


# ---------------------------------------------------------------------------
# Ego-motion compensation
# ---------------------------------------------------------------------------
def _straight_line_setup(speed: float = 10.0, n: int = 21, wall_x: float = 30.0):
    """Ego driving along +x at ``speed`` m/s, measuring a wall perpendicular to it.

    The stored cloud is expressed in the sensor frame at each point's own capture
    instant (what a real LiDAR driver emits), so a wall the car is approaching is
    smeared along x by ``speed * sweep_period`` metres.
    """
    dt = 0.1
    lidar_z = 1.84
    times = np.arange(n, dtype=float) * dt
    poses = [
        EgoPose(
            timestamp=float(t),
            translation=np.array([speed * t, 0.0, 0.0]),
            rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        for t in times
    ]
    tree = TransformTree()
    tree.add_transform("ego", "lidar", make_transform([0.0, 0.0, lidar_z], [1, 0, 0, 0]))
    tree.add_timed_transform(
        "global", "ego", times, [p.to_matrix() for p in poses]
    )

    azimuth = np.linspace(-1.3, 1.3, 400)
    t_off = (azimuth + math.pi) / (2.0 * math.pi) * 0.1
    pts = np.zeros((azimuth.size, 5))
    for i, (a, off) in enumerate(zip(azimuth, t_off, strict=True)):
        t_i = off
        origin_x = speed * t_i
        r = (wall_x - origin_x) / math.cos(a)
        # Sensor-frame (capture-time) coordinates of the return.
        pts[i, 0] = r * math.cos(a)
        pts[i, 1] = r * math.sin(a)
        pts[i, 2] = 0.0
        pts[i, 3] = 0.7
        pts[i, 4] = off
    return pts, poses, tree


def test_ego_motion_compensation_reduces_static_structure_spread():
    pts, poses, tree = _straight_line_setup()
    spread_before = float(np.std(pts[:, 0]))
    compensated = ego_motion_compensate(pts, poses, ref_timestamp=0.0, tree=tree, lidar_frame="lidar")
    spread_after = float(np.std(compensated[:, 0]))
    assert spread_before > 0.1, "the synthetic sweep should actually be distorted"
    assert spread_after < 0.5 * spread_before, (
        f"spread only dropped from {spread_before:.4f} to {spread_after:.4f}"
    )


def test_ego_motion_compensation_preserves_extra_columns():
    pts, poses, tree = _straight_line_setup(n=5)
    out = ego_motion_compensate(pts, poses, ref_timestamp=0.0, tree=tree, lidar_frame="lidar")
    np.testing.assert_allclose(out[:, 3:], pts[:, 3:])
    assert out.shape == pts.shape


def test_ego_motion_compensation_is_identity_for_a_stationary_vehicle():
    dt = 0.1
    poses = [
        EgoPose(timestamp=float(i) * dt, translation=np.array([0.0, 0.0, 0.0]), rotation=np.array([1.0, 0, 0, 0]))
        for i in range(5)
    ]
    tree = TransformTree()
    tree.add_transform("ego", "lidar", make_transform([0.0, 0.0, 1.84], [1, 0, 0, 0]))
    tree.add_timed_transform("global", "ego", [p.timestamp for p in poses], [p.to_matrix() for p in poses])
    pts = np.array([[1.0, 2.0, 0.0, 0.5, 0.0], [3.0, 4.0, 0.0, 0.5, 0.05]])
    out = ego_motion_compensate(pts, poses, ref_timestamp=0.0, tree=tree, lidar_frame="lidar")
    # The output is in the *ego* frame, so the 1.84 m sensor mounting offset is
    # added to z; a stationary vehicle must not change anything else.
    expected = pts[:, :3] + np.array([0.0, 0.0, 1.84])
    np.testing.assert_allclose(out[:, :3], expected, atol=1e-12)


def test_ego_motion_compensation_rejects_missing_time_column():
    with pytest.raises(ValueError):
        ego_motion_compensate(np.zeros((4, 3)), [], 0.0, TransformTree())
