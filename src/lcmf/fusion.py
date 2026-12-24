"""Calibrated LiDAR -> camera projection and per-object point association.

This module turns a LiDAR sweep plus a transform tree into the per-object
features the record builder consumes: how many points hit each annotated object,
how far away it is, whether it is inside a camera frustum, its 2D image box and
a rough occlusion estimate.

All spatial inputs are documented per function; the convention throughout is
``x`` forward, ``y`` left, ``z`` up (ego frame) and the OpenCV optical frame for
cameras.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import (
    TransformTree,
    box_to_corners,
    clip_to_frustum,
    points_in_box,
    project_to_image,
    transform_points,
)

__all__ = [
    "BoxEgo",
    "CameraProjector",
    "project_lidar_to_camera",
    "make_camera_projector",
    "transfer_boxes_to_frame",
    "associate_points_to_boxes",
    "per_object_features",
    "project_box_corners",
    "corners_to_bbox2d",
    "bbox2d_from_points",
    "bbox_iou",
    "expected_points_at_range",
    "EXPECTED_POINTS_AT_20M",
]

#: Inverse-square point-density model used for the occlusion estimate: an object
#: at 20 m is expected to return this many points from a 32-beam sweep.
EXPECTED_POINTS_AT_20M = 150.0
_REFERENCE_RANGE = 20.0


def expected_points_at_range(range_m: float | np.ndarray) -> np.ndarray:
    """Expected LiDAR returns for an object at ``range_m`` metres.

    A deliberately simple inverse-square sensor model.  It is *not* a calibrated
    sensor model -- it exists so the pipeline can report an occlusion-ish ratio
    (observed / expected) that flags objects whose returns are far fewer than
    their range would suggest, which is what a partially occluded object looks
    like in a single sweep.
    """
    r = np.maximum(np.asarray(range_m, dtype=np.float64), 1e-3)
    return EXPECTED_POINTS_AT_20M * (_REFERENCE_RANGE / r) ** 2


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------
@dataclass
class BoxEgo:
    """An oriented 3D box in the ego frame (nuScenes ``wlh`` size ordering)."""

    center: np.ndarray
    size: np.ndarray
    yaw: float
    track_id: str = ""
    category: str = ""
    source: Any = None

    @property
    def range_m(self) -> float:
        return float(np.linalg.norm(self.center))


def _as_box(b: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Coerce ``BoxEgo``/``BoundingBox3D``/``(center, size, yaw)`` into a triple."""
    if isinstance(b, BoxEgo):
        return b.center, b.size, b.yaw
    if hasattr(b, "center") and hasattr(b, "size") and hasattr(b, "yaw"):
        return (
            np.asarray(b.center, dtype=np.float64),
            np.asarray(b.size, dtype=np.float64),
            float(b.yaw),
        )
    center, size, yaw = b  # tuple form
    return (
        np.asarray(center, dtype=np.float64),
        np.asarray(size, dtype=np.float64),
        float(yaw),
    )


def transfer_boxes_to_frame(
    boxes: Iterable[Any],
    tree: TransformTree,
    src_frame: str,
    dst_frame: str,
    timestamp: float,
) -> list[BoxEgo]:
    """Move annotation boxes from ``src_frame`` (usually global) into ``dst_frame``.

    Box centres are rigidly transformed; the yaw is recomputed from the box's
    transformed forward axis so the result stays correct for arbitrary rotations
    (not just planar ones).
    """
    # lookup(src, dst) returns T with p_dst = T @ p_src.
    T = tree.lookup(src_frame, dst_frame, timestamp)
    R = T[:3, :3]
    out: list[BoxEgo] = []
    for b in boxes:
        center, size, yaw = _as_box(b)
        center_dst = transform_points(T, center.reshape(1, 3))[0]
        forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        forward_dst = R @ forward
        yaw_dst = float(np.arctan2(forward_dst[1], forward_dst[0]))
        out.append(
            BoxEgo(
                center=center_dst,
                size=size,
                yaw=yaw_dst,
                track_id=getattr(b, "track_id", ""),
                category=getattr(b, "category", ""),
                source=b,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Camera projection
# ---------------------------------------------------------------------------
@dataclass
class CameraProjector:
    """Everything needed to project ego-frame points into one camera image."""

    name: str
    K: np.ndarray
    width: int
    height: int
    transform_ego_to_camera: np.ndarray
    min_depth: float = 1.0
    max_depth: float = 80.0

    def project(self, pts_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ego-frame points; returns ``(uv, depth, inside_frustum_mask)``."""
        pts_cam = transform_points(self.transform_ego_to_camera, np.asarray(pts_ego)[:, :3])
        uv, depth = project_to_image(pts_cam, self.K)
        mask = clip_to_frustum(pts_cam, self.K, self.width, self.height, self.min_depth, self.max_depth)
        return uv, depth, mask

    def project_corners(self, corners_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project an ``(8, 3)`` corner set; returns ``(uv, depth)``."""
        pts_cam = transform_points(self.transform_ego_to_camera, corners_ego)
        return project_to_image(pts_cam, self.K)


def make_camera_projector(
    tree: TransformTree,
    camera: str,
    K: np.ndarray,
    image_size: tuple[int, int],
    timestamp: float | None = None,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
    ego_frame: str = "ego",
    camera_timestamp: float | None = None,
    global_frame: str = "global",
) -> CameraProjector:
    """Build a :class:`CameraProjector` for ``camera`` from the transform tree.

    Real cameras do not fire at the LiDAR timestamp.  With ``camera_timestamp``
    the ego-frame input (expressed at ``timestamp``) is carried through the global
    frame to the vehicle's pose at the moment the image was taken.
    """
    # lookup(src, dst) returns T with p_dst = T @ p_src, so ego -> camera is
    # lookup("ego", camera).
    T_ego_to_cam = tree.lookup(ego_frame, camera, timestamp)
    if camera_timestamp is not None and timestamp is not None and camera_timestamp != timestamp:
        T_ego_to_cam = (
            T_ego_to_cam
            @ tree.lookup(global_frame, ego_frame, camera_timestamp)
            @ tree.lookup(ego_frame, global_frame, timestamp)
        )
    return CameraProjector(
        name=camera,
        K=np.asarray(K, dtype=np.float64),
        width=int(image_size[0]),
        height=int(image_size[1]),
        transform_ego_to_camera=T_ego_to_cam,
        min_depth=min_depth,
        max_depth=max_depth,
    )


def project_lidar_to_camera(
    pts_lidar: np.ndarray,
    tree: TransformTree,
    lidar_frame: str,
    camera_frame: str,
    K: np.ndarray,
    image_size: tuple[int, int],
    timestamp: float | None = None,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> dict[str, Any]:
    """Project a LiDAR sweep into one camera and report what survived.

    The full ``lidar -> ego -> camera`` chain is resolved by the transform tree,
    so a single mis-signed calibration angle shows up immediately as the whole
    cloud collapsing into a corner of the image.

    Returns
    -------
    dict
        ``uv`` ``(N, 2)`` pixel coordinates, ``depth`` ``(N,)`` forward distance,
        ``pts_cam`` ``(N, 3)`` camera-frame points, ``keep_mask`` ``(N,)`` boolean
        frustum mask and ``transform`` the composed ``4x4`` used.
    """
    T = tree.lookup(lidar_frame, camera_frame, timestamp)
    pts_lidar = np.asarray(pts_lidar, dtype=np.float64)
    pts_cam = transform_points(T, pts_lidar[:, :3])
    uv, depth = project_to_image(pts_cam, K)
    width, height = int(image_size[0]), int(image_size[1])
    keep = clip_to_frustum(pts_cam, K, width, height, min_depth, max_depth)
    return {
        "uv": uv,
        "depth": depth,
        "pts_cam": pts_cam,
        "keep_mask": keep,
        "transform": T,
        "image_size": (width, height),
        "lidar_frame": lidar_frame,
        "camera_frame": camera_frame,
    }


# ---------------------------------------------------------------------------
# Point <-> box association
# ---------------------------------------------------------------------------
def associate_points_to_boxes(
    pts_ego: np.ndarray, boxes: Sequence[Any]
) -> tuple[list[np.ndarray], np.ndarray]:
    """Assign ego-frame points to oriented boxes.

    Every box is tested against every point with an exact oriented-box test
    (three axis comparisons after rotating into the box frame), which is fully
    vectorised.  Points claimed by more than one box are given to the box whose
    centre is nearest, which is the sensible tie-break when two annotations
    overlap.

    Parameters
    ----------
    pts_ego
        ``(N, >=3)`` points in the ego frame.
    boxes
        Sequence of :class:`BoxEgo` (or anything with ``center``/``size``/``yaw``)
        already expressed **in the ego frame**.

    Returns
    -------
    per_box_indices
        ``len(boxes)`` arrays of point indices.
    point_box_id
        ``(N,)`` int32 array of box indices, ``-1`` where no box contains the point.
    """
    pts = np.asarray(pts_ego, dtype=np.float64)
    n = pts.shape[0]
    point_box_id = np.full(n, -1, dtype=np.int32)
    per_box: list[np.ndarray] = []
    best_dist = np.full(n, np.inf, dtype=np.float64)

    for bi, box in enumerate(boxes):
        center, size, yaw = _as_box(box)
        mask = points_in_box(pts[:, :3], center, size, yaw)
        idx = np.flatnonzero(mask)
        per_box.append(idx)
        if idx.size == 0:
            continue
        d = np.linalg.norm(pts[idx, :3] - center, axis=1)
        better = d < best_dist[idx]
        if better.any():
            sel = idx[better]
            point_box_id[sel] = bi
            best_dist[sel] = d[better]
    return per_box, point_box_id


def project_box_corners(
    box: Any, projector: CameraProjector
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project the 8 corners of an ego-frame box; returns ``(corners, uv, depth)``."""
    center, size, yaw = _as_box(box)
    corners = box_to_corners(center, size, yaw)
    uv, depth = projector.project_corners(corners)
    return corners, uv, depth


def corners_to_bbox2d(
    uv: np.ndarray,
    depth: np.ndarray,
    image_size: tuple[int, int],
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> np.ndarray | None:
    """2D bounding box ``[x1, y1, x2, y2]`` of projected corners, clipped to the image.

    Returns ``None`` when no corner is in front of the camera inside the depth
    band, i.e. when the object cannot be in the image at all.
    """
    valid = np.isfinite(uv).all(axis=1) & (depth >= min_depth) & (depth <= max_depth)
    if not valid.any():
        return None
    pts = uv[valid]
    width, height = float(image_size[0]), float(image_size[1])
    x1 = float(np.clip(pts[:, 0].min(), 0.0, width - 1.0))
    y1 = float(np.clip(pts[:, 1].min(), 0.0, height - 1.0))
    x2 = float(np.clip(pts[:, 0].max(), 0.0, width - 1.0))
    y2 = float(np.clip(pts[:, 1].max(), 0.0, height - 1.0))
    if x2 < x1 or y2 < y1:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def bbox2d_from_points(uv: np.ndarray) -> np.ndarray | None:
    """Axis-aligned hull of a set of projected points, or ``None`` if empty."""
    uv = np.asarray(uv, dtype=np.float64)
    if uv.size == 0:
        return None
    finite = np.isfinite(uv).all(axis=1)
    if not finite.any():
        return None
    pts = uv[finite]
    return np.array(
        [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], dtype=np.float64
    )


def bbox_iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Intersection-over-union of two ``[x1, y1, x2, y2]`` boxes."""
    if a is None or b is None:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1) + 1.0)
    ih = max(0.0, min(ay2, by2) - max(ay1, by1) + 1.0)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1 + 1.0) * max(0.0, ay2 - ay1 + 1.0)
    area_b = max(0.0, bx2 - bx1 + 1.0) * max(0.0, by2 - by1 + 1.0)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


# ---------------------------------------------------------------------------
# Per-object features
# ---------------------------------------------------------------------------
def per_object_features(
    boxes: Sequence[Any],
    assoc: tuple[list[np.ndarray], np.ndarray],
    projector: CameraProjector | None = None,
    points_ego: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Assemble the per-object LiDAR/camera feature vector for one frame.

    Parameters
    ----------
    boxes
        Ego-frame boxes, in the same order used to build ``assoc``.
    assoc
        The ``(per_box_indices, point_box_id)`` pair returned by
        :func:`associate_points_to_boxes`.
    projector
        Optional camera; when supplied, the object's visibility and 2D box are
        computed.  Without it ``visible`` is ``False`` and ``bbox2d`` is ``None``.
    points_ego
        The ego-frame points the association was computed from.  Required to
        compute the points-derived 2D hull.

    Returns
    -------
    list of dict
        One entry per box with ``num_lidar_points``, ``mean_depth``,
        ``nearest_range_m``, ``visible``, ``bbox2d``, ``bbox2d_points`` and
        ``occlusion_ratio`` (observed points / expected points at that range).
    """
    per_box, _ = assoc
    pts_all = None if points_ego is None else np.asarray(points_ego, dtype=np.float64)
    out: list[dict[str, Any]] = []

    for bi, box in enumerate(boxes):
        center, size, yaw = _as_box(box)
        idx = per_box[bi]
        n_points = int(idx.size)
        rng_m = float(np.linalg.norm(center))
        if n_points:
            ranges = (
                np.linalg.norm(pts_all[idx, :3], axis=1)
                if pts_all is not None
                else np.array([rng_m], dtype=np.float64)
            )
            nearest = float(ranges.min())
            mean_cam_range = float(ranges.mean())
        else:
            nearest = rng_m
            mean_cam_range = rng_m

        visible = False
        bbox2d = None
        bbox2d_points = None
        n_in_frustum = 0
        if projector is not None:
            _, uv, depth = project_box_corners(box, projector)
            bbox2d = corners_to_bbox2d(uv, depth, (projector.width, projector.height))
            if pts_all is not None and n_points:
                puv, _pdepth, pmask = projector.project(pts_all[idx, :3])
                n_in_frustum = int(pmask.sum())
                if n_in_frustum:
                    bbox2d_points = bbox2d_from_points(puv[pmask])
            # "Visible" means the object's projected geometry actually lands on
            # the image with a non-degenerate footprint.
            if bbox2d is not None:
                visible = (bbox2d[2] - bbox2d[0]) >= 2.0 and (bbox2d[3] - bbox2d[1]) >= 2.0

        expected = float(expected_points_at_range(mean_cam_range))
        occlusion_ratio = float(n_points / expected) if expected > 0 else 0.0

        out.append(
            {
                "index": bi,
                "track_id": getattr(box, "track_id", ""),
                "category": getattr(box, "category", ""),
                "num_lidar_points": n_points,
                "mean_depth": float(mean_cam_range),
                "nearest_point_range_m": float(nearest),
                "visible": bool(visible),
                "bbox2d": None if bbox2d is None else [float(v) for v in bbox2d],
                "bbox2d_points": None if bbox2d_points is None else [float(v) for v in bbox2d_points],
                "num_points_in_frustum": n_in_frustum,
                "expected_points": expected,
                "occlusion_ratio": occlusion_ratio,
                "center_ego": [float(v) for v in center],
                "size": [float(v) for v in size],
                "yaw": float(yaw),
                "range_m": rng_m,
            }
        )
    return out
