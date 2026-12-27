"""Map-layer join, lane association and map-versus-sensor discrepancy detection.

The map layer (lane centrelines, crosswalk rectangles, intersection polygons) is
stored in the global frame, so every frame has to be joined against it through
the ``global -> ego`` transform before anything can be compared with the sensor
data.  :func:`frame_map_context` produces the low-dimensional description of
"where is the ego in the map", and :func:`detect_map_discrepancies` produces
scored records for the three failure modes the project cares about:

``construction_obstacle``
    Drivable-surface occupancy: LiDAR returns well above the ground *inside a
    mapped lane* that do not belong to any annotated (dynamic) object.  That is
    what an unrecorded road-works barrier or a stopped obstacle looks like.

``missing_lane``
    Structure appearing in the near-road corridor where the map shows no lane —
    e.g. a barrier erected along a lane that the map still believes is clear.

``geometry_mismatch``
    The ego's lateral offset from the nearest mapped lane centreline exceeds a
    threshold for K consecutive frames, i.e. the recorded lane geometry cannot be
    reconciled with where the vehicle actually drove.

Every rule returns a numeric score in ``[0, 1]``; a frame is flagged when the
best score exceeds ``cfg.discrepancy_threshold``.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from .config import FusionConfig
from .geometry import TransformTree, transform_points

__all__ = [
    "MapArrays",
    "LaneMatch",
    "load_map",
    "transform_map_to_ego",
    "crop_map_to_radius",
    "point_to_polyline",
    "nearest_lane",
    "lane_polygons",
    "points_in_polygon",
    "polygon_distance",
    "min_distance_to_lanes",
    "height_above_road",
    "in_drivable_area",
    "exclude_annotated_mask",
    "moving_object_boxes",
    "frame_map_context",
    "detect_map_discrepancies",
    "summarize_discrepancies",
    "cluster_mask",
]


# ---------------------------------------------------------------------------
# Map container
# ---------------------------------------------------------------------------
@dataclass
class MapArrays:
    """Map geometry as plain ``(N, 3)`` arrays in a single, named frame."""

    segment_id: str
    lane_ids: list[str] = field(default_factory=list)
    lanes: list[np.ndarray] = field(default_factory=list)
    lane_offsets: list[float] = field(default_factory=list)
    lane_width: float = 3.5
    crosswalk_ids: list[str] = field(default_factory=list)
    crosswalks: list[np.ndarray] = field(default_factory=list)
    intersection_ids: list[str] = field(default_factory=list)
    intersections: list[np.ndarray] = field(default_factory=list)
    #: Surveyed outline per lane, or ``None`` where only the centreline is known.
    lane_outlines: list[np.ndarray | None] = field(default_factory=list)
    #: Outer ring and hole rings per drivable area; empty when the map has none.
    drivable_areas: list[list[np.ndarray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.lane_outlines:
            self.lane_outlines = [None] * len(self.lanes)

    def __len__(self) -> int:
        return len(self.lanes)

    @property
    def n_lanes(self) -> int:
        return len(self.lanes)

    def copy_with(self, **kwargs) -> MapArrays:
        data = {
            "segment_id": self.segment_id,
            "lane_ids": list(self.lane_ids),
            "lanes": [a.copy() for a in self.lanes],
            "lane_offsets": list(self.lane_offsets),
            "lane_width": self.lane_width,
            "crosswalk_ids": list(self.crosswalk_ids),
            "crosswalks": [a.copy() for a in self.crosswalks],
            "intersection_ids": list(self.intersection_ids),
            "intersections": [a.copy() for a in self.intersections],
            "drivable_areas": [[r.copy() for r in rings] for rings in self.drivable_areas],
        }
        if "lanes" not in kwargs:
            data["lane_outlines"] = [None if a is None else a.copy() for a in self.lane_outlines]
        data.update(kwargs)
        return MapArrays(**data)


# ---------------------------------------------------------------------------
# Loading / transforming
# ---------------------------------------------------------------------------
def load_map(segment: Any) -> MapArrays:
    """Load a segment's map layer as arrays in the global frame.

    ``segment`` may be a path to a generated segment directory, a
    :class:`~lcmf.readers.base.LogMap`, or a
    :class:`~lcmf.readers.base.SegmentData`.
    """
    from .readers.base import LogMap, SegmentData  # local import avoids a cycle

    if isinstance(segment, MapArrays):
        return segment
    if isinstance(segment, SegmentData):
        log_map = segment.map
    elif isinstance(segment, LogMap):
        log_map = segment
    elif isinstance(segment, (str, os.PathLike)):
        from .readers.synth_reader import SynthLogReader

        path = os.path.abspath(os.fspath(segment))
        reader = SynthLogReader(os.path.dirname(path))
        log_map = reader.read_map(os.path.basename(path))
    else:
        raise TypeError(f"cannot load a map from {type(segment)!r}")

    return MapArrays(
        segment_id=log_map.segment_id,
        lane_ids=[lane.lane_id for lane in log_map.lanes],
        lanes=[np.asarray(lane.centerline, dtype=np.float64) for lane in log_map.lanes],
        lane_offsets=[float(getattr(lane, "lane_offset", 0.0)) for lane in log_map.lanes],
        lane_width=float(log_map.lane_width),
        crosswalk_ids=[p.polygon_id for p in log_map.crosswalks],
        crosswalks=[np.asarray(p.polygon, dtype=np.float64) for p in log_map.crosswalks],
        intersection_ids=[p.polygon_id for p in log_map.intersections],
        intersections=[np.asarray(p.polygon, dtype=np.float64) for p in log_map.intersections],
        lane_outlines=[
            None if lane.polygon is None else np.asarray(lane.polygon, dtype=np.float64)
            for lane in log_map.lanes
        ],
        drivable_areas=[
            [np.asarray(r, dtype=np.float64) for r in rings] for rings in log_map.drivable_areas
        ],
    )


def transform_map_to_ego(
    map_data: Any,
    tree: TransformTree,
    timestamp: float,
    frame_index: int | None = None,
    ego_frame: str = "ego",
    global_frame: str = "global",
) -> MapArrays:
    """Rigidly move every map element from the global frame into the ego frame.

    ``frame_index`` is accepted (and ignored) so callers can pass a frame
    identifier for logging without special-casing.
    """
    m = load_map(map_data)
    T_ego_from_global = tree.lookup(global_frame, ego_frame, timestamp)

    def move(arrs: list[np.ndarray]) -> list[np.ndarray]:
        return [transform_points(T_ego_from_global, a) for a in arrs]

    return MapArrays(
        segment_id=m.segment_id,
        lane_ids=list(m.lane_ids),
        lanes=move(m.lanes),
        lane_offsets=list(m.lane_offsets),
        lane_width=m.lane_width,
        crosswalk_ids=list(m.crosswalk_ids),
        crosswalks=move(m.crosswalks),
        intersection_ids=list(m.intersection_ids),
        intersections=move(m.intersections),
        lane_outlines=[
            None if a is None else transform_points(T_ego_from_global, a) for a in m.lane_outlines
        ],
        drivable_areas=[move(rings) for rings in m.drivable_areas],
    )


def crop_map_to_radius(map_data: MapArrays, radius: float) -> MapArrays:
    """Keep only map elements whose geometry comes within ``radius`` of the ego.

    The ego frame has its origin at the vehicle, so this is a plain
    distance-to-origin test.  Whole polylines are kept (not clipped) so that
    lane association still sees the correct tangent at the crop boundary.
    """
    origin = np.zeros(2)

    def keep_ids(ids: list[str], arrs: list[np.ndarray], extra: list[float] | None = None):
        selected = [
            (i, a, (extra[k] if extra is not None else 0.0))
            for k, (i, a) in enumerate(zip(ids, arrs, strict=True))
            if _min_distance(origin, a) <= radius
        ]
        return [s[0] for s in selected], [s[1] for s in selected], [s[2] for s in selected]

    lane_ids, lanes, offsets = keep_ids(map_data.lane_ids, map_data.lanes, map_data.lane_offsets)
    outlines = [
        outline
        for lane, outline in zip(map_data.lanes, map_data.lane_outlines, strict=True)
        if _min_distance(origin, lane) <= radius
    ]
    cw_ids, cws, _ = keep_ids(map_data.crosswalk_ids, map_data.crosswalks)
    it_ids, its, _ = keep_ids(map_data.intersection_ids, map_data.intersections)
    return MapArrays(
        segment_id=map_data.segment_id,
        lane_ids=lane_ids,
        lanes=lanes,
        lane_offsets=offsets,
        lane_width=map_data.lane_width,
        crosswalk_ids=cw_ids,
        crosswalks=cws,
        intersection_ids=it_ids,
        intersections=its,
        lane_outlines=outlines,
        drivable_areas=map_data.drivable_areas,
    )


def _min_distance(point_xy: np.ndarray, polyline: np.ndarray) -> float:
    if polyline.shape[0] == 0:
        return float("inf")
    if polyline.shape[0] == 1:
        return float(np.linalg.norm(polyline[0, :2] - point_xy))
    seg = polyline[:, :2]
    ab = seg[1:] - seg[:-1]
    ap = point_xy[None, :] - seg[:-1]
    l2 = np.einsum("ij,ij->i", ab, ab)
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / np.maximum(l2, 1e-12), 0.0, 1.0)
    closest = seg[:-1] + t[:, None] * ab
    return float(np.linalg.norm(closest - point_xy[None, :], axis=1).min())


# ---------------------------------------------------------------------------
# Polyline geometry
# ---------------------------------------------------------------------------
class LaneMatch(NamedTuple):
    """Result of :func:`nearest_lane`."""

    lane_id: str
    lateral_offset: float
    heading_error: float


def point_to_polyline(point: np.ndarray, polyline: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Project a point onto a polyline, segment by segment (vectorised).

    Returns ``(distance, closest_point, unit_tangent, segment_index)`` for the
    closest point on the polyline.
    """
    polyline = np.asarray(polyline, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64).reshape(-1)[:3]
    if polyline.shape[0] == 0:
        raise ValueError("cannot project onto an empty polyline")
    if polyline.shape[0] == 1:
        d = float(np.linalg.norm(point - polyline[0]))
        return d, polyline[0].copy(), np.array([1.0, 0.0, 0.0]), 0

    a = polyline[:-1, :3]
    b = polyline[1:, :3]
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    ap = point[None, :] - a
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / np.maximum(l2, 1e-12), 0.0, 1.0)
    closest = a + t[:, None] * ab
    dist = np.linalg.norm(closest - point[None, :], axis=1)
    idx = int(np.argmin(dist))
    length = float(np.sqrt(l2[idx])) or 1.0
    tangent = ab[idx] / length
    return float(dist[idx]), closest[idx], tangent, idx


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def nearest_lane(
    point_ego: np.ndarray,
    lanes: Any,
    lane_ids: Sequence[str] | None = None,
) -> LaneMatch:
    """Find the closest lane centreline to a point and describe the offset.

    Parameters
    ----------
    point_ego
        ``(3,)`` point in the ego frame (the ego origin is ``[0, 0, 0]``).
    lanes
        Either a :class:`MapArrays` or a sequence of ``(N, 3)`` polylines.

    Returns
    -------
    LaneMatch
        ``lane_id``, the *signed* ``lateral_offset`` (positive to the left of the
        lane's direction of travel) and the ``heading_error`` between the lane
        tangent and the ego's own heading (``+x`` of the ego frame), wrapped to
        ``[-pi, pi]``.
    """
    if isinstance(lanes, MapArrays):
        lane_ids = lanes.lane_ids
        lane_list = lanes.lanes
    else:
        lane_list = list(lanes)
        lane_ids = list(lane_ids) if lane_ids is not None else [str(i) for i in range(len(lane_list))]
    if not lane_list:
        raise ValueError("no lanes to match against")

    point = np.asarray(point_ego, dtype=np.float64).reshape(-1)[:3]
    best: tuple[float, str, float, float] | None = None
    for lid, poly in zip(lane_ids, lane_list, strict=True):
        dist, closest, tangent, _ = point_to_polyline(point, poly)
        delta = point[:2] - closest[:2]
        left_normal = np.array([-tangent[1], tangent[0]])
        lateral = float(delta @ left_normal)
        heading_error = _wrap_angle(float(np.arctan2(tangent[1], tangent[0])))
        if best is None or dist < best[0]:
            best = (dist, lid, lateral, heading_error)
    assert best is not None
    return LaneMatch(lane_id=best[1], lateral_offset=best[2], heading_error=best[3])


def lane_polygons(map_data: MapArrays) -> list[tuple[str, np.ndarray]]:
    """Build ``(lane_id, polygon (M, 2))`` road-surface polygons from centrelines.

    A surveyed lane outline is used when the map has one; otherwise the
    centreline is buffered by half the lane width.
    """
    out: list[tuple[str, np.ndarray]] = []
    half = map_data.lane_width / 2.0
    for lid, poly, outline in zip(
        map_data.lane_ids, map_data.lanes, map_data.lane_outlines, strict=True
    ):
        if outline is not None:
            out.append((lid, outline[:, :2]))
            continue
        if poly.shape[0] < 2:
            continue
        xy = poly[:, :2]
        d = np.gradient(xy, axis=0)
        norm = np.linalg.norm(d, axis=1, keepdims=True)
        norm[norm < 1e-9] = 1.0
        tangent = d / norm
        left = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        poly_xy = np.concatenate([xy + half * left, (xy - half * left)[::-1]], axis=0)
        out.append((lid, poly_xy))
    return out


def points_in_polygon(pts_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    """Even-odd (ray-casting) point-in-polygon test, vectorised over points."""
    pts = np.asarray(pts_xy, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0,), dtype=bool)
    pts = pts.reshape(-1, 2)
    poly = np.asarray(polygon_xy, dtype=np.float64).reshape(-1, 2)
    inside = np.zeros(pts.shape[0], dtype=bool)
    if poly.shape[0] < 3:
        return inside
    # Only points in the bounding box can be inside; a surveyed map has hundreds of lanes.
    near = np.flatnonzero(
        ((pts >= poly.min(axis=0)) & (pts <= poly.max(axis=0))).all(axis=1)
    )
    if near.size == 0:
        return inside
    pts, hit = pts[near], np.zeros(near.size, dtype=bool)
    j = poly.shape[0] - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(poly.shape[0]):
            xi, yi = poly[i]
            xj, yj = poly[j]
            crossing = ((yi > pts[:, 1]) != (yj > pts[:, 1])) & (
                pts[:, 0] < (xj - xi) * (pts[:, 1] - yi) / (yj - yi) + xi
            )
            hit ^= crossing
            j = i
    inside[near] = hit
    return inside


def polygon_distance(point_xy: np.ndarray, polygon_xy: np.ndarray) -> float:
    """Distance from a point to a polygon (0 when the point is inside)."""
    poly = np.asarray(polygon_xy, dtype=np.float64)
    if poly.shape[0] == 0:
        return float("inf")
    poly = poly[:, :2]  # map polygons carry a z column
    if points_in_polygon(np.asarray(point_xy, dtype=np.float64).reshape(1, 2), poly)[0]:
        return 0.0
    closed = np.concatenate([poly, poly[:1]], axis=0)
    return _min_distance(np.asarray(point_xy, dtype=np.float64).reshape(2), closed)


# ---------------------------------------------------------------------------
# Frame-level map context
# ---------------------------------------------------------------------------
def frame_map_context(
    frame: Any,
    tree: TransformTree,
    map_data: Any,
    points_ego: np.ndarray | None = None,
    cfg: FusionConfig | None = None,
) -> dict[str, Any]:
    """Describe where the ego sits relative to the map for one frame.

    Returns the ego lane id, signed lateral offset and heading error to the
    nearest lane centreline, the distance to the next intersection, whether the
    ego is inside a crosswalk zone, and how many lanes lie within the map radius.
    ``points_ego`` is accepted for API symmetry (some callers have it to hand) but
    the context itself is purely geometric.
    """
    cfg = cfg or FusionConfig()
    timestamp = float(getattr(frame, "timestamp", frame))
    map_ego = transform_map_to_ego(map_data, tree, timestamp)
    cropped = crop_map_to_radius(map_ego, cfg.map_radius_m)
    origin = np.zeros(3)

    context: dict[str, Any] = {
        "ego_lane_id": "",
        "lateral_offset_m": 0.0,
        "heading_error_rad": 0.0,
        "distance_to_intersection_m": float("inf"),
        "in_crosswalk_zone": False,
        "num_lanes_in_radius": int(len(cropped.lanes)),
    }

    if cropped.lanes:
        match = nearest_lane(origin, cropped.lanes, cropped.lane_ids)
        context["ego_lane_id"] = match.lane_id
        context["lateral_offset_m"] = float(match.lateral_offset)
        context["heading_error_rad"] = float(match.heading_error)

    if cropped.intersections:
        context["distance_to_intersection_m"] = float(
            min(polygon_distance(origin[:2], p) for p in cropped.intersections)
        )
    if cropped.crosswalks:
        context["in_crosswalk_zone"] = bool(
            min(polygon_distance(origin[:2], p) for p in cropped.crosswalks) <= 2.0
        )
    _ = points_ego
    return context


# ---------------------------------------------------------------------------
# Discrepancy detection
# ---------------------------------------------------------------------------
def cluster_mask(pts_xy: np.ndarray, cell: float) -> list[np.ndarray]:
    """Group points into connected grid cells (8-connectivity).

    A cheap spatial clustering that is good enough to tell a wide barrier apart
    from a thin pole: returns one index array per connected cluster.
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] == 0:
        return []
    keys = np.floor(pts / cell).astype(np.int64)
    unique_cells, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    cell_index = {tuple(c): i for i, c in enumerate(unique_cells)}

    neighbours = [
        (dx, dy)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        if not (dx == 0 and dy == 0)
    ]
    visited = np.zeros(unique_cells.shape[0], dtype=bool)
    clusters: list[np.ndarray] = []
    members_of_cell: list[np.ndarray] = [
        np.flatnonzero(inverse == i) for i in range(unique_cells.shape[0])
    ]

    for start in range(unique_cells.shape[0]):
        if visited[start]:
            continue
        queue: deque[int] = deque([start])
        visited[start] = True
        member_cells: list[int] = []
        while queue:
            c = queue.popleft()
            member_cells.append(c)
            cell = unique_cells[c]
            for dx, dy in neighbours:
                nb = cell_index.get((int(cell[0]) + dx, int(cell[1]) + dy))
                if nb is not None and not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        idx = np.concatenate([members_of_cell[c] for c in member_cells])
        clusters.append(np.sort(idx))
    return clusters


def min_distance_to_lanes(
    pts_xy: np.ndarray, lanes: Sequence[np.ndarray], gate: float = float("inf")
) -> np.ndarray:
    """Per-point distance to the nearest lane centreline (exact for near points).

    Each lane is only measured against the points within ``gate`` of its bounding
    box, which removes the building facades 10-20 m away.  Every distance up to
    ``gate`` is exact; a point farther than ``gate`` from all lanes may come back
    larger than its true distance (or infinite), so compare against ``<= gate``.
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    nearest = np.full(pts.shape[0], np.inf)
    for lane in lanes:
        v = np.asarray(lane, dtype=np.float64)[:, :2]
        if v.shape[0] < 2:
            continue
        idx = np.flatnonzero(
            ((pts >= v.min(axis=0) - gate) & (pts <= v.max(axis=0) + gate)).all(axis=1)
        )
        if idx.size == 0:
            continue
        a, ab = v[:-1], np.diff(v, axis=0)
        l2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
        for start in range(0, idx.size, 4096):
            part = idx[start : start + 4096]
            ap = pts[part, None, :] - a[None]
            t = np.clip(np.einsum("nij,ij->ni", ap, ab) / l2, 0.0, 1.0)
            d = np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)
            nearest[part] = np.minimum(nearest[part], d)
    return nearest


def moving_object_boxes(boxes: Sequence[Any] | None, cfg: FusionConfig) -> list[Any]:
    """Annotated boxes that may explain a return without the map being wrong.

    Barriers, cones and debris are annotated too, and they are exactly what the
    occupancy rule is meant to report, so they stay in the evidence.
    """
    return [
        b for b in boxes or [] if not getattr(b, "category", "").startswith(cfg.static_categories)
    ]


def exclude_annotated_mask(
    pts_ego: np.ndarray, boxes: Sequence[Any] | None, margin: float = 1.2
) -> np.ndarray:
    """Mask of points claimed by annotated (dynamic) objects.

    The boxes are dilated by ``margin`` metres first.  Ego-motion compensation
    moves a *moving* object's returns by up to ``v * sweep_period`` (1.3 m for a
    13 m/s car) relative to its annotation, which is given at the reference
    timestamp; without the margin those sheared points would be mistaken for
    unrecorded static obstacles sitting in the lane.
    """
    if not boxes:
        return np.zeros(pts_ego.shape[0], dtype=bool)
    from .fusion import BoxEgo, associate_points_to_boxes

    dilated = [
        BoxEgo(
            center=np.asarray(b.center, dtype=np.float64),
            size=np.asarray(b.size, dtype=np.float64) + 2.0 * margin,
            yaw=float(b.yaw),
            track_id=getattr(b, "track_id", ""),
            category=getattr(b, "category", ""),
        )
        for b in boxes
    ]
    _per_box, point_box = associate_points_to_boxes(pts_ego, dilated)
    return point_box >= 0


def _best_cluster_score(
    pts_ego: np.ndarray,
    candidate: np.ndarray,
    cfg: FusionConfig,
    min_extent: float,
) -> tuple[float, int, float, int, list[float]]:
    """Score the strongest cluster of ``candidate`` points by point count.

    Returns ``(score, best_count, best_range, num_qualifying_clusters, best_centre_xy)``.  A
    cluster only counts when it is at least ``min_extent`` metres across and has
    at least ``drivable_min_points`` points, which is what separates a barrier or
    a parked vehicle from a thin pole or a handful of stray returns.
    """
    n_cand = int(candidate.sum())
    if n_cand == 0:
        return 0.0, 0, 0.0, 0, []
    idx_all = np.flatnonzero(candidate)
    best_score = 0.0
    best_count = 0
    best_range = 0.0
    best_centre: list[float] = []
    kept = 0
    for cluster in cluster_mask(pts_ego[idx_all][:, :2], cfg.drivable_cluster_cell_m):
        idx = idx_all[cluster]
        n = int(idx.size)
        if n < cfg.drivable_min_points:
            continue
        xy = pts_ego[idx][:, :2]
        extent = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
        if extent < min_extent:
            continue
        kept += 1
        r = float(np.linalg.norm(xy, axis=1).mean())
        score = min(cfg.drivable_score_cap, n / max(1.0, cfg.drivable_points_ref))
        if score > best_score:
            best_score, best_count, best_range = score, n, r
            best_centre = [round(float(v), 2) for v in xy.mean(axis=0)]
    return best_score, best_count, best_range, kept, best_centre


def height_above_road(pts_ego: np.ndarray, cfg: FusionConfig | None = None) -> np.ndarray:
    """Height of every point above the local road surface.

    Each ``ground_cell_m`` cell with at least three returns has a low point (its 5th
    percentile height).  The road under a point is the lowest of its own cell's low
    point and those of the cells within ``ground_reach_m``, each raised by
    ``ground_max_slope`` times the distance.  A road that climbs away from the car
    therefore stays at height zero, while an obstacle that hides the road below it
    is still measured from the road next to it.  Cells with returns from below the
    road (reflections) are left out, see ``ground_ghost_m``.
    """
    cfg = cfg or FusionConfig()
    pts = np.asarray(pts_ego, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros(0)
    cell = cfg.ground_cell_m
    keys = np.floor(pts[:, :2] / cell).astype(np.int64)
    keys -= keys.min(axis=0)
    shape = keys.max(axis=0) + 1
    flat = keys[:, 0] * shape[1] + keys[:, 1]
    order = np.lexsort((pts[:, 2], flat))
    used, start, count = np.unique(flat[order], return_index=True, return_counts=True)
    low = pts[order[start + (0.05 * (count - 1)).astype(np.int64)], 2]
    enough = count >= 3

    reach = int(np.ceil(cfg.ground_reach_m / cell))
    padded = np.full(tuple(shape + 2 * reach), np.inf)
    rows, cols = np.divmod(used, shape[1])
    rows, cols, low = rows[enough] + reach, cols[enough] + reach, low[enough]
    padded[rows, cols] = low
    around = np.stack(
        [
            padded[rows + dx, cols + dy]
            for dx in range(-2, 3)
            for dy in range(-2, 3)
            if (dx or dy) and max(abs(dx), abs(dy)) <= reach
        ],
        axis=1,
    )
    around[~np.isfinite(around)] = np.nan
    known = np.isfinite(around).sum(axis=1) >= 3
    ghost = np.zeros(low.shape[0], dtype=bool)
    ghost[known] = low[known] < np.nanmedian(around[known], axis=1) - cfg.ground_ghost_m
    padded[rows[ghost], cols[ghost]] = np.inf
    road = np.full(tuple(shape), np.inf)
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            distance = cell * float(np.hypot(dx, dy))
            if distance > cfg.ground_reach_m:
                continue
            shifted = padded[
                reach + dx : reach + dx + shape[0], reach + dy : reach + dy + shape[1]
            ]
            np.minimum(road, shifted + cfg.ground_max_slope * distance, out=road)
    under = road[keys[:, 0], keys[:, 1]]
    # Nothing to compare with nearby: fall back to the ego frame, whose origin is on the road.
    return pts[:, 2] - np.where(np.isfinite(under), under, 0.0)


def in_drivable_area(
    pts_xy: np.ndarray, areas: Sequence[Sequence[np.ndarray]], edge: float = 0.0
) -> np.ndarray:
    """Points inside a drivable area, outside its holes and ``edge`` metres from its border.

    Areas may touch each other, so a point only has to clear the border of one of them.
    """
    pts = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
    inside = np.zeros(pts.shape[0], dtype=bool)
    for rings in areas:
        crossings = np.zeros(pts.shape[0], dtype=np.int64)
        for ring in rings:
            crossings += points_in_polygon(pts, ring[:, :2])
        hit = np.flatnonzero(crossings % 2 == 1)
        if edge > 0.0 and hit.size:
            closed = [np.vstack([ring, ring[:1]]) for ring in rings]
            hit = hit[min_distance_to_lanes(pts[hit], closed, gate=edge) > edge]
        inside[hit] = True
    return inside


def _occupancy_score(
    pts_ego: np.ndarray, lane_polys: list[tuple[str, np.ndarray]], cfg: FusionConfig,
    exclude: np.ndarray, height: np.ndarray, areas: Sequence[Sequence[np.ndarray]],
) -> tuple[float, dict[str, Any]]:
    """Rule (a): returns standing on a mapped lane that are not annotated.

    Lanes through a junction have a guessed width, so when the map has a drivable
    area the returns must stand on that too.
    """
    candidate = (height > cfg.drivable_height_m) & (height <= cfg.obstacle_top_m) & ~exclude
    if areas:
        idx = np.flatnonzero(candidate)
        candidate[idx] = in_drivable_area(pts_ego[idx, :2], areas)
    if not candidate.any():
        return 0.0, {"num_points": 0, "lanes": [], "cluster_points": 0, "range_m": 0.0}

    in_lane = np.zeros(pts_ego.shape[0], dtype=bool)
    hit_lanes: dict[str, int] = {}
    for lid, poly in lane_polys:
        m = points_in_polygon(pts_ego[:, :2], poly)
        in_lane |= m
        n = int((m & candidate).sum())
        if n:
            hit_lanes[lid] = n

    candidate &= in_lane
    score, n_best, r_best, n_clusters, centre = _best_cluster_score(
        pts_ego, candidate, cfg, min_extent=cfg.drivable_min_extent_m
    )
    return score, {
        "num_points": int(candidate.sum()),
        "cluster_points": n_best,
        "range_m": round(r_best, 2),
        "center_xy": centre,
        "clusters": n_clusters,
        "lanes": hit_lanes,
    }


def _structure_score(
    pts_ego: np.ndarray, map_ego: MapArrays, cfg: FusionConfig, exclude: np.ndarray,
    height: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Rule (b): structured returns in the near-road corridor but outside every lane.

    When the map has a drivable area, only structure inside it counts: beside the
    road, trees, fences and buildings are expected.
    """
    z0, z1 = cfg.structure_height_band
    band = (height >= z0) & (height <= z1) & ~exclude
    if not band.any():
        return 0.0, {"num_points": 0, "clusters": 0, "cluster_points": 0, "range_m": 0.0}

    in_lane = np.zeros(pts_ego.shape[0], dtype=bool)
    for _lid, poly in lane_polygons(map_ego):
        in_lane |= points_in_polygon(pts_ego[:, :2], poly)

    corridor_r = cfg.structure_corridor_m
    in_corridor = min_distance_to_lanes(
        pts_ego[:, :2], map_ego.lanes, gate=corridor_r + 1.5
    ) <= corridor_r

    candidate = band & ~in_lane & in_corridor
    if map_ego.drivable_areas:
        idx = np.flatnonzero(candidate)
        candidate[idx] = in_drivable_area(
            pts_ego[idx, :2], map_ego.drivable_areas, cfg.drivable_edge_m
        )
    if not candidate.any():
        return 0.0, {"num_points": 0, "clusters": 0, "cluster_points": 0, "range_m": 0.0}

    score, n_best, r_best, n_clusters, centre = _best_cluster_score(
        pts_ego, candidate, cfg, min_extent=cfg.structure_min_extent_m
    )
    if n_best < cfg.structure_min_points:
        score = 0.0
    return score, {
        "num_points": int(candidate.sum()),
        "clusters": n_clusters,
        "cluster_points": n_best,
        "range_m": round(r_best, 2),
        "center_xy": centre,
    }


def _geometry_mismatch_score(
    history: Sequence[float], current: float | None, cfg: FusionConfig
) -> tuple[float, dict[str, Any]]:
    """Rule (c): |lateral offset| over threshold for K consecutive frames."""
    seq = [float(v) for v in history]
    if current is not None:
        seq.append(float(current))
    if not seq:
        return 0.0, {"run_length": 0, "lateral_offset_m": 0.0}

    run = 0
    for v in reversed(seq):
        if abs(v) > cfg.geometry_offset_threshold_m:
            run += 1
        else:
            break
    enough = run >= cfg.geometry_consecutive_frames
    score = min(1.0, abs(seq[-1]) / (2.0 * cfg.geometry_offset_threshold_m)) if enough else 0.0
    return score, {"run_length": run, "lateral_offset_m": float(seq[-1])}


def detect_map_discrepancies(
    points_ego: np.ndarray,
    map_ego: MapArrays,
    cfg: FusionConfig | None = None,
) -> list[dict[str, Any]]:
    """Score the three map-versus-sensor inconsistency rules for one frame.

    ``points_ego`` must be the motion-compensated sweep in the **ego frame** and
    ``map_ego`` the map already transformed into that same frame (see
    :func:`transform_map_to_ego`).

    Context that cannot be derived from a single frame is read from
    ``cfg.extra``:

    ``cfg.extra["exclude_boxes"]``
        Ego-frame boxes of annotated dynamic objects.  Points inside them are not
        evidence of a *static* map inconsistency, so they are ignored by rules
        (a) and (b).
    ``cfg.extra["lateral_offset"]`` / ``cfg.extra["history"]``
        The current frame's lane lateral offset and the offsets of the previous
        frames, which rule (c) needs to count consecutive violations.

    Returns a list of score records, one per triggered rule (possibly empty).
    """
    cfg = cfg or FusionConfig()
    pts = np.asarray(points_ego, dtype=np.float64)
    if pts.shape[0] == 0:  # pragma: no cover - degenerate empty frame
        return []

    exclude = exclude_annotated_mask(pts, cfg.extra.get("exclude_boxes"), cfg.exclude_margin_m)
    height = height_above_road(pts, cfg)
    records: list[dict[str, Any]] = []

    lane_polys = lane_polygons(map_ego)
    score_a, detail_a = _occupancy_score(
        pts, lane_polys, cfg, exclude, height, map_ego.drivable_areas
    )
    if score_a > 0.0:
        records.append({"type": "construction_obstacle", "score": score_a, "details": detail_a})

    score_b, detail_b = _structure_score(pts, map_ego, cfg, exclude, height)
    if score_b > 0.0:
        records.append({"type": "missing_lane", "score": score_b, "details": detail_b})

    score_c, detail_c = _geometry_mismatch_score(
        cfg.extra.get("history", []), cfg.extra.get("lateral_offset"), cfg
    )
    if score_c > 0.0:
        records.append({"type": "geometry_mismatch", "score": score_c, "details": detail_c})

    return records


def summarize_discrepancies(
    records: Sequence[dict[str, Any]], cfg: FusionConfig | None = None
) -> tuple[bool, float, str]:
    """Collapse per-rule records into ``(flagged, score, type)``.

    The frame takes the type of its highest-scoring rule and is flagged when that
    score exceeds ``cfg.discrepancy_threshold``.
    """
    cfg = cfg or FusionConfig()
    if not records:
        return False, 0.0, "none"
    best = max(records, key=lambda r: float(r["score"]))
    score = float(best["score"])
    return bool(score > cfg.discrepancy_threshold), score, str(best["type"])
