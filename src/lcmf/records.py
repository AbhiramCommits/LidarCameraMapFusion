"""Versioned, validated record schema for one ``(frame, camera)`` pair.

One row of the output dataset describes everything the pipeline learned about a
single camera view at a single timestamp: how many points survived each
preprocessing stage, the exact projection matrix used, the per-object LiDAR and
image features, the map context, and the discrepancy verdict.

The schema is a first-class artefact: it is a ``pyarrow`` schema object, every
record is validated against it before being written, and ``docs/SCHEMA.md``
documents it field by field.  Bumping ``RECORD_SCHEMA_VERSION`` is required
whenever a field is added, removed or retyped.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pyarrow as pa

__all__ = [
    "RECORD_SCHEMA_VERSION",
    "OBJECT_FIELDS",
    "RECORD_SCHEMA",
    "build_record",
    "validate_record",
    "records_to_table",
    "empty_table",
    "PROJECTION_TRANSFORM_LEN",
]

RECORD_SCHEMA_VERSION = "1.0.0"
PROJECTION_TRANSFORM_LEN = 16

#: Nested struct describing one annotated object inside a frame.
OBJECT_FIELDS: list[tuple[str, pa.DataType]] = [
    ("track_id", pa.string()),
    ("category", pa.string()),
    ("num_lidar_points", pa.int32()),
    ("range_m", pa.float64()),
    ("mean_depth_m", pa.float64()),
    ("nearest_point_range_m", pa.float64()),
    ("visible", pa.bool_()),
    ("bbox2d", pa.list_(pa.float32(), 4)),
    #: hull of the *projected sweep points* that landed on the object; comparing
    #: it with ``bbox2d`` (built from the annotated corners) is exactly the
    #: projection-accuracy metric that scripts/run_evaluation.py reports.
    ("bbox2d_points", pa.list_(pa.float32(), 4)),
    ("num_points_in_frustum", pa.int32()),
    ("occlusion_ratio", pa.float64()),
    ("center_ego", pa.list_(pa.float32(), 3)),
    ("size", pa.list_(pa.float32(), 3)),
    ("yaw", pa.float32()),
]

RECORD_SCHEMA: pa.Schema = pa.schema(
    [
        # -- identity -------------------------------------------------------
        ("schema_version", pa.string()),
        ("segment_id", pa.string()),
        ("segment_bucket", pa.int32()),
        ("frame_index", pa.int32()),
        ("timestamp", pa.float64()),
        ("camera", pa.string()),
        # -- stage counts ---------------------------------------------------
        ("num_points_raw", pa.int32()),
        ("num_points_voxel", pa.int32()),
        ("num_points_motion_compensated", pa.int32()),
        ("num_points_non_ground", pa.int32()),
        ("num_points_in_frustum", pa.int32()),
        ("num_points_associated", pa.int32()),
        # -- calibration / projection --------------------------------------
        ("projection_transform", pa.list_(pa.float64(), PROJECTION_TRANSFORM_LEN)),
        ("image_width", pa.int32()),
        ("image_height", pa.int32()),
        # -- objects --------------------------------------------------------
        ("num_objects", pa.int32()),
        ("num_objects_with_points", pa.int32()),
        ("num_objects_visible", pa.int32()),
        ("objects", pa.list_(pa.struct(OBJECT_FIELDS))),
        # -- map context ----------------------------------------------------
        ("ego_lane_id", pa.string()),
        ("lateral_offset_m", pa.float64()),
        ("heading_error_rad", pa.float64()),
        ("distance_to_intersection_m", pa.float64()),
        ("in_crosswalk_zone", pa.bool_()),
        ("num_lanes_within_50m", pa.int32()),
        # -- discrepancy ----------------------------------------------------
        ("discrepancy_flag", pa.bool_()),
        ("discrepancy_score", pa.float64()),
        ("discrepancy_type", pa.string()),
        # -- artefacts ------------------------------------------------------
        ("overlay_path", pa.string()),
    ]
)

_OBJECT_STRUCT = pa.struct(OBJECT_FIELDS)


def empty_table() -> pa.Table:
    """An empty table with the record schema (handy for tests and for drivers)."""
    return pa.Table.from_pylist([], schema=RECORD_SCHEMA)


def _coerce_bbox2d(value: Any) -> list[float] | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != 4:
        raise ValueError(f"bbox2d must have 4 elements, got {arr.size}")
    return [float(v) for v in arr]


def _coerce_vec(value: Any, n: int) -> list[float]:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != n:
        raise ValueError(f"expected {n} elements, got {arr.size}")
    return [float(v) for v in arr]


def build_record(
    *,
    segment_id: str,
    frame_index: int,
    timestamp: float,
    camera: str,
    stage_counts: dict[str, int],
    projection_transform: np.ndarray,
    objects: Sequence[dict[str, Any]],
    map_context: dict[str, Any] | None = None,
    discrepancy_flag: bool = False,
    discrepancy_score: float = 0.0,
    discrepancy_type: str = "none",
    overlay_path: str | None = None,
    segment_bucket: int = 0,
    image_size: tuple[int, int] = (0, 0),
) -> dict[str, Any]:
    """Assemble one schema-conformant record from the pipeline's stage outputs.

    ``stage_counts`` carries the point counts, ``objects`` the entries produced by
    :func:`lcmf.fusion.per_object_features`, and ``map_context`` the dict from
    :func:`lcmf.mapping.frame_map_context`.  Everything is coerced to the exact
    Arrow types so that ``pa.Table.from_pylist`` never has to guess.
    """
    map_context = map_context or {}
    transform = np.asarray(projection_transform, dtype=np.float64).reshape(-1)
    if transform.size != PROJECTION_TRANSFORM_LEN:
        raise ValueError(
            f"projection_transform must have {PROJECTION_TRANSFORM_LEN} elements, got {transform.size}"
        )

    object_rows = []
    for obj in objects:
        object_rows.append(
            {
                "track_id": str(obj.get("track_id", "")),
                "category": str(obj.get("category", "")),
                "num_lidar_points": int(obj.get("num_lidar_points", 0)),
                "range_m": float(obj.get("range_m", 0.0)),
                "mean_depth_m": float(obj.get("mean_depth", obj.get("mean_depth_m", 0.0))),
                "nearest_point_range_m": float(obj.get("nearest_point_range_m", 0.0)),
                "visible": bool(obj.get("visible", False)),
                "bbox2d": _coerce_bbox2d(obj.get("bbox2d")),
                "bbox2d_points": _coerce_bbox2d(obj.get("bbox2d_points")),
                "num_points_in_frustum": int(obj.get("num_points_in_frustum", 0)),
                "occlusion_ratio": float(obj.get("occlusion_ratio", 0.0)),
                "center_ego": _coerce_vec(obj.get("center_ego", [0.0, 0.0, 0.0]), 3),
                "size": _coerce_vec(obj.get("size", [0.0, 0.0, 0.0]), 3),
                "yaw": float(obj.get("yaw", 0.0)),
            }
        )

    dist = float(map_context.get("distance_to_intersection_m", float("nan")))
    if not np.isfinite(dist):
        dist = -1.0  # Arrow float64 is fine with NaN but -1 keeps the SQL simpler

    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "segment_id": segment_id,
        "segment_bucket": int(segment_bucket),
        "frame_index": int(frame_index),
        "timestamp": float(timestamp),
        "camera": camera,
        "num_points_raw": int(stage_counts.get("num_points_raw", 0)),
        "num_points_voxel": int(stage_counts.get("num_points_voxel", 0)),
        "num_points_motion_compensated": int(stage_counts.get("num_points_motion_compensated", 0)),
        "num_points_non_ground": int(stage_counts.get("num_points_non_ground", 0)),
        "num_points_in_frustum": int(stage_counts.get("num_points_in_frustum", 0)),
        "num_points_associated": int(stage_counts.get("num_points_associated", 0)),
        "projection_transform": [float(v) for v in transform],
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "num_objects": len(object_rows),
        "num_objects_with_points": sum(1 for o in object_rows if o["num_lidar_points"] > 0),
        "num_objects_visible": sum(1 for o in object_rows if o["visible"]),
        "objects": object_rows,
        "ego_lane_id": str(map_context.get("ego_lane_id", "")),
        "lateral_offset_m": float(map_context.get("lateral_offset_m", 0.0)),
        "heading_error_rad": float(map_context.get("heading_error_rad", 0.0)),
        "distance_to_intersection_m": dist,
        "in_crosswalk_zone": bool(map_context.get("in_crosswalk_zone", False)),
        "num_lanes_within_50m": int(map_context.get("num_lanes_in_radius", 0)),
        "discrepancy_flag": bool(discrepancy_flag),
        "discrepancy_score": float(discrepancy_score),
        "discrepancy_type": str(discrepancy_type),
        "overlay_path": overlay_path,
    }


def validate_record(record: dict[str, Any], schema: pa.Schema | None = None) -> pa.Table:
    """Validate one record against the schema and return it as a one-row table.

    Raises ``pyarrow.ArrowInvalid`` (or ``ValueError``) when a field is missing,
    has the wrong type or violates the fixed-size list lengths.  The pipeline
    calls this for every record it writes, so a schema regression fails loudly
    and early rather than producing an unreadable dataset.
    """
    schema = schema or RECORD_SCHEMA
    missing = [f.name for f in schema if f.name not in record]
    if missing:
        raise ValueError(f"record is missing schema fields: {missing}")
    unknown = [k for k in record if k not in schema.names]
    if unknown:
        raise ValueError(f"record has fields not in the schema: {unknown}")
    return pa.Table.from_pylist([record], schema=schema)


def records_to_table(records: Sequence[dict[str, Any]], schema: pa.Schema | None = None) -> pa.Table:
    """Validate a batch of records and convert them into one Arrow table."""
    schema = schema or RECORD_SCHEMA
    if not records:
        return pa.Table.from_pylist([], schema=schema)
    for rec in records:
        missing = [f.name for f in schema if f.name not in rec]
        if missing:
            raise ValueError(f"record {rec.get('segment_id')}/{rec.get('frame_index')} missing {missing}")
    # ``_OBJECT_STRUCT`` keeps a single canonical struct definition alive for
    # callers that want to introspect the nested type.
    _ = _OBJECT_STRUCT
    return pa.Table.from_pylist(list(records), schema=schema)
