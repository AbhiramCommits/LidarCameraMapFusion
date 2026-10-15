"""Central configuration for the fusion pipeline.

Keeping every tunable in one frozen-by-convention dataclass makes the batch
pipeline picklable (workers get the config shipped to them) and makes the
detector thresholds auditable -- which matters because the discrepancy detector's
precision/recall is reported against a specific operating point.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["FusionConfig", "DEFAULT_CAMERAS"]

#: The three forward cameras the synthetic logs provide.
DEFAULT_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")


@dataclass
class FusionConfig:
    """All preprocessing / projection / detection thresholds in one place."""

    # -- preprocessing -----------------------------------------------------
    voxel_size: float = 0.2
    ground_method: str = "ransac"  # "ransac" | "z"
    ground_z_threshold: float = -1.4
    ground_distance_threshold: float = 0.15
    ground_ransac_iterations: int = 120
    min_depth: float = 1.0
    max_depth: float = 80.0

    # -- cameras -----------------------------------------------------------
    cameras: tuple[str, ...] = DEFAULT_CAMERAS

    # -- object association / features -------------------------------------
    min_object_points: int = 1

    # -- map join ----------------------------------------------------------
    map_radius_m: float = 50.0
    lane_search_radius_m: float = 12.0

    # -- discrepancy detection --------------------------------------------
    # (a) drivable-surface occupancy
    drivable_height_m: float = 0.4
    drivable_min_points: int = 25
    drivable_score_ref: int = 200
    # (b) missing-lane evidence
    structure_height_band: tuple[float, float] = (0.3, 4.0)
    structure_min_points: int = 12
    structure_min_extent_m: float = 2.0
    structure_corridor_m: float = 6.0
    # (c) geometry mismatch
    geometry_offset_threshold_m: float = 1.0
    geometry_consecutive_frames: int = 5
    # decision
    discrepancy_threshold: float = 0.5

    # -- batch pipeline ----------------------------------------------------
    segment_buckets: int = 64
    points_score_cap: int = 200

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d
