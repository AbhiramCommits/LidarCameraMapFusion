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
    #: Heights in rules (a) and (b) are measured from the local road surface: the
    #: low returns of each grid cell, or of a nearby cell plus the steepest rise a
    #: road is allowed between the two.
    ground_cell_m: float = 2.0
    ground_reach_m: float = 10.0
    ground_max_slope: float = 0.15
    #: A cell whose low point is this far below its neighbours holds reflections
    #: (a wet or shiny road mirrors the beam) and is left out.
    ground_ghost_m: float = 1.0
    # (a) drivable-surface occupancy
    drivable_height_m: float = 0.4
    #: Returns higher than this above the road do not block a car.
    obstacle_top_m: float = 2.5
    #: A solid obstacle is expected to return about this many points at the
    #: detector's working range (~20 m).  Scores are the observed cluster size
    #: divided by it, capped at 1, so the rule is an absolute (not range-scaled)
    #: point-count test -- range scaling blows up at close range where the
    #: obstacle simply fills the field of view.
    drivable_points_ref: float = 60.0
    drivable_min_points: int = 8
    drivable_min_extent_m: float = 1.0
    drivable_cluster_cell_m: float = 2.0
    drivable_score_cap: float = 1.0
    #: Annotated boxes are dilated by this much before their points are excluded
    #: from the static-structure rules: ego-motion compensation shears *moving*
    #: objects out of their own annotations, so a margin is needed or every
    #: passing car looks like an unrecorded obstacle.  Too large a margin starts
    #: swallowing genuine unannotated obstacles next to a car.
    exclude_margin_m: float = 0.8
    #: Annotated categories that are not excluded: they are the obstacles to find.
    static_categories: tuple[str, ...] = ("movable_object.", "static_object.")
    # (b) missing-lane evidence
    structure_height_band: tuple[float, float] = (0.3, 2.5)
    #: Structure this close to the edge of the mapped drivable area is roadside.
    drivable_edge_m: float = 0.5
    structure_min_points: int = 12
    structure_min_extent_m: float = 2.0
    structure_corridor_m: float = 6.0
    # (c) geometry mismatch
    geometry_offset_threshold_m: float = 1.0
    geometry_consecutive_frames: int = 3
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
