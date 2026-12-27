"""Sensor-log reader interface shared by every data source.

The pipeline never talks to a dataset directly: it talks to a :class:`LogReader`.
Two implementations ship with ``lcmf``:

* :class:`lcmf.readers.synth_reader.SynthLogReader` -- reads the synthetic logs
  produced by :mod:`lcmf.synth.generate` (used by the tests and CI).
* :class:`lcmf.readers.nuscenes_reader.NuScenesLogReader` -- wraps the official
  nuScenes devkit so a real dataset can be plugged in without touching anything
  downstream.  It is documented but never exercised in CI (the real archive
  needs a licence and is far too large).

The data model mirrors nuScenes closely: calibrations are ``sensor -> ego``,
annotations are 3D boxes in the **global** frame and the map is a set of global
polylines/polygons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..geometry import TransformTree, make_transform

__all__ = [
    "SensorCalibration",
    "EgoPose",
    "BoundingBox3D",
    "SensorFrame",
    "Frame",
    "Lane",
    "Polygon",
    "LogMap",
    "SegmentData",
    "LogReader",
    "make_transform_tree",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class SensorCalibration:
    """Intrinsics and ``sensor -> ego`` extrinsics for one sensor.

    ``rotation`` is a ``(w, x, y, z)`` quaternion and ``transform_sensor_to_ego``
    the equivalent ``4x4`` homogeneous matrix.  Cameras additionally carry a
    ``3x3`` intrinsic matrix and the image size.
    """

    name: str
    modality: str
    translation: np.ndarray
    rotation: np.ndarray
    transform_sensor_to_ego: np.ndarray
    intrinsics: np.ndarray | None = None
    width: int | None = None
    height: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_camera(self) -> bool:
        return self.modality == "camera"


@dataclass
class EgoPose:
    """Ego pose in the global frame at one timestamp."""

    timestamp: float
    translation: np.ndarray
    rotation: np.ndarray  # (w, x, y, z)

    def to_matrix(self) -> np.ndarray:
        return make_transform(self.translation, self.rotation)


@dataclass
class BoundingBox3D:
    """A 3D annotation, in global coordinates, nuScenes ``wlh`` conventions."""

    track_id: str
    category: str
    center: np.ndarray  # (3,) global
    size: np.ndarray  # (3,) width, length, height
    yaw: float
    velocity: np.ndarray | None = None
    num_lidar_points: int = -1
    attribute: str = ""

    def to_matrix(self) -> np.ndarray:
        return make_transform(self.center, _yaw_to_quat(self.yaw))


@dataclass
class SensorFrame:
    """Pointer to one sensor sample inside a frame."""

    name: str
    timestamp: float
    path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Frame:
    """One temporal sample: an ego pose, one sample per sensor, annotations."""

    segment_id: str
    frame_index: int
    timestamp: float
    ego_pose: EgoPose
    sensors: dict[str, SensorFrame]
    annotations: list[BoundingBox3D] = field(default_factory=list)

    def camera_names(self) -> list[str]:
        return sorted(n for n, s in self.sensors.items() if s.metadata.get("modality") == "camera")

    def lidar_name(self) -> str:
        for name, s in self.sensors.items():
            if s.metadata.get("modality") == "lidar":
                return name
        raise KeyError(f"frame {self.frame_index} of {self.segment_id} has no LiDAR sensor")


@dataclass
class Lane:
    """A lane centre-line plus its boundaries, in global coordinates."""

    lane_id: str
    centerline: np.ndarray  # (N, 3)
    width: float
    left_boundary: np.ndarray | None = None
    right_boundary: np.ndarray | None = None
    lane_offset: float = 0.0
    #: Surveyed lane outline ``(M, 2+)``; without it the centreline is buffered by half the width.
    polygon: np.ndarray | None = None


@dataclass
class Polygon:
    """A closed polygon in global coordinates (crosswalk, intersection, ...)."""

    polygon_id: str
    polygon: np.ndarray  # (N, 3)


@dataclass
class LogMap:
    """The map layer for one segment."""

    segment_id: str
    lanes: list[Lane] = field(default_factory=list)
    crosswalks: list[Polygon] = field(default_factory=list)
    intersections: list[Polygon] = field(default_factory=list)
    lane_width: float = 3.5
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Each area is its outer ring followed by the rings of its holes.  Empty when
    #: the map has no such layer.
    drivable_areas: list[list[np.ndarray]] = field(default_factory=list)


@dataclass
class SegmentData:
    """Everything the pipeline needs for one segment, with a ready-made tree."""

    segment_id: str
    frames: list[Frame]
    calibrations: dict[str, SensorCalibration]
    map: LogMap
    tree: TransformTree
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ego_poses(self) -> list[EgoPose]:
        return [f.ego_pose for f in self.frames]

    def get_frame(self, frame_index: int) -> Frame:
        return self.frames[frame_index]


# ---------------------------------------------------------------------------
# Reader protocol
# ---------------------------------------------------------------------------
@runtime_checkable
class LogReader(Protocol):
    """Structural interface every data source must satisfy.

    A reader is responsible for discovering segments, exposing calibrations,
    frames, annotations and the map, and for reporting the raw LiDAR/point-cloud
    payload of a sensor sample.
    """

    def list_segments(self) -> list[str]:
        """Return the ordered list of segment identifiers."""

    def read_segment(self, segment_id: str) -> SegmentData:
        """Load one segment (frames, calibrations, map, transform tree)."""

    def read_frame(self, segment_id: str, frame_index: int) -> Frame:
        """Load a single frame."""

    def read_map(self, segment_id: str) -> LogMap:
        """Load the map layer for a segment."""

    def calibrations(self, segment_id: str) -> dict[str, SensorCalibration]:
        """Return the ``sensor -> ego`` calibrations for a segment."""

    def read_lidar(self, frame: Frame, sensor: str | None = None) -> np.ndarray:
        """Return the ``(N, 5)`` LiDAR array ``[x, y, z, intensity, t_offset]``."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _yaw_to_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


def make_transform_tree(
    calibrations: dict[str, SensorCalibration],
    ego_poses: list[EgoPose],
) -> TransformTree:
    """Assemble the ``sensor -> ego -> global`` transform tree for a segment.

    Static calibration edges are added once; the ego pose becomes a timed edge so
    that any intermediate timestamp inside a LiDAR sweep can be resolved by
    interpolating the trajectory.
    """
    calib_mats = {name: cal.transform_sensor_to_ego for name, cal in calibrations.items()}
    times = [p.timestamp for p in ego_poses]
    transforms = [p.to_matrix() for p in ego_poses]
    return TransformTree.from_calibrations(calib_mats, times, transforms)
