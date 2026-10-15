"""Reader for the synthetic logs emitted by :mod:`lcmf.synth.generate`.

Layout of a segment directory::

    seg_0000/
        segment.json            # sensors, calibrations, per-frame ego poses
        annotations.json        # per-frame 3D boxes (global frame)
        map.json                # lanes / crosswalks / intersections
        discrepancy_gt.json     # injected-inconsistency ground truth
        lidar/0000.npy          # (N, 5) float32 [x, y, z, intensity, t_offset]
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .base import (
    BoundingBox3D,
    EgoPose,
    Frame,
    Lane,
    LogMap,
    Polygon,
    SegmentData,
    SensorCalibration,
    SensorFrame,
    make_transform_tree,
)

__all__ = ["SynthLogReader"]


class SynthLogReader:
    """Concrete :class:`~lcmf.readers.base.LogReader` over a ``data/raw`` tree."""

    def __init__(self, root: str, cache_segments: bool = True) -> None:
        self.root = root
        self.cache_segments = cache_segments
        self._cache: dict[str, SegmentData] = {}
        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"synthetic dataset directory {root!r} does not exist; "
                "run `python -m lcmf.synth.generate --out <dir> ...` first"
            )

    # -- discovery ---------------------------------------------------------
    def list_segments(self) -> list[str]:
        names = [
            d
            for d in os.listdir(self.root)
            if d.startswith("seg_") and os.path.isdir(os.path.join(self.root, d))
        ]
        return sorted(names)

    def segment_path(self, segment_id: str) -> str:
        return os.path.join(self.root, segment_id)

    # -- loading -----------------------------------------------------------
    def _read_json(self, segment_id: str, name: str) -> Any:
        with open(os.path.join(self.segment_path(segment_id), name), encoding="utf-8") as fh:
            return json.load(fh)

    def calibrations(self, segment_id: str) -> dict[str, SensorCalibration]:
        seg = self._read_json(segment_id, "segment.json")
        return _parse_calibrations(seg["sensors"])

    def read_map(self, segment_id: str) -> LogMap:
        raw = self._read_json(segment_id, "map.json")
        return _parse_map(segment_id, raw)

    def read_segment(self, segment_id: str) -> SegmentData:
        if self.cache_segments and segment_id in self._cache:
            return self._cache[segment_id]

        seg = self._read_json(segment_id, "segment.json")
        anns = self._read_json(segment_id, "annotations.json")
        calibrations = _parse_calibrations(seg["sensors"])
        log_map = self.read_map(segment_id)

        anns_by_frame = {int(a["frame_index"]): a["annotations"] for a in anns["frames"]}
        frames: list[Frame] = []
        for f in seg["frames"]:
            idx = int(f["frame_index"])
            pose = EgoPose(
                timestamp=float(f["timestamp"]),
                translation=np.asarray(f["ego_pose"]["translation"], dtype=np.float64),
                rotation=np.asarray(f["ego_pose"]["rotation"], dtype=np.float64),
            )
            sensors = {}
            for name, cal in calibrations.items():
                path = None
                if cal.modality == "lidar":
                    path = os.path.join(self.segment_path(segment_id), f["lidar_path"])
                sensors[name] = SensorFrame(
                    name=name,
                    timestamp=float(f["timestamp"]),
                    path=path,
                    metadata={
                        "modality": cal.modality,
                        "width": cal.width,
                        "height": cal.height,
                    },
                )
            frames.append(
                Frame(
                    segment_id=segment_id,
                    frame_index=idx,
                    timestamp=float(f["timestamp"]),
                    ego_pose=pose,
                    sensors=sensors,
                    annotations=[_parse_box(a) for a in anns_by_frame.get(idx, [])],
                )
            )

        tree = make_transform_tree(calibrations, [fr.ego_pose for fr in frames])
        data = SegmentData(
            segment_id=segment_id,
            frames=frames,
            calibrations=calibrations,
            map=log_map,
            tree=tree,
            metadata={
                "hz": seg.get("hz", 10.0),
                "sweep_period_s": seg.get("sweep_period_s", 0.1),
                "num_points": sum(int(f["num_points"]) for f in seg["frames"]),
            },
        )
        if self.cache_segments:
            self._cache[segment_id] = data
        return data

    def read_frame(self, segment_id: str, frame_index: int) -> Frame:
        return self.read_segment(segment_id).frames[frame_index]

    def read_discrepancy_gt(self, segment_id: str) -> dict[int, list[str]]:
        raw = self._read_json(segment_id, "discrepancy_gt.json")
        return {int(f["frame_index"]): list(f["types"]) for f in raw["frames"]}

    def read_lidar(self, frame: Frame, sensor: str | None = None) -> np.ndarray:
        name = sensor or frame.lidar_name()
        sf = frame.sensors[name]
        if sf.path is None:
            raise ValueError(f"sensor {name!r} of frame {frame.frame_index} has no payload path")
        return np.load(sf.path).astype(np.float64)


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
def _parse_calibrations(raw: dict[str, dict[str, Any]]) -> dict[str, SensorCalibration]:
    out: dict[str, SensorCalibration] = {}
    for name, spec in raw.items():
        T = spec.get("transform_sensor_to_ego")
        if T is None:
            T = np.eye(4)
        out[name] = SensorCalibration(
            name=name,
            modality=spec["modality"],
            translation=np.asarray(spec["translation"], dtype=np.float64),
            rotation=np.asarray(spec["rotation"], dtype=np.float64),
            transform_sensor_to_ego=np.asarray(T, dtype=np.float64),
            intrinsics=(
                np.asarray(spec["intrinsics"], dtype=np.float64) if spec.get("intrinsics") else None
            ),
            width=spec.get("width"),
            height=spec.get("height"),
            metadata={
                k: v
                for k, v in spec.items()
                if k not in {"modality", "translation", "rotation", "transform_sensor_to_ego", "intrinsics"}
            },
        )
    return out


def _parse_box(raw: dict[str, Any]) -> BoundingBox3D:
    vel = raw.get("velocity")
    return BoundingBox3D(
        track_id=raw["track_id"],
        category=raw["category"],
        center=np.asarray(raw["center"], dtype=np.float64),
        size=np.asarray(raw["size"], dtype=np.float64),
        yaw=float(raw["yaw"]),
        velocity=np.asarray(vel, dtype=np.float64) if vel is not None else None,
        num_lidar_points=int(raw.get("num_lidar_points", -1)),
        attribute=raw.get("attribute", ""),
    )


def _parse_map(segment_id: str, raw: dict[str, Any]) -> LogMap:
    lanes = []
    for lane in raw.get("lanes", []):
        lanes.append(
            Lane(
                lane_id=lane["lane_id"],
                centerline=np.asarray(lane["centerline"], dtype=np.float64),
                width=float(lane.get("width", raw.get("lane_width", 3.5))),
                left_boundary=(
                    np.asarray(lane["left_boundary"], dtype=np.float64)
                    if lane.get("left_boundary")
                    else None
                ),
                right_boundary=(
                    np.asarray(lane["right_boundary"], dtype=np.float64)
                    if lane.get("right_boundary")
                    else None
                ),
                lane_offset=float(lane.get("lane_offset", 0.0)),
            )
        )
    crosswalks = [
        Polygon(polygon_id=p["polygon_id"], polygon=np.asarray(p["polygon"], dtype=np.float64))
        for p in raw.get("crosswalks", [])
    ]
    intersections = [
        Polygon(polygon_id=p["polygon_id"], polygon=np.asarray(p["polygon"], dtype=np.float64))
        for p in raw.get("intersections", [])
    ]
    return LogMap(
        segment_id=segment_id,
        lanes=lanes,
        crosswalks=crosswalks,
        intersections=intersections,
        lane_width=float(raw.get("lane_width", 3.5)),
    )
