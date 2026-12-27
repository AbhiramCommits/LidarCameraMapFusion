"""Adapter that plugs the nuScenes devkit into the ``LogReader`` protocol.

The archives need a licence and are too large for CI, so the unit tests cover this
module with a small fake devkit; ``scripts/evaluate_nuscenes.py`` runs it on the
real v1.0-mini scenes.

Install and use::

    pip install nuscenes-devkit
    python - <<'PY'
    from lcmf.readers.nuscenes_reader import NuScenesLogReader
    reader = NuScenesLogReader("/data/sets/nuscenes", version="v1.0-mini")
    seg = reader.read_segment(reader.list_segments()[0])
    PY

Mapping to the internal data model
----------------------------------
======================================  ==========================================
nuScenes                                ``lcmf``
======================================  ==========================================
``calibrated_sensor.translation`` /      ``SensorCalibration`` (``sensor -> ego``)
``.rotation``
``sample_data.calibrated_sensor``        ``SensorFrame`` payload path
``ego_pose.translation`` / ``.rotation`` ``EgoPose`` (``ego -> global``)
``sample_annotation``                    ``BoundingBox3D`` (global ``wlh`` + yaw)
``nuScenesMap`` lane / crosswalk /       ``LogMap`` polylines and polygons
pedestrian-crossing records
======================================  ==========================================

A *segment* maps to a nuScenes ``scene``.  Each key-frame ``sample`` becomes a
:class:`~lcmf.readers.base.Frame`; non-key-frame sweeps are attached to the
preceding key frame in the ``sensors`` metadata as ``sweeps``.

Note on per-point timestamps
----------------------------
The public nuScenes release does not ship per-point time offsets, so
``read_lidar`` returns ``t_offset == 0`` for every point and
:func:`lcmf.preprocess.ego_motion_compensate` becomes a no-op on real data.
The synthetic generator deliberately *does* provide sweep offsets precisely so
that stage can be validated.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from ..geometry import transform_points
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

__all__ = ["NuScenesLogReader", "NuScenesUnavailable"]

#: The recording car in its own ego frame (rear axle on the ground), with a margin:
#: ``(x_min, x_max, y_min, y_max, z_max)``.  The roof LiDAR sees its bonnet and roof.
EGO_VEHICLE_BOX = (-1.1, 3.8, -1.1, 1.1, 2.3)

#: Map elements farther than this from the driven path are not loaded.
MAP_MARGIN_M = 110.0
DEFAULT_LANE_WIDTH_M = 3.5

_INSTALL_HINT = (
    "The nuScenes devkit is not installed. Install it with `pip install nuscenes-devkit` "
    "(and accept the nuScenes terms of use) to read real logs. The synthetic reader "
    "`lcmf.readers.synth_reader.SynthLogReader` needs no extra dependencies."
)


class NuScenesUnavailable(ImportError):
    """Raised when the nuScenes devkit cannot be imported."""


def _require_nuscenes():
    try:
        from nuscenes.nuscenes import NuScenes  # type: ignore
    except ImportError as exc:
        raise NuScenesUnavailable(_INSTALL_HINT) from exc
    return NuScenes


def _yaw_from_quaternion(q: np.ndarray) -> float:
    """Extract the yaw (rotation about +z) from a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class NuScenesLogReader:
    """``LogReader`` implementation backed by the official nuScenes devkit.

    Parameters
    ----------
    dataroot
        Directory holding ``samples``/``sweeps``/``v1.0-*`` metadata.
    version
        One of ``v1.0-mini``, ``v1.0-trainval``, ``v1.0-test``.
    """

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        verbose: bool = False,
        cache_segments: bool = True,
    ) -> None:
        NuScenes = _require_nuscenes()
        if not os.path.isdir(dataroot):
            raise FileNotFoundError(f"nuScenes dataroot {dataroot!r} does not exist")
        self.dataroot = dataroot
        self.root = dataroot  # what the batch pipeline hands to its workers
        self.cache_segments = cache_segments
        self.version = version
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)
        self._cache: dict[str, SegmentData] = {}
        self._calibrations: dict[str, dict[str, SensorCalibration]] = {}

    # -- discovery ---------------------------------------------------------
    def list_segments(self) -> list[str]:
        """Segment ids are scene tokens, ordered by scene name."""
        scenes = sorted(self.nusc.scene, key=lambda s: s["name"])
        return [s["token"] for s in scenes]

    def segment_name(self, segment_id: str) -> str:
        return self.nusc.get("scene", segment_id)["name"]

    # -- loading -----------------------------------------------------------
    def calibrations(self, segment_id: str) -> dict[str, SensorCalibration]:
        scene = self.nusc.get("scene", segment_id)
        sample = self.nusc.get("sample", scene["first_sample_token"])
        out: dict[str, SensorCalibration] = {}
        for channel, sd_token in sample["data"].items():
            sd = self.nusc.get("sample_data", sd_token)
            cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            sensor = self.nusc.get("sensor", cs["sensor_token"])
            intrinsics = np.asarray(cs["camera_intrinsic"], dtype=np.float64) if cs["camera_intrinsic"] else None
            out[channel] = SensorCalibration(
                name=channel,
                modality=sensor["modality"],
                translation=np.asarray(cs["translation"], dtype=np.float64),
                rotation=np.asarray(cs["rotation"], dtype=np.float64),
                transform_sensor_to_ego=_make_tf(cs["translation"], cs["rotation"]),
                intrinsics=intrinsics,
                width=int(sd["width"]) if sd.get("width") else None,
                height=int(sd["height"]) if sd.get("height") else None,
                metadata={"sensor_channel": channel, "fileformat": sd.get("fileformat")},
            )
        return out

    def _path_xy(self, segment_id: str) -> np.ndarray:
        """Ego positions at the key frames of a scene."""
        out = []
        token = self.nusc.get("scene", segment_id)["first_sample_token"]
        while token:
            sample = self.nusc.get("sample", token)
            sd = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            out.append(self.nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2])
            token = sample["next"]
        return np.asarray(out, dtype=np.float64)

    def _map_near_path(self, segment_id: str, layers: list[str]) -> tuple[Any, dict[str, list[str]]]:
        """The scene's city map, and the records of ``layers`` around the driven path."""
        scene = self.nusc.get("scene", segment_id)
        log = self.nusc.get("log", scene["log_token"])
        try:
            from nuscenes.map_expansion.map_api import NuScenesMap  # type: ignore

            nusc_map = NuScenesMap(dataroot=self.dataroot, map_name=log["location"])
        except Exception as exc:
            raise NuScenesUnavailable(
                f"could not load the nuScenes map expansion for location {log['location']!r}: {exc}"
            ) from exc

        path = self._path_xy(segment_id)
        lo, hi = path.min(axis=0) - MAP_MARGIN_M, path.max(axis=0) + MAP_MARGIN_M
        return nusc_map, nusc_map.get_records_in_patch((*lo, *hi), layers, mode="intersect")

    def read_map(self, segment_id: str) -> LogMap:
        """Lanes, crosswalks and intersections near the driven path.

        Lanes come with their surveyed outline.  Lane connectors (the paths through
        a junction) only have a centreline, so they keep the default width.
        """
        nusc_map, near = self._map_near_path(
            segment_id, ["lane", "lane_connector", "ped_crossing", "road_segment"]
        )

        def outline(record: dict[str, Any]) -> np.ndarray:
            xy = np.asarray(
                nusc_map.extract_polygon(record["polygon_token"]).exterior.coords, dtype=np.float64
            )[:, :2]
            return np.concatenate([xy, np.zeros((xy.shape[0], 1))], axis=1)

        def polygons(layer: str, keep=lambda record: True) -> list[Polygon]:
            records = [nusc_map.get(layer, t) for t in near[layer]]
            return [Polygon(rec["token"], outline(rec)) for rec in records if keep(rec)]

        lanes: list[Lane] = []
        centrelines = nusc_map.discretize_lanes(near["lane"] + near["lane_connector"], 1.0)
        surveyed = set(near["lane"])
        for token, poses in centrelines.items():
            xyz = np.asarray(poses, dtype=np.float64).reshape(-1, 3).copy()
            xyz[:, 2] = 0.0  # the third value is a heading; the map is flat
            if xyz.shape[0] < 2:
                continue
            polygon, width = None, DEFAULT_LANE_WIDTH_M
            if token in surveyed:
                polygon = outline(nusc_map.get("lane", token))
                length = float(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum())
                width = _polygon_area(polygon[:, :2]) / max(length, 1e-6)
            lanes.append(Lane(lane_id=token, centerline=xyz, width=width, polygon=polygon))

        return LogMap(
            segment_id=segment_id,
            lanes=lanes,
            crosswalks=polygons("ped_crossing"),
            intersections=polygons("road_segment", lambda rec: rec["is_intersection"]),
            lane_width=DEFAULT_LANE_WIDTH_M,
            metadata={"location": nusc_map.map_name},
            drivable_areas=self.drivable_area(segment_id),
        )

    def drivable_area(self, segment_id: str) -> list[list[np.ndarray]]:
        """Mapped drivable areas near the driven path, in the global frame.

        Each area is its outer ring followed by the rings of its holes.
        """
        nusc_map, near = self._map_near_path(segment_id, ["drivable_area"])
        areas = []
        for token in near["drivable_area"]:
            for polygon_token in nusc_map.get("drivable_area", token)["polygon_tokens"]:
                shape = nusc_map.extract_polygon(polygon_token)
                rings = [np.asarray(r.coords)[:, :2] for r in (shape.exterior, *shape.interiors)]
                areas.append([np.concatenate([r, np.zeros((len(r), 1))], axis=1) for r in rings])
        return areas

    def read_segment(self, segment_id: str) -> SegmentData:
        if segment_id in self._cache:
            return self._cache[segment_id]
        scene = self.nusc.get("scene", segment_id)
        calibrations = self.calibrations(segment_id)

        frames: list[Frame] = []
        poses: dict[float, EgoPose] = {}
        token = scene["first_sample_token"]
        idx = 0
        while token:
            sample = self.nusc.get("sample", token)
            ego_pose = self._ego_pose(self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"]))
            sensors: dict[str, SensorFrame] = {}
            for channel, sd_token in sample["data"].items():
                sd = self.nusc.get("sample_data", sd_token)
                path = os.path.join(self.dataroot, sd["filename"])
                pose = self._ego_pose(sd)
                poses[pose.timestamp] = pose
                sensors[channel] = SensorFrame(
                    name=channel,
                    timestamp=float(sd["timestamp"]) * 1e-6,
                    path=path,
                    metadata={
                        "modality": calibrations[channel].modality,
                        "width": calibrations[channel].width,
                        "height": calibrations[channel].height,
                        "sweeps": self._sweeps(sd_token),
                    },
                )
            anns = [self._annotation(t) for t in sample["anns"]]
            frames.append(
                Frame(
                    segment_id=segment_id,
                    frame_index=idx,
                    timestamp=ego_pose.timestamp,
                    ego_pose=ego_pose,
                    sensors=sensors,
                    annotations=anns,
                )
            )
            token = sample["next"]
            idx += 1

        # Every sensor sample has its own pose, so camera timestamps resolve exactly.
        tree = make_transform_tree(calibrations, [poses[t] for t in sorted(poses)])
        data = SegmentData(
            segment_id=segment_id,
            frames=frames,
            calibrations=calibrations,
            map=self.read_map(segment_id),
            tree=tree,
            metadata={"scene_name": scene["name"], "nbr_samples": scene["nbr_samples"]},
        )
        if self.cache_segments:
            self._cache[segment_id] = data
        return data

    def read_frame(self, segment_id: str, frame_index: int) -> Frame:
        return self.read_segment(segment_id).frames[frame_index]

    def read_lidar(self, frame: Frame, sensor: str | None = None) -> np.ndarray:
        """Load a nuScenes ``.pcd.bin`` sweep as ``(N, 5)`` ``[x, y, z, intensity, t_offset]``."""
        try:
            from nuscenes.utils.data_classes import LidarPointCloud  # type: ignore
        except ImportError as exc:
            raise NuScenesUnavailable(_INSTALL_HINT) from exc
        name = sensor or frame.lidar_name()
        sf = frame.sensors[name]
        pc = LidarPointCloud.from_file(sf.path)
        pts = pc.points.T.astype(np.float64)  # (N, 4) x, y, z, intensity
        pts = pts[~self._on_ego_vehicle(frame.segment_id, name, pts)]
        # The public release has no per-point timestamps: motion compensation is a no-op.
        zeros = np.zeros((pts.shape[0], 1), dtype=np.float64)
        return np.concatenate([pts, zeros], axis=1)

    # -- internals ---------------------------------------------------------
    def _ego_pose(self, sample_data: dict[str, Any]) -> EgoPose:
        ego = self.nusc.get("ego_pose", sample_data["ego_pose_token"])
        return EgoPose(
            timestamp=float(ego["timestamp"]) * 1e-6,
            translation=np.asarray(ego["translation"], dtype=np.float64),
            rotation=np.asarray(ego["rotation"], dtype=np.float64),
        )

    def _on_ego_vehicle(self, segment_id: str, sensor: str, pts: np.ndarray) -> np.ndarray:
        """Mask of returns from the recording car itself."""
        if segment_id not in self._calibrations:
            self._calibrations[segment_id] = self.calibrations(segment_id)
        to_ego = self._calibrations[segment_id][sensor].transform_sensor_to_ego
        x, y, z = transform_points(to_ego, pts[:, :3]).T
        x0, x1, y0, y1, z1 = EGO_VEHICLE_BOX
        return (x > x0) & (x < x1) & (y > y0) & (y < y1) & (z < z1)

    def _sweeps(self, sample_data_token: str) -> list[dict[str, Any]]:
        """Walk the ``prev`` chain of non-key-frame sweeps for one channel."""
        out = []
        prev = self.nusc.get("sample_data", sample_data_token)["prev"]
        while prev:
            sd = self.nusc.get("sample_data", prev)
            if sd["is_key_frame"]:
                break
            out.append({"path": os.path.join(self.dataroot, sd["filename"]), "timestamp": float(sd["timestamp"]) * 1e-6})
            prev = sd["prev"]
        return out

    def _annotation(self, token: str) -> BoundingBox3D:
        a = self.nusc.get("sample_annotation", token)
        return BoundingBox3D(
            track_id=a["instance_token"],
            category=a["category_name"],
            center=np.asarray(a["translation"], dtype=np.float64),
            size=np.asarray(a["size"], dtype=np.float64),
            yaw=_yaw_from_quaternion(np.asarray(a["rotation"], dtype=np.float64)),
            velocity=None,
            num_lidar_points=int(a.get("num_lidar_pts", -1)),
            attribute=a.get("attribute_tokens", [""])[0] if a.get("attribute_tokens") else "",
        )


def _make_tf(translation, rotation) -> np.ndarray:
    from ..geometry import make_transform

    return make_transform(translation, rotation)


def _polygon_area(xy: np.ndarray) -> float:
    """Shoelace area of a simple polygon."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))
