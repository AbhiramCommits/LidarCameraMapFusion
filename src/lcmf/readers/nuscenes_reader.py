"""Adapter that plugs the *real* nuScenes devkit into the ``LogReader`` protocol.

The nuScenes archives require accepting a licence and are far larger than any CI
runner, so this module is **documented but not exercised in CI**.  It is here to
prove the pipeline is not welded to the synthetic format: swapping the reader is
the only change needed to run the whole chain on real data.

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

_INSTALL_HINT = (
    "The nuScenes devkit is not installed. Install it with `pip install nuscenes-devkit` "
    "(and accept the nuScenes terms of use) to read real logs. The synthetic reader "
    "`lcmf.readers.synth_reader.SynthLogReader` needs no extra dependencies."
)


class NuScenesUnavailable(ImportError):
    """Raised when the nuScenes devkit cannot be imported."""


def _require_nuscenes():  # pragma: no cover - only runs when the devkit is present
    try:
        from nuscenes.nuscenes import NuScenes  # type: ignore
    except ImportError as exc:
        raise NuScenesUnavailable(_INSTALL_HINT) from exc
    return NuScenes


def _yaw_from_quaternion(q: np.ndarray) -> float:  # pragma: no cover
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

    def __init__(self, dataroot: str, version: str = "v1.0-mini", verbose: bool = False) -> None:
        NuScenes = _require_nuscenes()
        if not os.path.isdir(dataroot):
            raise FileNotFoundError(f"nuScenes dataroot {dataroot!r} does not exist")
        self.dataroot = dataroot
        self.version = version
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=verbose)
        self._cache: dict[str, SegmentData] = {}

    # -- discovery ---------------------------------------------------------
    def list_segments(self) -> list[str]:
        """Segment ids are scene tokens, ordered by scene name."""
        scenes = sorted(self.nusc.scene, key=lambda s: s["name"])
        return [s["token"] for s in scenes]

    def segment_name(self, segment_id: str) -> str:
        return self.nusc.get("scene", segment_id)["name"]

    # -- loading -----------------------------------------------------------
    def calibrations(self, segment_id: str) -> dict[str, SensorCalibration]:  # pragma: no cover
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

    def read_map(self, segment_id: str) -> LogMap:  # pragma: no cover
        """Pull lane, crosswalk and intersection geometry from the map expansion.

        Requires the ``nuscenes.map_expansion`` resources, i.e. a full dataroot.
        """
        scene = self.nusc.get("scene", segment_id)
        log = self.nusc.get("log", scene["log_token"])
        try:
            from nuscenes.map_expansion.map_api import NuScenesMap  # type: ignore

            nusc_map = NuScenesMap(dataroot=self.dataroot, map_name=log["location"])
        except Exception as exc:  # pragma: no cover - optional resource
            raise NuScenesUnavailable(
                f"could not load the nuScenes map expansion for location {log['location']!r}: {exc}"
            ) from exc

        lanes: list[Lane] = []
        for rec in nusc_map.lane:
            pts = np.asarray(nusc_map.discretize_lane(rec["token"], resolution_meters=1.0), dtype=np.float64)
            if pts.shape[0] < 2:
                continue
            xyz = np.concatenate([pts, np.zeros((pts.shape[0], 1))], axis=1)
            lanes.append(
                Lane(
                    lane_id=rec["token"],
                    centerline=xyz,
                    width=float(rec.get("lane_width", 3.5)),
                    left_boundary=None,
                    right_boundary=None,
                )
            )

        def _polygons(records) -> list[Polygon]:
            out = []
            for rec in records:
                for poly in rec["polygon_tokens"]:
                    pts = np.asarray(nusc_map.extract_polygon(poly).exterior.coords, dtype=np.float64)
                    if pts.shape[0] < 3:
                        continue
                    xyz = np.concatenate([pts, np.zeros((pts.shape[0], 1))], axis=1)
                    out.append(Polygon(polygon_id=poly, polygon=xyz))
            return out

        return LogMap(
            segment_id=segment_id,
            lanes=lanes,
            crosswalks=_polygons(nusc_map.ped_crossing),
            intersections=_polygons(nusc_map.walkway),
            lane_width=3.5,
            metadata={"location": log["location"]},
        )

    def read_segment(self, segment_id: str) -> SegmentData:  # pragma: no cover
        if segment_id in self._cache:
            return self._cache[segment_id]
        scene = self.nusc.get("scene", segment_id)
        calibrations = self.calibrations(segment_id)

        frames: list[Frame] = []
        token = scene["first_sample_token"]
        idx = 0
        while token:
            sample = self.nusc.get("sample", token)
            ego = self.nusc.get("ego_pose", self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"])
            sensors: dict[str, SensorFrame] = {}
            for channel, sd_token in sample["data"].items():
                sd = self.nusc.get("sample_data", sd_token)
                path = os.path.join(self.dataroot, sd["filename"])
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
                    timestamp=float(ego["timestamp"]) * 1e-6,
                    ego_pose=EgoPose(
                        timestamp=float(ego["timestamp"]) * 1e-6,
                        translation=np.asarray(ego["translation"], dtype=np.float64),
                        rotation=np.asarray(ego["rotation"], dtype=np.float64),
                    ),
                    sensors=sensors,
                    annotations=anns,
                )
            )
            token = sample["next"]
            idx += 1

        tree = make_transform_tree(calibrations, [f.ego_pose for f in frames])
        data = SegmentData(
            segment_id=segment_id,
            frames=frames,
            calibrations=calibrations,
            map=self.read_map(segment_id),
            tree=tree,
            metadata={"scene_name": scene["name"], "nbr_samples": scene["nbr_samples"]},
        )
        self._cache[segment_id] = data
        return data

    def read_frame(self, segment_id: str, frame_index: int) -> Frame:  # pragma: no cover
        return self.read_segment(segment_id).frames[frame_index]

    def read_lidar(self, frame: Frame, sensor: str | None = None) -> np.ndarray:  # pragma: no cover
        """Load a nuScenes ``.pcd.bin`` sweep as ``(N, 5)`` ``[x, y, z, intensity, t_offset]``."""
        try:
            from nuscenes.utils.data_classes import LidarPointCloud  # type: ignore
        except ImportError as exc:
            raise NuScenesUnavailable(_INSTALL_HINT) from exc
        name = sensor or frame.lidar_name()
        sf = frame.sensors[name]
        pc = LidarPointCloud.from_file(sf.path)
        pts = pc.points.T.astype(np.float64)  # (N, 4) x, y, z, intensity
        # The public release has no per-point timestamps: motion compensation is a no-op.
        zeros = np.zeros((pts.shape[0], 1), dtype=np.float64)
        return np.concatenate([pts, zeros], axis=1)

    # -- internals ---------------------------------------------------------
    def _sweeps(self, sample_data_token: str) -> list[dict[str, Any]]:  # pragma: no cover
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

    def _annotation(self, token: str) -> BoundingBox3D:  # pragma: no cover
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


def _make_tf(translation, rotation) -> np.ndarray:  # pragma: no cover
    from ..geometry import make_transform

    return make_transform(translation, rotation)
