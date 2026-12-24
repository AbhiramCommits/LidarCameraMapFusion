"""The nuScenes reader against a small stand-in for the devkit.

The stand-in answers only what the real devkit answers, so a call to a method that
does not exist (which is how the first version of the reader failed) breaks here too.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from lcmf.config import FusionConfig
from lcmf.fusion import make_camera_projector
from lcmf.mapping import (
    exclude_annotated_mask,
    lane_polygons,
    load_map,
    min_distance_to_lanes,
    moving_object_boxes,
    point_to_polyline,
    polygon_distance,
)
from lcmf.pipeline import process_segment
from lcmf.readers import SynthLogReader, open_reader

IDENTITY = [1.0, 0.0, 0.0, 0.0]
CAMERA_ROTATION = [0.5, -0.5, 0.5, -0.5]  # optical axis along the car's x
SPEED = 10.0
CAMERA_LEAD_S = 0.04
CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")


def _rect(x0: float, x1: float, y0: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


class FakeNuScenes:
    """Two samples of a car driving along +x at 10 m/s; cameras fire 40 ms early."""

    def __init__(self, version: str, dataroot: str, verbose: bool) -> None:
        self.tables: dict[tuple[str, str], dict] = {}
        self.scene = [{"token": "scene", "name": "scene-0001", "log_token": "log", "nbr_samples": 2,
                       "first_sample_token": "s0"}]
        self.tables["scene", "scene"] = self.scene[0]
        self.tables["log", "log"] = {"location": "testville"}
        for channel in ("LIDAR_TOP", *CAMERAS):
            camera = channel != "LIDAR_TOP"
            self.tables["sensor", channel] = {"modality": "camera" if camera else "lidar"}
            self.tables["calibrated_sensor", channel] = {
                "sensor_token": channel,
                "translation": [1.5, 0.0, 1.5] if camera else [0.0, 0.0, 1.8],
                "rotation": CAMERA_ROTATION if camera else IDENTITY,
                "camera_intrinsic": [[800, 0, 800], [0, 800, 450], [0, 0, 1]] if camera else [],
            }
        for k in range(2):
            data = {}
            for channel in ("LIDAR_TOP", *CAMERAS):
                camera = channel != "LIDAR_TOP"
                token, t = f"{channel}-{k}", 0.5 * (k + 1) - (CAMERA_LEAD_S if camera else 0.0)
                data[channel] = token
                self.tables["sample_data", token] = {
                    "ego_pose_token": token, "calibrated_sensor_token": channel, "prev": "",
                    "filename": f"{token}.bin", "timestamp": t * 1e6, "is_key_frame": True,
                    "width": 1600 if camera else 0, "height": 900 if camera else 0,
                }
                self.tables["ego_pose", token] = {
                    "timestamp": t * 1e6, "translation": [SPEED * t, 0.0, 0.0], "rotation": IDENTITY,
                }
            self.tables["sample", f"s{k}"] = {
                "data": data, "next": "s1" if k == 0 else "", "anns": ["car", "barrier"],
            }
        for name, x, category in (("car", 25.0, "vehicle.car"), ("barrier", 35.0, "movable_object.barrier")):
            self.tables["sample_annotation", name] = {
                "instance_token": name, "category_name": category, "translation": [x, 0.0, 0.8],
                "size": [2.0, 1.0, 1.6], "rotation": IDENTITY, "num_lidar_pts": 60,
            }

    def get(self, table: str, token: str) -> dict:
        return self.tables[table, token]


class FakeMap:
    """One surveyed 5 m wide lane, one connector, one junction and one crosswalk."""

    def __init__(self, dataroot: str, map_name: str) -> None:
        self.map_name = map_name
        self.records = {
            "lane": {"lane": {"token": "lane", "polygon_token": "p-lane"}},
            "lane_connector": {"link": {"token": "link"}},
            "ped_crossing": {"zebra": {"token": "zebra", "polygon_token": "p-zebra"}},
            "road_segment": {
                "road": {"token": "road", "polygon_token": "p-lane", "is_intersection": False},
                "junction": {"token": "junction", "polygon_token": "p-junction", "is_intersection": True},
            },
            "drivable_area": {"area": {"token": "area", "polygon_tokens": ["p-area"]}},
        }
        self.shapes = {
            "p-lane": (_rect(0, 50, -2.5, 2.5), []),
            "p-zebra": (_rect(48, 50, -2.5, 2.5), []),
            "p-junction": (_rect(50, 60, -5, 5), []),
            "p-area": (_rect(0, 60, -5, 5), [_rect(20, 22, 3, 4)]),
        }

    def get(self, layer: str, token: str) -> dict:
        return self.records[layer][token]

    def get_records_in_patch(self, box, layers, mode):
        assert len(box) == 4 and mode == "intersect"
        return {layer: list(self.records[layer]) for layer in layers}

    def extract_polygon(self, token: str):
        def ring(xy):
            return types.SimpleNamespace(coords=xy)

        outer, holes = self.shapes[token]
        return types.SimpleNamespace(exterior=ring(outer), interiors=[ring(h) for h in holes])

    def discretize_lanes(self, tokens, resolution_meters):
        ends = {"lane": (0.0, 50.0), "link": (50.0, 60.0)}
        # The third value is a heading, not a height.
        return {t: [(x, 0.0, 3.0) for x in np.arange(ends[t][0], ends[t][1] + 0.5)] for t in tokens}


class FakeCloud:
    @staticmethod
    def from_file(path: str):
        """A barrier 1.6 m high across the lane, a car, the road and the ego bonnet."""
        t = 0.5 * (int(path.rsplit("-", 1)[1][0]) + 1)
        y, z = (a.ravel() for a in np.meshgrid(np.linspace(-1, 1, 12), np.linspace(0.5, 1.5, 8)))
        parts = [np.stack([np.full_like(y, x - SPEED * t), y, z], axis=1) for x in (34.6, 24.6)]
        ground = np.stack([np.linspace(5, 60, 400), np.tile([-2.0, 0.0, 2.0, 1.0], 100), np.zeros(400)], 1)
        bonnet = np.stack([np.linspace(2.0, 3.5, 50), np.zeros(50), np.full(50, 1.0)], axis=1)
        xyz = np.concatenate([*parts, ground, bonnet]) - [0.0, 0.0, 1.8]
        return types.SimpleNamespace(points=np.vstack([xyz.T, np.ones(len(xyz))]))


@pytest.fixture()
def dataroot(monkeypatch, tmp_path) -> str:
    from lcmf import readers

    names = ("nuscenes", "nuscenes.nuscenes", "nuscenes.map_expansion", "nuscenes.map_expansion.map_api",
             "nuscenes.utils", "nuscenes.utils.data_classes")
    modules = {name: types.ModuleType(name) for name in names}
    modules["nuscenes.nuscenes"].NuScenes = FakeNuScenes
    modules["nuscenes.map_expansion.map_api"].NuScenesMap = FakeMap
    modules["nuscenes.utils.data_classes"].LidarPointCloud = FakeCloud
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "v1.0-mini").mkdir()
    readers._nuscenes_reader.cache_clear()
    yield str(tmp_path)
    readers._nuscenes_reader.cache_clear()


def test_open_reader_picks_the_reader_from_the_directory(dataroot, tiny_dataset):
    assert type(open_reader(dataroot)).__name__ == "NuScenesLogReader"
    assert isinstance(open_reader(tiny_dataset), SynthLogReader)


def test_map_keeps_surveyed_outlines_and_only_real_junctions(dataroot):
    log_map = open_reader(dataroot).read_map("scene")
    lane, link = log_map.lanes
    assert lane.polygon is not None and np.isclose(lane.width, 5.0)
    assert link.polygon is None
    assert (lane.centerline[:, 2] == 0.0).all()
    assert [p.polygon_id for p in log_map.intersections] == ["junction"]
    outlines = dict(lane_polygons(load_map(log_map)))
    assert np.isclose(outlines["lane"][:, 1].max(), 2.5)
    assert np.isclose(outlines["link"][:, 1].max(), 1.75)


def test_drivable_area_keeps_its_holes(dataroot):
    (rings,) = open_reader(dataroot).drivable_area("scene")
    assert len(rings) == 2


def test_returns_from_the_recording_car_are_dropped(dataroot):
    reader = open_reader(dataroot)
    frame = reader.read_segment("scene").frames[0]
    assert len(reader.read_lidar(frame)) == 2 * 96 + 400


def test_camera_projection_uses_the_pose_at_exposure_time(dataroot):
    data = open_reader(dataroot).read_segment("scene")
    frame, calib = data.frames[1], data.calibrations["CAM_FRONT"]
    point = np.array([[20.0, 2.0, 1.5]])

    def depth(**kwargs) -> float:
        projector = make_camera_projector(
            data.tree, "CAM_FRONT", calib.intrinsics, (1600, 900), frame.timestamp, **kwargs
        )
        return float(projector.project(point)[1][0])

    early = depth(camera_timestamp=frame.sensors["CAM_FRONT"].timestamp)
    assert np.isclose(early - depth(), SPEED * CAMERA_LEAD_S, atol=1e-6)


def test_pipeline_runs_on_the_devkit_and_reports_the_barrier(dataroot):
    records = process_segment(f"{dataroot}/scene", FusionConfig())
    assert len(records) == 2 * len(CAMERAS)
    assert {r["discrepancy_type"] for r in records} == {"construction_obstacle"}


def test_annotated_barriers_stay_in_the_evidence():
    car = types.SimpleNamespace(center=[10, 0, 1], size=[2, 4, 2], yaw=0.0, category="vehicle.car")
    barrier = types.SimpleNamespace(
        center=[20, 0, 1], size=[2, 1, 1], yaw=0.0, category="movable_object.barrier"
    )
    moving = moving_object_boxes([car, barrier], FusionConfig())
    mask = exclude_annotated_mask(np.array([[10.0, 0, 1], [20.0, 0, 1]]), moving)
    assert mask.tolist() == [True, False]


def test_polygon_distance_ignores_the_z_column():
    square = np.array([[4.0, 0, 0], [8, 0, 0], [8, 4, 0], [4, 4, 0]])
    assert polygon_distance(np.array([6.0, 2.0]), square) == 0.0
    assert np.isclose(polygon_distance(np.array([0.0, 2.0]), square), 4.0)


def test_lane_distance_is_measured_to_the_segment_not_the_vertex():
    lane = np.array([[0.0, 0, 0], [10, 0, 0], [20, 5, 0]])
    points = np.random.default_rng(0).uniform(-5, 25, (200, 2))
    exact = np.array([point_to_polyline(np.r_[p, 0.0], lane)[0] for p in points])
    got = min_distance_to_lanes(points, [lane], gate=6.0)
    near = exact <= 6.0
    assert np.allclose(got[near], exact[near])
    assert (got[~near] > 6.0).all()
