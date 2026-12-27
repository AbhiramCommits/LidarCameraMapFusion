"""Unit tests for :mod:`lcmf.mapping` and :mod:`lcmf.records`."""

from __future__ import annotations

import numpy as np
import pytest

from lcmf.config import FusionConfig
from lcmf.mapping import (
    MapArrays,
    cluster_mask,
    crop_map_to_radius,
    detect_map_discrepancies,
    frame_map_context,
    height_above_road,
    in_drivable_area,
    lane_polygons,
    nearest_lane,
    point_to_polyline,
    points_in_polygon,
    polygon_distance,
    summarize_discrepancies,
    transform_map_to_ego,
)
from lcmf.records import (
    RECORD_SCHEMA,
    RECORD_SCHEMA_VERSION,
    build_record,
    records_to_table,
    validate_record,
)


# ---------------------------------------------------------------------------
# Synthetic map helpers
# ---------------------------------------------------------------------------
def straight_lane_map(offset: float = 0.0, width: float = 3.5, length: float = 60.0) -> MapArrays:
    """A single lane running along +x, shifted ``offset`` metres in y."""
    s = np.linspace(-length, length, int(length) + 1)
    centre = np.stack([s, np.full_like(s, offset), np.zeros_like(s)], axis=1)
    return MapArrays(
        segment_id="test",
        lane_ids=["lane_x"],
        lanes=[centre],
        lane_offsets=[offset],
        lane_width=width,
    )


def three_lane_map() -> MapArrays:
    s = np.linspace(-60.0, 60.0, 121)
    lanes = []
    for off in (-3.5, 0.0, 3.5):
        lanes.append(np.stack([s, np.full_like(s, off), np.zeros_like(s)], axis=1))
    return MapArrays(
        segment_id="test",
        lane_ids=["lane_0", "lane_1", "lane_2"],
        lanes=lanes,
        lane_offsets=[-3.5, 0.0, 3.5],
        lane_width=3.5,
    )


# ---------------------------------------------------------------------------
# Lane association
# ---------------------------------------------------------------------------
def test_nearest_lane_recovers_known_lane_with_zero_offset():
    """Points sampled on a centreline must report that lane and zero offset."""
    m = straight_lane_map(offset=0.0)
    for x in (0.0, 5.0, 12.5, -20.0):
        match = nearest_lane(np.array([x, 0.0, 0.0]), m)
        assert match.lane_id == "lane_x"
        assert abs(match.lateral_offset) < 1e-9
        assert abs(match.heading_error) < 1e-9


def test_nearest_lane_lateral_offset_matches_analytic_value():
    m = straight_lane_map(offset=0.0)
    # Driving direction is +x, so the left normal is +y: a point at y = +2 is
    # 2 m to the left of the lane.
    match = nearest_lane(np.array([5.0, 2.0, 0.0]), m)
    assert np.isclose(match.lateral_offset, 2.0, atol=1e-9)
    match_left = nearest_lane(np.array([5.0, -3.25, 0.0]), m)
    assert np.isclose(match_left.lateral_offset, -3.25, atol=1e-9)


def test_nearest_lane_heading_error_matches_lane_direction():
    s = np.linspace(-50.0, 50.0, 101)
    lane = np.stack([np.zeros_like(s), s, np.zeros_like(s)], axis=1)  # along +y
    m = MapArrays("t", ["l"], [lane], [0.0], 3.5)
    match = nearest_lane(np.array([2.0, 5.0, 0.0]), m)
    # Lane tangent is +y => heading error pi/2; the point is to the left of a
    # +y direction, which is -x, so the lateral offset is negative.
    assert np.isclose(match.heading_error, np.pi / 2.0, atol=1e-9)
    assert np.isclose(match.lateral_offset, -2.0, atol=1e-9)


def test_nearest_lane_picks_the_closest_of_several_lanes():
    m = three_lane_map()
    match = nearest_lane(np.array([4.0, 2.9, 0.0]), m)
    assert match.lane_id == "lane_2"
    assert np.isclose(match.lateral_offset, -0.6, atol=1e-9)


def test_point_to_polyline_clamps_to_segment_ends():
    poly = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    dist, closest, tangent, idx = point_to_polyline(np.array([-4.0, 2.0, 0.0]), poly)
    assert np.isclose(dist, np.hypot(4.0, 2.0))
    np.testing.assert_allclose(closest[:2], [0.0, 0.0])
    np.testing.assert_allclose(tangent[:2], [1.0, 0.0])
    assert idx == 0


def test_nearest_lane_raises_without_lanes():
    with pytest.raises(ValueError):
        nearest_lane(np.zeros(3), MapArrays("t"))


# ---------------------------------------------------------------------------
# Map transforms / cropping
# ---------------------------------------------------------------------------
def test_transform_map_to_ego_moves_geometry_by_the_inverse_ego_pose():
    import math

    from lcmf.geometry import TransformTree, make_transform

    tree = TransformTree()
    heading = math.pi / 2.0
    tree.add_timed_transform(
        "global",
        "ego",
        [0.0],
        [make_transform([10.0, 0.0, 0.0], [math.cos(heading / 2), 0, 0, math.sin(heading / 2)])],
    )
    m = straight_lane_map(offset=0.0, length=10.0)
    ego_map = transform_map_to_ego(m, tree, 0.0)
    # The ego sits at (10, 0) facing +y, so the lane's point at (0, 0) is now
    # 10 m *behind* the ego, i.e. at ego x = ... rotate (0-10, 0) by -90 deg.
    origin_pt = ego_map.lanes[0][np.argmin(np.abs(m.lanes[0][:, 0] - 0.0))]
    np.testing.assert_allclose(origin_pt[:2], [0.0, 10.0], atol=1e-9)


def test_crop_map_to_radius_keeps_near_geometry_only():
    near = straight_lane_map(offset=0.0, length=10.0)
    far_lane = straight_lane_map(offset=0.0, length=10.0).lanes[0] + np.array([200.0, 0.0, 0.0])
    mixed = MapArrays(
        "t", ["near", "far"], [near.lanes[0], far_lane], [0.0, 0.0], 3.5,
        crosswalk_ids=["cw_near", "cw_far"],
        crosswalks=[
            np.array([[1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 2.0, 0.0]]),
            np.array([[300.0, 1.0, 0.0], [301.0, 1.0, 0.0], [301.0, 2.0, 0.0]]),
        ],
    )
    cropped = crop_map_to_radius(mixed, 50.0)
    assert cropped.lane_ids == ["near"]
    assert cropped.crosswalk_ids == ["cw_near"]


def test_lane_polygons_buffer_the_centreline_by_half_the_width():
    m = straight_lane_map(offset=0.0, width=4.0)
    polys = lane_polygons(m)
    assert len(polys) == 1
    poly = polys[0][1]
    assert np.isclose(poly[:, 1].min(), -2.0, atol=1e-6)
    assert np.isclose(poly[:, 1].max(), 2.0, atol=1e-6)


def test_points_in_polygon_square():
    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    pts = np.array([[2.0, 2.0], [5.0, 2.0], [-1.0, -1.0], [0.0001, 3.9999]])
    assert points_in_polygon(pts, square).tolist() == [True, False, False, True]


def test_polygon_distance_is_zero_inside():
    square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    assert polygon_distance(np.array([2.0, 2.0]), square) == 0.0
    assert np.isclose(polygon_distance(np.array([6.0, 2.0]), square), 2.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Frame map context
# ---------------------------------------------------------------------------
def test_frame_map_context_reports_lane_offset_and_zone_flags():
    from lcmf.geometry import TransformTree, make_transform
    from lcmf.readers.base import EgoPose, Frame

    tree = TransformTree()
    tree.add_timed_transform("global", "ego", [0.0], [make_transform([0.0, 0.0, 0.0], [1, 0, 0, 0])])
    m = three_lane_map()
    m = m.copy_with(
        crosswalk_ids=["cw"],
        crosswalks=[np.array([[0.0, -5.0, 0.0], [4.0, -5.0, 0.0], [4.0, 5.0, 0.0], [0.0, 5.0, 0.0]])],
        intersection_ids=["it"],
        intersections=[np.array([[30.0, -9.0, 0.0], [48.0, -9.0, 0.0], [48.0, 9.0, 0.0], [30.0, 9.0, 0.0]])],
    )
    frame = Frame(
        segment_id="t",
        frame_index=0,
        timestamp=0.0,
        ego_pose=EgoPose(0.0, np.zeros(3), np.array([1.0, 0, 0, 0])),
        sensors={},
    )
    ctx = frame_map_context(frame, tree, m)
    assert ctx["ego_lane_id"] == "lane_1"
    assert abs(ctx["lateral_offset_m"]) < 1e-9
    assert ctx["in_crosswalk_zone"] is True
    assert np.isclose(ctx["distance_to_intersection_m"], 30.0, atol=1e-6)
    assert ctx["num_lanes_in_radius"] == 3


# ---------------------------------------------------------------------------
# Discrepancy detection
# ---------------------------------------------------------------------------
def _ground_and_obstacle_points(
    obstacle: np.ndarray, n_obstacle: int = 120, n_ground: int = 4000, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ground = np.stack(
        [rng.uniform(-40, 40, n_ground), rng.uniform(-15, 15, n_ground), np.zeros(n_ground)],
        axis=1,
    )
    jitter = rng.normal(0.0, 0.25, size=(n_obstacle, 3))
    body = obstacle[None, :] + jitter
    body[:, 2] = np.clip(body[:, 2], 0.3, 2.5)
    return np.vstack([ground, body])


def test_detect_flags_construction_obstacle_inside_a_lane():
    m = straight_lane_map(offset=0.0)
    pts = _ground_and_obstacle_points(np.array([12.0, 0.5, 1.2]))
    cfg = FusionConfig()
    records = detect_map_discrepancies(pts, m, cfg)
    flagged, score, dtype = summarize_discrepancies(records, cfg)
    assert flagged is True
    assert dtype == "construction_obstacle"
    assert score > cfg.discrepancy_threshold


def test_detect_does_not_flag_a_clean_frame():
    m = straight_lane_map(offset=0.0)
    pts = _ground_and_obstacle_points(np.array([12.0, 30.0, 1.2]), n_obstacle=0)
    cfg = FusionConfig()
    records = detect_map_discrepancies(pts, m, cfg)
    flagged, score, _dtype = summarize_discrepancies(records, cfg)
    assert flagged is False
    assert score <= cfg.discrepancy_threshold


def test_detect_ignores_points_inside_annotated_boxes():
    from lcmf.fusion import BoxEgo

    m = straight_lane_map(offset=0.0)
    pts = _ground_and_obstacle_points(np.array([12.0, 0.5, 1.2]))
    cfg = FusionConfig()
    cfg.extra["exclude_boxes"] = [
        BoxEgo(center=np.array([12.0, 0.5, 1.2]), size=np.array([6.0, 12.0, 4.0]), yaw=0.0)
    ]
    records = detect_map_discrepancies(pts, m, cfg)
    flagged, _score, _dtype = summarize_discrepancies(records, cfg)
    assert flagged is False


def test_detect_flags_missing_lane_when_structure_appears_in_the_corridor():
    """A long barrier just outside the lane, inside the corridor, is evidence of a stale map."""
    m = straight_lane_map(offset=0.0, width=3.5)
    rng = np.random.default_rng(3)
    n = 400
    barrier = np.stack(
        [
            rng.uniform(-10, 20, n),
            np.full(n, 4.0),
            rng.uniform(0.4, 1.2, n),
        ],
        axis=1,
    )
    ground = np.stack(
        [rng.uniform(-40, 40, 2000), rng.uniform(-15, 15, 2000), np.zeros(2000)], axis=1
    )
    pts = np.vstack([ground, barrier])
    cfg = FusionConfig()
    records = detect_map_discrepancies(pts, m, cfg)
    types = {r["type"] for r in records if r["score"] > cfg.discrepancy_threshold}
    assert "missing_lane" in types


def _road(rise: float = 0.0, seed: int = 0, n: int = 20000) -> np.ndarray:
    """A road in the ego frame that climbs by ``rise`` metres per metre driven."""
    rng = np.random.default_rng(seed)
    xy = np.stack([rng.uniform(-40, 40, n), rng.uniform(-15, 15, n)], axis=1)
    return np.column_stack([xy, rise * np.abs(xy[:, 0])])


def _block(low, high, n: int = 300) -> np.ndarray:
    return np.random.default_rng(5).uniform(low, high, size=(n, 3))


def _types(pts: np.ndarray, m: MapArrays) -> set[str]:
    cfg = FusionConfig()
    records = detect_map_discrepancies(pts, m, cfg)
    return {r["type"] for r in records if r["score"] > cfg.discrepancy_threshold}


def test_height_follows_a_climbing_road():
    pts = _road(rise=0.08)
    assert pts[:, 2].max() > 3.0
    assert height_above_road(pts).max() < 0.4


def test_height_of_an_obstacle_that_hides_the_road_below_it():
    road = _road()
    hidden = (np.abs(road[:, 0] - 12.0) < 1.5) & (np.abs(road[:, 1]) < 1.5)
    block = _block([11.0, -1.0, 0.5], [13.0, 1.0, 1.5])
    height = height_above_road(np.vstack([road[~hidden], block]))
    assert height[-len(block) :].max() > 1.0


def test_reflections_below_the_road_do_not_lift_it():
    ghosts = _block([10.2, 0.2, -3.4], [11.8, 1.8, -2.8], n=30)
    road = _road()
    height = height_above_road(np.vstack([road, ghosts]))
    assert height[: len(road)].max() < 0.1


def test_a_climbing_road_is_not_an_obstacle():
    assert _types(_road(rise=0.08), straight_lane_map()) == set()


def test_tree_canopy_over_a_lane_is_not_an_obstacle():
    canopy = _block([8.0, -2.0, 3.0], [16.0, 2.0, 6.0])
    assert _types(np.vstack([_road(), canopy]), straight_lane_map()) == set()


def test_an_obstacle_on_a_climbing_road_is_found():
    block = _block([18.0, -1.0, 0.0], [20.0, 1.0, 1.2]) + [0.0, 0.0, 0.08 * 19.0]
    assert _types(np.vstack([_road(rise=0.08), block]), straight_lane_map()) == {
        "construction_obstacle"
    }


def test_a_railing_beside_the_drivable_area_is_not_an_obstacle():
    railing = _block([5.0, 1.4, 0.2], [15.0, 1.6, 1.2])
    pts = np.vstack([_road(), railing])
    ring = np.array([[-60.0, -4.0, 0.0], [60.0, -4.0, 0.0], [60.0, 1.0, 0.0], [-60.0, 1.0, 0.0]])
    assert _types(pts, straight_lane_map()) == {"construction_obstacle"}
    assert _types(pts, straight_lane_map().copy_with(drivable_areas=[[ring]])) == set()


def test_missing_lane_needs_structure_inside_the_drivable_area():
    wall = _block([5.0, 3.9, 0.2], [15.0, 4.1, 1.5])
    pts = np.vstack([_road(), wall])

    def road_map(half_width: float) -> MapArrays:
        x, y = 60.0, half_width
        ring = np.array([[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0]])
        return straight_lane_map().copy_with(drivable_areas=[[ring]])

    assert _types(pts, road_map(8.0)) == {"missing_lane"}
    assert _types(pts, road_map(3.0)) == set(), "beside the road"
    assert _types(pts, road_map(4.2)) == set(), "on the edge of the road"


def test_in_drivable_area_leaves_out_holes():
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    hole = ring * 0.2 + 4.0
    inside = in_drivable_area(np.array([[2.0, 2.0], [5.0, 5.0], [12.0, 5.0]]), [[ring, hole]])
    assert inside.tolist() == [True, False, False]


def test_detect_flags_geometry_mismatch_after_k_consecutive_frames():
    m = straight_lane_map(offset=0.0)
    pts = _ground_and_obstacle_points(np.array([12.0, 30.0, 1.2]), n_obstacle=0)
    cfg = FusionConfig()
    cfg.extra["lateral_offset"] = 1.6
    cfg.extra["history"] = [1.5, 1.55]
    records = detect_map_discrepancies(pts, m, cfg)
    flagged, _score, dtype = summarize_discrepancies(records, cfg)
    assert flagged is True
    assert dtype == "geometry_mismatch"


def test_geometry_mismatch_not_flagged_before_k_consecutive_frames():
    m = straight_lane_map(offset=0.0)
    pts = _ground_and_obstacle_points(np.array([12.0, 30.0, 1.2]), n_obstacle=0)
    cfg = FusionConfig()
    cfg.extra["lateral_offset"] = 1.6
    cfg.extra["history"] = [0.1, 0.2]  # only one violating frame so far
    records = detect_map_discrepancies(pts, m, cfg)
    flagged, _score, _dtype = summarize_discrepancies(records, cfg)
    assert flagged is False


def test_summarize_discrepancies_picks_the_highest_scoring_rule():
    records = [
        {"type": "a", "score": 0.4, "details": {}},
        {"type": "b", "score": 0.9, "details": {}},
    ]
    flagged, score, dtype = summarize_discrepancies(records, FusionConfig())
    assert flagged and dtype == "b" and np.isclose(score, 0.9)


def test_summarize_discrepancies_handles_empty_records():
    assert summarize_discrepancies([], FusionConfig()) == (False, 0.0, "none")


def test_detect_handles_empty_point_cloud():
    assert detect_map_discrepancies(np.zeros((0, 5)), straight_lane_map(), FusionConfig()) == []


def test_cluster_mask_splits_distant_blobs():
    pts = np.array([[0.0, 0.0], [0.5, 0.2], [30.0, 30.0], [30.4, 30.1]])
    clusters = cluster_mask(pts, cell=2.0)
    assert len(clusters) == 2
    assert sorted(len(c) for c in clusters) == [2, 2]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
def _example_record() -> dict:

    return build_record(
        segment_id="seg_0000",
        frame_index=3,
        timestamp=1500000000.3,
        camera="CAM_FRONT",
        stage_counts={
            "num_points_raw": 1000,
            "num_points_voxel": 400,
            "num_points_motion_compensated": 400,
            "num_points_non_ground": 120,
            "num_points_in_frustum": 50,
            "num_points_associated": 12,
        },
        projection_transform=np.eye(4).reshape(-1),
        objects=[
            {
                "track_id": "t0",
                "category": "vehicle.car",
                "num_lidar_points": 42,
                "range_m": 17.5,
                "mean_depth": 17.2,
                "nearest_point_range_m": 15.1,
                "visible": True,
                "bbox2d": [100.0, 200.0, 300.0, 400.0],
                "num_points_in_frustum": 30,
                "occlusion_ratio": 0.8,
                "center_ego": [17.5, 0.5, 0.9],
                "size": [1.9, 4.6, 1.7],
                "yaw": 0.1,
            }
        ],
        map_context={
            "ego_lane_id": "lane_1",
            "lateral_offset_m": 0.12,
            "heading_error_rad": 0.01,
            "distance_to_intersection_m": 42.0,
            "in_crosswalk_zone": False,
            "num_lanes_in_radius": 3,
        },
        discrepancy_flag=True,
        discrepancy_score=0.83,
        discrepancy_type="construction_obstacle",
        overlay_path=None,
        segment_bucket=7,
        image_size=(1600, 900),
    )


def test_record_passes_schema_validation():
    record = _example_record()
    table = validate_record(record)
    assert table.schema.names == RECORD_SCHEMA.names
    assert record["schema_version"] == RECORD_SCHEMA_VERSION
    assert table.num_rows == 1
    assert table.column("objects")[0].as_py()[0]["track_id"] == "t0"
    assert table.column("num_objects")[0].as_py() == 1
    assert table.column("num_objects_visible")[0].as_py() == 1


def test_record_schema_round_trips_through_arrow():
    import pyarrow as pa

    record = _example_record()
    table = records_to_table([record, record])
    assert table.num_rows == 2
    # Serialise through the streaming IPC format to prove the nested struct and
    # the fixed-size lists survive a real round trip.
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    back = pa.ipc.open_stream(sink.getvalue()).read_all()
    assert back.schema.names == RECORD_SCHEMA.names
    assert back.num_rows == 2
    np.testing.assert_allclose(back.column("projection_transform")[0].as_py(), np.eye(4).reshape(-1))


def test_record_validation_rejects_missing_field():
    record = _example_record()
    del record["camera"]
    with pytest.raises(ValueError, match="missing"):
        validate_record(record)


def test_record_validation_rejects_unknown_field():
    record = _example_record()
    record["surprise"] = 1
    with pytest.raises(ValueError, match="not in the schema"):
        validate_record(record)


def test_record_validation_rejects_wrong_projection_transform_length():
    with pytest.raises(ValueError, match="projection_transform"):
        build_record(
            segment_id="s",
            frame_index=0,
            timestamp=0.0,
            camera="c",
            stage_counts={},
            projection_transform=np.eye(3),
            objects=[],
        )


def test_records_to_table_handles_empty_input():
    table = records_to_table([])
    assert table.num_rows == 0
    assert table.schema.names == RECORD_SCHEMA.names
