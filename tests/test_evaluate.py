"""Tests for :mod:`lcmf.evaluate`.

The module is exercised from a real (tiny) run: a Parquet dataset is built from
the generated fixture and the metrics are computed from it, so the tests check
the same code path ``scripts/run_evaluation.py`` uses.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from lcmf.config import FusionConfig
from lcmf.evaluate import (
    _iou,
    confusion_matrix,
    discrepancy_evaluation,
    discrepancy_pr_curve,
    frame_scores_from_parquet,
    load_ground_truth,
    preprocessing_effect,
    projection_iou_from_parquet,
    static_structure_thickness,
    throughput_table,
    write_pr_curve_png,
)
from lcmf.pipeline import process_segment, write_parquet


@pytest.fixture(scope="module")
def eval_dataset(tmp_path_factory, tiny_dataset):
    out = str(tmp_path_factory.mktemp("lcmf_eval_dataset"))
    cfg = FusionConfig()
    records = []
    for seg in ("seg_0000", "seg_0001", "seg_0002"):
        records.extend(process_segment(os.path.join(tiny_dataset, seg), cfg))
    write_parquet(records, out, cfg)
    return tiny_dataset, out


# ---------------------------------------------------------------------------
# IoU plumbing
# ---------------------------------------------------------------------------
def test_iou_hand_computed():
    assert np.isclose(_iou([0, 0, 9, 9], [0, 0, 9, 9]), 1.0)
    assert _iou([0, 0, 9, 9], [50, 50, 60, 60]) == 0.0
    # 50 px intersection over 150 px union.
    assert np.isclose(_iou([0, 0, 9, 9], [5, 0, 14, 9]), 50.0 / 150.0)


def test_projection_iou_reports_the_expected_fields(eval_dataset):
    _raw, out = eval_dataset
    result = projection_iou_from_parquet(out, "CAM_FRONT")
    for key in (
        "num_objects",
        "mean_iou",
        "median_iou",
        "p10_iou",
        "p90_iou",
        "fraction_iou_gt_0_5",
        "fraction_iou_gt_0_7",
        "per_category",
    ):
        assert key in result
    assert 0.0 <= result["mean_iou"] <= 1.0
    assert 0.0 <= result["fraction_iou_gt_0_5"] <= 1.0
    for cat, vals in result["per_category"].items():
        assert vals["num_objects"] > 0
        assert 0.0 <= vals["mean_iou"] <= 1.0
        assert cat


# ---------------------------------------------------------------------------
# Discrepancy evaluation
# ---------------------------------------------------------------------------
def test_confusion_matrix_counts_hand_computed_case():
    predicted = np.array([True, True, False, False])
    actual = np.array([True, False, True, False])
    assert confusion_matrix(predicted, actual) == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}


def test_pr_curve_is_monotone_in_recall_and_spans_the_thresholds():
    scores = {("s", 0): 0.9, ("s", 1): 0.8, ("s", 2): 0.2, ("s", 3): 0.1}
    truth = {("s", 0): ["missing_lane"], ("s", 1): ["missing_lane"], ("s", 2): [], ("s", 3): []}
    curve = discrepancy_pr_curve(scores, truth, num_thresholds=11)
    assert len(curve) == 11
    assert curve[0]["threshold"] == 0.0
    recalls = [r["recall"] for r in curve]
    assert recalls == sorted(recalls, reverse=True)
    # At t = 0.5 the two positives are still detected and there are no false ones.
    op = next(r for r in curve if abs(r["threshold"] - 0.5) < 1e-9)
    assert op["precision"] == 1.0 and op["recall"] == 1.0


def test_pr_curve_handles_empty_input():
    assert discrepancy_pr_curve({}, {}) == []


def test_load_ground_truth_reads_the_injected_labels(eval_dataset):
    raw, _out = eval_dataset
    truth = load_ground_truth(raw)
    assert len(truth) == 12  # 3 segments x 4 frames
    assert all(isinstance(v, list) for v in truth.values())


def test_frame_scores_are_unique_per_frame(eval_dataset):
    _raw, out = eval_dataset
    scores = frame_scores_from_parquet(out)
    assert len(scores) == 12
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_discrepancy_evaluation_produces_a_full_report(eval_dataset):
    raw, out = eval_dataset
    result = discrepancy_evaluation(out, raw, num_thresholds=8, operating_threshold=0.5)
    assert result["num_frames"] == 12
    assert result["num_positive_frames"] + result["num_negative_frames"] == 12
    assert len(result["pr_curve"]) == 8
    assert set(result["confusion_matrix"]) == {"tp", "fp", "fn", "tn"}
    op = result["operating_point"]
    assert 0.0 <= op["precision"] <= 1.0
    assert 0.0 <= op["recall"] <= 1.0
    assert result["best_f1_point"]["f1"] >= op["f1"] - 1e-12
    assert isinstance(result["per_type_recall"], dict)


def test_discrepancy_evaluation_survives_an_empty_dataset(tmp_path):
    empty_raw = tmp_path / "raw"
    empty_raw.mkdir()
    result = discrepancy_evaluation(str(empty_raw), str(empty_raw))
    assert result["num_frames"] == 0
    assert result["operating_point"] is None


def test_write_pr_curve_png_creates_a_file(tmp_path):
    scores = {("s", i): 1.0 - i / 10.0 for i in range(10)}
    truth = {("s", i): (["missing_lane"] if i < 5 else []) for i in range(10)}
    curve = discrepancy_pr_curve(scores, truth, num_thresholds=10)
    path = str(tmp_path / "pr.png")
    write_pr_curve_png(curve, path, operating=curve[5])
    assert os.path.getsize(path) > 1000


def test_write_pr_curve_rejects_empty_input(tmp_path):
    with pytest.raises(ValueError):
        write_pr_curve_png([], str(tmp_path / "x.png"))


# ---------------------------------------------------------------------------
# Preprocessing metrics
# ---------------------------------------------------------------------------
def test_static_structure_thickness_is_nan_for_a_tiny_cloud():
    pts = np.zeros((10, 3))
    assert np.isnan(static_structure_thickness(pts, []))


def test_static_structure_thickness_is_small_for_a_tight_cluster():
    rng = np.random.default_rng(0)
    cluster = rng.normal(0.0, 0.02, size=(400, 3)) + np.array([15.0, 3.0, 1.0])
    thickness = static_structure_thickness(cluster, [])
    assert thickness < 0.1


def test_static_structure_thickness_ignores_ground_and_annotated_points():
    from lcmf.fusion import BoxEgo

    rng = np.random.default_rng(1)
    ground = np.stack(
        [rng.uniform(-20, 20, 500), rng.uniform(-20, 20, 500), np.full(500, -1.84)], axis=1
    )
    wall = np.stack(
        [rng.uniform(4, 6, 400), np.full(400, 9.0), rng.uniform(0.5, 5.0, 400)], axis=1
    )
    box = BoxEgo(center=np.array([5.0, 9.0, 1.0]), size=np.array([2.0, 4.0, 2.0]), yaw=0.0)
    pts = np.vstack([ground, wall])
    # The wall is tight in y (sigma 0.0) so the thickness is dominated by the
    # horizontal extent within a cell, not by a mixture with the ground.
    thickness = static_structure_thickness(pts, [box], cell=3.0)
    assert np.isfinite(thickness)
    ground_only = static_structure_thickness(ground, [], cell=3.0)
    assert np.isnan(ground_only)


def test_preprocessing_effect_reports_real_numbers(tiny_dataset):
    result = preprocessing_effect(tiny_dataset, num_segments=1, frames_per_segment=2)
    assert result["sample_segments"] == 1
    assert result["sample_frames"] == 2
    assert result["voxel_input_points"] > result["voxel_output_points"] > 0
    assert result["voxel_compression_ratio"] > 1.0
    assert 0.0 < result["voxel_retained_fraction"] < 1.0
    assert np.isfinite(result["static_thickness_before_m"])
    assert np.isfinite(result["static_thickness_after_m"])
    assert np.isfinite(result["static_thickness_change_fraction"])
    assert result["static_points_sampled"] > 0
    assert 0.0 < result["motion_correction_mean_m"] <= result["motion_correction_max_m"]
    assert result["motion_correction_p95_m"] <= result["motion_correction_max_m"]


# ---------------------------------------------------------------------------
# Throughput table
# ---------------------------------------------------------------------------
def _write_stats(path: str, backend: str, workers: int, wall: float) -> None:
    payload = {
        "stats": {
            "backend": backend,
            "workers": workers,
            "segments_processed": 40,
            "frames": 800,
            "records": 2400,
            "total_lidar_points": 11_000_000,
            "wall_time_s": wall,
            "frames_per_s": 800 / wall,
            "records_per_s": 2400 / wall,
            "points_per_s": 11_000_000 / wall,
            "peak_rss_mb": 500.0,
            "children_peak_rss_mb": 900.0,
            "parquet_files": 120,
            "output_bytes": 2_800_000,
        },
        "failures": [],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def test_throughput_table_computes_the_speedup(tmp_path):
    serial = tmp_path / "serial.json"
    parallel = tmp_path / "parallel.json"
    _write_stats(str(serial), "serial", 1, 200.0)
    _write_stats(str(parallel), "process", 8, 50.0)
    result = throughput_table([str(serial), str(parallel)])
    assert len(result["runs"]) == 2
    assert np.isclose(result["speedup_parallel_over_serial"], 4.0)
    assert np.isclose(result["parallel_efficiency"], 0.5)
    assert "same 40-segment" in result["speedup_note"]


def test_throughput_table_reports_storage_when_directories_exist(tmp_path, eval_dataset):
    _raw, out = eval_dataset
    serial = tmp_path / "serial.json"
    _write_stats(str(serial), "serial", 1, 200.0)
    result = throughput_table([str(serial)], out_dir=out, raw_dir=_raw)
    assert result["parquet_size_bytes"] > 0
    assert result["raw_size_bytes"] > 0
    assert 0.0 < result["parquet_vs_raw_ratio"] < 1.0


def test_throughput_table_ignores_missing_files(tmp_path):
    result = throughput_table([str(tmp_path / "nope.json")])
    assert result["runs"] == []
    assert result["speedup_parallel_over_serial"] is None
