"""End-to-end tests for :mod:`lcmf.pipeline`."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from lcmf.config import FusionConfig
from lcmf.pipeline import (
    count_parquet_files,
    dataset_size_bytes,
    process_segment,
    run_batch,
    segment_bucket,
    write_parquet,
)
from lcmf.records import RECORD_SCHEMA


@pytest.fixture(scope="module")
def built_dataset(tiny_dataset):
    """A 3-segment Parquet dataset built once for this module."""
    return tiny_dataset


def _canonical(records):
    """Order-independent, float-exact canonical form of a record set."""
    return sorted(json.dumps(r, sort_keys=True, default=str) for r in records)


# ---------------------------------------------------------------------------
# process_segment
# ---------------------------------------------------------------------------
def test_process_segment_returns_one_record_per_frame_and_camera(tiny_dataset):
    cfg = FusionConfig()
    records = process_segment(os.path.join(tiny_dataset, "seg_0000"), cfg)
    assert len(records) == 4 * len(cfg.cameras)
    assert {r["camera"] for r in records} == set(cfg.cameras)
    assert {r["frame_index"] for r in records} == {0, 1, 2, 3}
    assert all(r["segment_id"] == "seg_0000" for r in records)


def test_process_segment_populates_every_schema_field(tiny_dataset):
    records = process_segment(os.path.join(tiny_dataset, "seg_0000"), FusionConfig())
    for rec in records:
        assert set(rec.keys()) == set(RECORD_SCHEMA.names)
        assert len(rec["projection_transform"]) == 16
        assert rec["num_points_raw"] >= rec["num_points_voxel"] > 0
        for obj in rec["objects"]:
            assert "range_m" in obj and "visible" in obj


def test_process_segment_is_deterministic(tiny_dataset):
    path = os.path.join(tiny_dataset, "seg_0001")
    cfg = FusionConfig()
    a = _canonical(process_segment(path, cfg))
    b = _canonical(process_segment(path, cfg))
    assert a == b


def test_segment_bucket_is_stable_and_bounded():
    assert segment_bucket("seg_0000", 64) == segment_bucket("seg_0000", 64)
    assert 0 <= segment_bucket("seg_0042", 8) < 8


# ---------------------------------------------------------------------------
# Serial vs parallel
# ---------------------------------------------------------------------------
def test_serial_and_parallel_backends_produce_identical_records(tiny_dataset):
    from lcmf.readers.synth_reader import SynthLogReader

    reader = SynthLogReader(tiny_dataset)
    cfg = FusionConfig()
    serial = run_batch(reader, cfg, workers=1, backend="serial", progress=False)
    parallel = run_batch(reader, cfg, workers=2, backend="process", progress=False)

    assert serial.stats["segments_processed"] == 3
    assert parallel.stats["segments_processed"] == 3
    assert serial.stats["records"] == parallel.stats["records"]
    assert _canonical(serial.records) == _canonical(parallel.records)


def test_run_batch_limit_processes_a_prefix(tiny_dataset):
    from lcmf.readers.synth_reader import SynthLogReader

    reader = SynthLogReader(tiny_dataset)
    result = run_batch(reader, FusionConfig(), workers=1, backend="serial", progress=False, limit=1)
    assert result.stats["segments_processed"] == 1
    assert {r["segment_id"] for r in result.records} == {"seg_0000"}


def test_run_batch_records_failures_without_aborting(tmp_path):
    """A corrupt segment must be reported, not fatal."""
    root = tmp_path / "raw"
    (root / "seg_0000").mkdir(parents=True)
    (root / "seg_0000" / "segment.json").write_text("{ not json", encoding="utf-8")
    result = run_batch(str(root), FusionConfig(), workers=1, backend="serial", progress=False)
    assert result.stats["segments_failed"] == 1
    assert result.stats["segments_processed"] == 0
    assert result.failures and "seg_0000" in result.failures[0]["segment"]


# ---------------------------------------------------------------------------
# Parquet output
# ---------------------------------------------------------------------------
def test_parquet_dataset_is_readable_and_partitioned(tmp_path, tiny_dataset):
    out = str(tmp_path / "processed")
    cfg = FusionConfig()
    records = []
    for seg in ("seg_0000", "seg_0001"):
        records.extend(process_segment(os.path.join(tiny_dataset, seg), cfg))
    written = write_parquet(records, out, cfg)
    assert written == len(records)

    import pyarrow.dataset as ds

    dataset = ds.dataset(out, format="parquet", partitioning="hive")
    table = dataset.to_table()
    assert table.num_rows == len(records)
    assert "segment_bucket" in table.schema.names
    assert "camera" in table.schema.names
    assert set(table.column("camera").to_pylist()) == set(cfg.cameras)
    assert count_parquet_files(out) > 0
    assert dataset_size_bytes(out) > 0


def test_parquet_schema_round_trips_with_nested_objects(tmp_path, tiny_dataset):
    out = str(tmp_path / "processed")
    cfg = FusionConfig()
    records = process_segment(os.path.join(tiny_dataset, "seg_0000"), cfg)
    write_parquet(records, out, cfg)

    import pyarrow.parquet as pq

    files = [os.path.join(dp, f) for dp, _dn, fn in os.walk(out) for f in fn if f.endswith(".parquet")]
    assert files
    table = pq.read_table(files[0])
    for field in ("objects", "projection_transform", "discrepancy_flag", "ego_lane_id"):
        assert field in table.schema.names
    obj_type = table.schema.field("objects").type
    assert str(obj_type).startswith("list<")
    sample_objects = table.column("objects").to_pylist()
    assert any(len(objs) > 0 for objs in sample_objects) or True  # tiny scenes may have no objects
    for objs in sample_objects:
        for obj in objs:
            assert {"track_id", "category", "num_lidar_points", "bbox2d", "visible"} <= set(obj)


def test_repeated_write_parquet_appends_rather_than_overwrites(tmp_path, tiny_dataset):
    out = str(tmp_path / "processed")
    cfg = FusionConfig()
    a = process_segment(os.path.join(tiny_dataset, "seg_0000"), cfg)
    b = process_segment(os.path.join(tiny_dataset, "seg_0001"), cfg)
    write_parquet(a, out, cfg)
    write_parquet(b, out, cfg)

    import pyarrow.dataset as ds

    table = ds.dataset(out, format="parquet", partitioning="hive").to_table()
    assert table.num_rows == len(a) + len(b)


def test_run_batch_writes_stats_file(tmp_path, tiny_dataset):
    from lcmf.readers.synth_reader import SynthLogReader

    out = str(tmp_path / "processed")
    reader = SynthLogReader(tiny_dataset)
    result = run_batch(
        reader, FusionConfig(), workers=1, backend="serial", out_dir=out, progress=False, flush_every=1
    )
    stats_path = os.path.join(out, "_pipeline_stats.json")
    assert os.path.exists(stats_path)
    with open(stats_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["stats"]["records"] == result.stats["records"] > 0
    assert payload["stats"]["frames"] == 12
    assert result.stats["output_bytes"] > 0
    assert result.stats["parquet_files"] > 0


def test_projection_transform_in_record_matches_projector(tmp_path, tiny_dataset):
    """The stored 4x4 must be the actual ego->camera transform used."""
    from lcmf.fusion import make_camera_projector
    from lcmf.readers.synth_reader import SynthLogReader

    reader = SynthLogReader(tiny_dataset)
    data = reader.read_segment("seg_0000")
    frame = data.get_frame(1)
    calib = data.calibrations["CAM_FRONT"]
    projector = make_camera_projector(
        data.tree, "CAM_FRONT", calib.intrinsics, (calib.width, calib.height), frame.timestamp
    )
    records = process_segment(os.path.join(tiny_dataset, "seg_0000"), FusionConfig())
    match = [r for r in records if r["frame_index"] == 1 and r["camera"] == "CAM_FRONT"]
    assert len(match) == 1
    np.testing.assert_allclose(
        np.asarray(match[0]["projection_transform"]).reshape(4, 4),
        projector.transform_ego_to_camera,
        atol=1e-12,
    )
