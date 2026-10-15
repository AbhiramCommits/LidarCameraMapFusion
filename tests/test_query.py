"""Tests for :mod:`lcmf.query`: every named SQL query and the slice manifest."""

from __future__ import annotations

import csv
import json
import os

import pytest

from lcmf.config import FusionConfig
from lcmf.pipeline import process_segment, write_parquet
from lcmf.query import QUERIES, connect, run_all, run_query, slice_dataset


@pytest.fixture(scope="module")
def query_dataset(tmp_path_factory, tiny_dataset):
    """A small Parquet dataset plus an open DuckDB connection to it."""
    out = str(tmp_path_factory.mktemp("lcmf_query_dataset"))
    cfg = FusionConfig()
    records = []
    for seg in ("seg_0000", "seg_0001", "seg_0002"):
        records.extend(process_segment(os.path.join(tiny_dataset, seg), cfg))
    write_parquet(records, out, cfg)
    con = connect(out)
    return out, con


def test_view_exposes_the_record_schema(query_dataset):
    _out, con = query_dataset
    columns = [row[0] for row in con.execute("DESCRIBE records").fetchall()]
    for field in ("segment_id", "frame_index", "camera", "objects", "discrepancy_flag", "segment_bucket"):
        assert field in columns


@pytest.mark.parametrize("name", [n for n, spec in QUERIES.items() if not spec.get("virtual")])
def test_each_named_query_runs_and_returns_rows(name, query_dataset):
    _out, con = query_dataset
    rows = run_query(con, name)
    assert isinstance(rows, list)
    assert rows, f"query {name!r} returned no rows"
    assert all(isinstance(r, dict) for r in rows)


def test_dataset_totals_query_matches_the_written_records(query_dataset):
    _out, con = query_dataset
    rows = run_query(con, "dataset_totals")
    totals = rows[0]
    assert totals["num_segments"] == 3
    assert totals["num_cameras"] == 3
    assert totals["num_frames"] == 12
    assert totals["num_records"] == 36
    assert totals["total_lidar_points"] > 0


def test_range_bucket_query_covers_the_three_bands(query_dataset):
    _out, con = query_dataset
    rows = run_query(con, "mean_points_by_range_bucket")
    buckets = {r["range_bucket"] for r in rows}
    assert buckets <= {"0-20 m", "20-40 m", "40+ m"}
    assert buckets  # at least one band has objects


def test_hard_frames_query_is_ordered_by_difficulty(query_dataset):
    _out, con = query_dataset
    rows = run_query(con, "hard_frames")
    difficulties = [r["difficulty"] for r in rows]
    assert difficulties == sorted(difficulties, reverse=True)


def test_run_all_covers_every_named_query(query_dataset):
    _out, con = query_dataset
    results = run_all(con)
    assert set(results) == {n for n, spec in QUERIES.items() if not spec.get("virtual")}


def test_unknown_query_name_raises(query_dataset):
    _out, con = query_dataset
    with pytest.raises(KeyError):
        run_query(con, "definitely_not_a_query")


# ---------------------------------------------------------------------------
# Slicing
# ---------------------------------------------------------------------------
def test_slice_without_filters_returns_every_record(query_dataset):
    _out, con = query_dataset
    rows = slice_dataset(con)
    assert len(rows) == 36


def test_slice_honours_the_camera_filter(query_dataset):
    _out, con = query_dataset
    rows = slice_dataset(con, camera="CAM_FRONT")
    assert rows
    assert {r["camera"] for r in rows} == {"CAM_FRONT"}


def test_slice_honours_min_objects(query_dataset):
    _out, con = query_dataset
    rows = slice_dataset(con, min_objects=1)
    assert rows
    assert all(r["num_objects"] >= 1 for r in rows)


def test_slice_honours_discrepant_only(query_dataset):
    _out, con = query_dataset
    rows = slice_dataset(con, discrepant_only=True)
    assert all(r["discrepancy_flag"] for r in rows)


def test_slice_writes_a_csv_manifest_honouring_the_filters(tmp_path, query_dataset):
    _out, con = query_dataset
    path = str(tmp_path / "slice.csv")
    rows = slice_dataset(con, out_path=path, camera="CAM_FRONT", min_objects=0)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        written = list(reader)
    assert len(written) == len(rows)
    assert reader.fieldnames and "segment_id" in reader.fieldnames
    assert {r["camera"] for r in written} == {"CAM_FRONT"}


def test_slice_writes_a_json_manifest(tmp_path, query_dataset):
    _out, con = query_dataset
    path = str(tmp_path / "slice.json")
    rows = slice_dataset(con, out_path=path, min_objects=0)
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["count"] == len(rows)
    assert len(payload["frames"]) == len(rows)
    assert "filters" in payload


def test_slice_range_band_filters_whole_frames(query_dataset):
    _out, con = query_dataset
    rows = slice_dataset(con, min_objects=0, min_range=0.0, max_range=20.0)
    assert rows
    assert all(r["num_objects_in_range"] >= 1 for r in rows)
