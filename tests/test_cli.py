"""Every CLI subcommand must run end-to-end on a tiny generated fixture."""

from __future__ import annotations

import json
import os

import pytest

from lcmf.cli import main as cli_main


@pytest.fixture(scope="module")
def cli_ws(tmp_path_factory, tiny_dataset):
    """A scratch workspace with the tiny raw dataset already in place."""
    ws = tmp_path_factory.mktemp("lcmf_cli")
    return {"root": str(ws), "raw": tiny_dataset, "segment": os.path.join(tiny_dataset, "seg_0000")}


# ---------------------------------------------------------------------------
# fuse-frame
# ---------------------------------------------------------------------------
def test_fuse_frame_prints_stage_counts(cli_ws, capsys):
    rc = cli_main(
        ["fuse-frame", "--segment", cli_ws["segment"], "--frame", "1", "--camera", "CAM_FRONT"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["segment"] == "seg_0000"
    assert payload["frame"] == 1
    assert payload["camera"] == "CAM_FRONT"
    stages = payload["stages"]
    assert stages["num_points_raw"] >= stages["num_points_voxel"] > 0
    assert "num_points_in_frustum" in stages
    assert "map_context" not in payload


def test_fuse_frame_with_map_prints_context_and_discrepancy(cli_ws, capsys):
    rc = cli_main(
        [
            "fuse-frame",
            "--segment",
            cli_ws["segment"],
            "--frame",
            "2",
            "--camera",
            "CAM_FRONT_LEFT",
            "--with-map",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "map_context" in payload and "discrepancy" in payload
    ctx = payload["map_context"]
    for key in ("ego_lane_id", "lateral_offset_m", "heading_error_rad", "num_lanes_in_radius"):
        assert key in ctx
    assert set(payload["discrepancy"]) >= {"flag", "score", "type", "threshold", "records"}


def test_fuse_frame_writes_json_out(cli_ws, tmp_path, capsys):
    out = tmp_path / "summary.json"
    rc = cli_main(
        [
            "fuse-frame",
            "--segment",
            cli_ws["segment"],
            "--frame",
            "0",
            "--camera",
            "CAM_FRONT",
            "--json-out",
            str(out),
            "--quiet",
        ]
    )
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["camera"] == "CAM_FRONT"


def test_fuse_frame_rejects_a_lidar_channel(cli_ws):
    with pytest.raises(ValueError, match="not a camera"):
        cli_main(["fuse-frame", "--segment", cli_ws["segment"], "--frame", "0", "--camera", "LIDAR_TOP"])


def test_fuse_frame_honours_voxel_size_override(cli_ws, capsys):
    cli_main(["fuse-frame", "--segment", cli_ws["segment"], "--frame", "0"])
    baseline = json.loads(capsys.readouterr().out)["stages"]["num_points_voxel"]
    cli_main(["fuse-frame", "--segment", cli_ws["segment"], "--frame", "0", "--voxel-size", "1.0"])
    coarse = json.loads(capsys.readouterr().out)["stages"]["num_points_voxel"]
    assert coarse < baseline


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def test_build_writes_a_parquet_dataset(cli_ws, tmp_path, capsys):
    out = tmp_path / "processed"
    stats_out = tmp_path / "stats.json"
    rc = cli_main(
        [
            "build",
            "--in",
            cli_ws["raw"],
            "--out",
            str(out),
            "--workers",
            "1",
            "--backend",
            "serial",
            "--flush-every",
            "1",
            "--json-out",
            str(stats_out),
            "--quiet",
        ]
    )
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(stats_out.read_text(encoding="utf-8"))
    assert payload["stats"]["segments_processed"] == 3
    assert payload["stats"]["records"] == 36
    assert payload["failures"] == []
    files = [f for _dp, _dn, fn in os.walk(out) for f in fn if f.endswith(".parquet")]
    assert files
    assert os.path.exists(os.path.join(str(out), "_pipeline_stats.json"))


def test_build_rejects_an_unknown_backend(cli_ws, tmp_path):
    with pytest.raises(SystemExit):
        cli_main(["build", "--in", cli_ws["raw"], "--out", str(tmp_path / "p"), "--backend", "magic"])


# ---------------------------------------------------------------------------
# query / slice
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def built(cli_ws, tmp_path_factory):
    """A processed dataset for the query/slice tests."""
    out = tmp_path_factory.mktemp("lcmf_cli_processed")
    cli_main(
        [
            "build",
            "--in",
            cli_ws["raw"],
            "--out",
            str(out),
            "--workers",
            "1",
            "--backend",
            "serial",
            "--quiet",
        ]
    )
    return str(out)


def test_query_all_writes_a_markdown_report(built, tmp_path, capsys):
    out = tmp_path / "queries.md"
    rc = cli_main(["query", "--in", built, "--out", str(out), "--quiet"])
    stdio = capsys.readouterr()
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "dataset_totals" in text
    assert "hard_frames" in text
    assert "discrepancy_rate_per_segment" in text
    assert text in stdio.out or "DuckDB query results" not in stdio.out


def test_query_single_named_query(built, tmp_path, capsys):
    out = tmp_path / "one.md"
    rc = cli_main(["query", "--in", built, "--query", "dataset_totals", "--out", str(out), "--quiet"])
    capsys.readouterr()
    assert rc == 0
    assert "num_records" in out.read_text(encoding="utf-8")


def test_slice_writes_a_csv_manifest(built, tmp_path, capsys):
    out = tmp_path / "slice.csv"
    rc = cli_main(
        ["slice", "--in", built, "--camera", "CAM_FRONT", "--out", str(out), "--quiet"]
    )
    capsys.readouterr()
    assert rc == 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 13  # header + 12 records
    assert "segment_id" in lines[0]
    assert all("CAM_FRONT" in line for line in lines[1:])


def test_slice_json_out(built, tmp_path, capsys):
    manifest = tmp_path / "slice.json"
    rows_json = tmp_path / "rows.json"
    rc = cli_main(
        ["slice", "--in", built, "--out", str(manifest), "--json-out", str(rows_json), "--quiet"]
    )
    capsys.readouterr()
    assert rc == 0
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["count"] == len(payload["frames"])
    rows = json.loads(rows_json.read_text(encoding="utf-8"))
    assert len(rows) == payload["count"]
    assert {"segment_id", "frame_index", "camera"} <= set(rows[0])


# ---------------------------------------------------------------------------
# qa
# ---------------------------------------------------------------------------
def test_qa_renders_overlays_and_bev(cli_ws, tmp_path, capsys):
    out = tmp_path / "qa"
    rc = cli_main(
        [
            "qa",
            "--segment",
            cli_ws["segment"],
            "--frames",
            "0,2",
            "--cameras",
            "CAM_FRONT",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    capsys.readouterr()
    assert rc == 0
    files = sorted(os.listdir(out))
    assert any(f.startswith("overlay_CAM_FRONT_f000") for f in files)
    assert any(f.startswith("overlay_CAM_FRONT_f002") for f in files)
    assert any(f.startswith("bev_f000") for f in files)
    assert any(f.startswith("contact_sheet") for f in files)
    # Every PNG must be non-trivial.
    for name in files:
        assert os.path.getsize(os.path.join(out, name)) > 1000


def test_qa_clamps_frame_indices_beyond_the_segment(cli_ws, tmp_path, capsys):
    """The tiny fixture has 4 frames; asking for frame 99 must not crash."""
    out = tmp_path / "qa_clamp"
    rc = cli_main(
        [
            "qa",
            "--segment",
            cli_ws["segment"],
            "--frames",
            "0,99",
            "--cameras",
            "CAM_FRONT",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    capsys.readouterr()
    assert rc == 0
    files = os.listdir(out)
    assert any(f.startswith("overlay_CAM_FRONT_f000") for f in files)
    assert not any("f099" in f for f in files)


def test_qa_honours_no_sheets(cli_ws, tmp_path, capsys):
    out = tmp_path / "qa_nosheets"
    cli_main(
        [
            "qa",
            "--segment",
            cli_ws["segment"],
            "--frames",
            "1",
            "--cameras",
            "CAM_FRONT",
            "--out",
            str(out),
            "--no-sheets",
            "--quiet",
        ]
    )
    capsys.readouterr()
    assert not any(f.startswith("contact_sheet") for f in os.listdir(out))


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------
def test_version_flag(capsys):
    assert cli_main(["--version"]) == 0
    assert capsys.readouterr().out.strip()


def test_no_command_prints_help(capsys):
    assert cli_main([]) == 1
    assert "usage" in capsys.readouterr().out.lower()
