#!/usr/bin/env python
"""Run the full evaluation on a processed dataset and write ``results/``.

Produces, from a real run only:

* ``results/metrics.json``   -- every metric, machine readable
* ``results/REPORT.md``      -- the same numbers as human-readable tables
* ``results/pr_curve.png``   -- detector precision/recall and metric-vs-threshold
* ``results/qa/*.png``       -- projection overlays, BEV images, contact sheets

Nothing is hard-coded: if a metric cannot be computed the script says so in the
report instead of inventing a value.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from lcmf.config import FusionConfig  # noqa: E402
from lcmf.evaluate import (  # noqa: E402
    discrepancy_evaluation,
    preprocessing_effect,
    projection_iou_from_parquet,
    throughput_table,
    write_pr_curve_png,
)

RESULTS = "results"


def _f(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if np.isnan(value):
            return "n/a"
        text = f"{value:,.{digits}f}"
        return text.rstrip("0").rstrip(".") if digits else text
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def _table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "_no data_\n"
    out = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        out.append("| " + " | ".join(_f(row.get(c)) for c in columns) + " |")
    return "\n".join(out) + "\n"


def _read_json(path: str):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def collect_metrics(raw_dir: str, out_dir: str, cfg: FusionConfig) -> dict:
    metrics: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": cfg.to_dict()}

    print("[1/5] projection accuracy ...", flush=True)
    metrics["projection_iou"] = {
        cam: projection_iou_from_parquet(out_dir, cam) for cam in cfg.cameras
    }

    print("[2/5] discrepancy detection ...", flush=True)
    metrics["discrepancy"] = discrepancy_evaluation(
        out_dir, raw_dir, num_thresholds=40, operating_threshold=cfg.discrepancy_threshold
    )

    print("[3/5] preprocessing effect ...", flush=True)
    metrics["preprocessing"] = preprocessing_effect(raw_dir, num_segments=12, frames_per_segment=4, cfg=cfg)

    print("[4/5] throughput / scale ...", flush=True)
    metrics["throughput"] = throughput_table(
        [
            os.path.join(RESULTS, "step4_build_serial40.json"),
            os.path.join(RESULTS, "step4_build_process40.json"),
            os.path.join(RESULTS, "step4_build_full.json"),
        ],
        out_dir=out_dir,
        raw_dir=raw_dir,
        generation_stats=_read_json(os.path.join(RESULTS, "generation_stats.json"))
        or _read_json(os.path.join(raw_dir, "index.json")),
    )

    try:
        from lcmf import native

        native_info = native.native_info()
    except Exception as exc:  # pragma: no cover - defensive
        native_info = {"available": False, "error": str(exc)}
    bench = _read_json(os.path.join(RESULTS, "bench_projection.json"))
    metrics["native"] = {"info": native_info, "benchmark": bench}

    metrics["tests"] = _read_json(os.path.join(RESULTS, "tests_summary.json"))
    metrics["environment"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
    }
    return metrics


def render_qc_images(raw_dir: str, out_dir: str, cfg: FusionConfig, frames=None) -> dict:
    """Render a small, repo-friendly set of QA images from a real segment."""
    from lcmf.qa import render_bev, render_contact_sheet, render_projection_overlay, render_segment_frames

    segments = sorted(d for d in os.listdir(raw_dir) if d.startswith("seg_"))[:6]
    chosen = None
    # Prefer a segment that actually carries an injected discrepancy so the QA
    # images show the detector doing something.
    for seg in segments:
        with open(os.path.join(raw_dir, seg, "discrepancy_gt.json"), encoding="utf-8") as fh:
            payload = json.load(fh)
        if any(f["discrepant"] for f in payload["frames"]):
            chosen = seg
            break
    chosen = chosen or (segments[0] if segments else None)
    if chosen is None:
        return {}

    with open(os.path.join(raw_dir, chosen, "segment.json"), encoding="utf-8") as fh:
        num_frames = len(json.load(fh)["frames"])
    if frames is None:
        # First, middle and last frame of the segment: always valid whatever the
        # segment length, and the middle one is where the ego is next to the map.
        frames = sorted({0, num_frames // 2, max(0, num_frames - 1)})
    frames = [f for f in frames if 0 <= f < num_frames]

    qa_dir = os.path.join(RESULTS, "qa")
    written = render_segment_frames(
        os.path.join(raw_dir, chosen),
        frames,
        qa_dir,
        cameras=("CAM_FRONT",),
        cfg=cfg,
        verbose=False,
    )
    written["segment"] = chosen
    print(f"    rendered QA images from {chosen} -> {qa_dir}", flush=True)
    _ = (render_projection_overlay, render_bev, render_contact_sheet)
    return written


def render_report(metrics: dict) -> str:
    env = metrics["environment"]
    lines = ["# LidarCameraMapFusion -- evaluation report", ""]
    lines += [
        f"Generated {metrics['generated_at']} on {env['platform']} "
        f"({env['machine']}, {env['cpu_count']} CPUs, Python {env['python']}, NumPy {env['numpy']}).",
        "",
        "Every number below was produced by running the pipeline on generated data; "
        "the JSON this report is rendered from is `results/metrics.json`.",
        "",
    ]
    lines += render_metrics_sections(metrics)
    lines += ["## Limitations", "",
              "* The logs are synthetic; geometry is analytic (planes, cylinders, boxes) with no textures.",
              "* The discrepancy detector is a heuristic over hand-set thresholds, calibrated on this generator.",
              "* Parallel speedup is measured on a single 8-core laptop with an in-process process pool.",
              ""]
    return "\n".join(lines)


def render_metrics_sections(metrics: dict) -> list[str]:
    """The measured tables only -- reused verbatim by the README."""
    lines: list[str] = []

    # -- dataset scale -----------------------------------------------------
    tp = metrics.get("throughput", {})
    runs = tp.get("runs", [])
    full = next((r for r in runs if r.get("segments") == 1200), None) or (
        runs[-1] if runs else None
    )
    lines += ["## Dataset scale and end-to-end throughput", "",
              "*Source: `results/step4_build_full.json` (full run), `results/step4_build_serial40.json` "
              "and `results/step4_build_process40.json` (subset comparison), "
              "`results/generation_stats.json` (log generation).*", ""]
    if full:
        lines += [
            f"* segments: **{_f(full['segments'])}**",
            f"* frames: **{_f(full['frames'])}**",
            f"* (frame, camera) records: **{_f(full['records'])}**",
            f"* LiDAR points processed: **{_f(full['lidar_points'])}**",
            f"* backend: `{full['backend']}`, workers: **{_f(full['workers'])}**",
            f"* wall time: **{_f(full['wall_time_s'], 2)} s**",
            f"* throughput: **{_f(full['frames_per_s'], 2)} frames/s**, "
            f"**{_f(full['records_per_s'], 2)} records/s**, **{_f(full['points_per_s'], 0)} points/s**",
            f"* peak RSS (parent): {_f(full['peak_rss_mb'], 1)} MiB; "
            f"peak RSS (children): {_f(full['children_peak_rss_mb'], 1)} MiB",
            f"* Parquet files: {_f(full['parquet_files'])}; size on disk: "
            f"**{_f((full.get('output_bytes') or 0) / 1e6, 2)} MB**",
            "",
        ]
    if tp.get("speedup_parallel_over_serial"):
        lines += [
            "### Parallel vs serial (identical 40-segment / 800-frame subset)",
            "",
            _table(
                runs,
                ["source", "backend", "workers", "segments", "frames", "records", "wall_time_s",
                 "frames_per_s", "points_per_s", "output_bytes"],
            ),
            f"Measured speedup: **{_f(tp['speedup_parallel_over_serial'], 2)}x** vs serial on the same subset "
            f"(parallel efficiency {_f((tp.get('parallel_efficiency') or 0) * 100, 1)}% of "
            f"{_f((full or {}).get('workers'))} workers).",
            "",
        ]
    gen = tp.get("generation")
    if gen:
        lines += [
            "### Log generation (synthetic data)",
            "",
            f"* segments: **{_f(gen.get('num_segments') or gen.get('segments'))}**, "
            f"frames: **{_f(gen.get('num_frames') or gen.get('frames'))}**, "
            f"LiDAR points: **{_f(gen.get('num_points') or gen.get('points'))}**",
            f"* wall time: **{_f(gen.get('wall_time_s'), 2)} s** "
            f"({_f(gen.get('frames_per_s'), 1)} frames/s, {_f(gen.get('points_per_s'), 0)} points/s)",
            "",
        ]
    if tp.get("parquet_size_bytes"):
        raw_b = tp.get("raw_size_bytes") or 0
        lines += [
            "### Storage",
            "",
            f"* raw LiDAR (`.npy`, float32): **{_f(raw_b / 1e9, 2)} GB**",
            f"* processed Parquet (zstd): **{_f(tp['parquet_size_bytes'] / 1e6, 2)} MB** "
            f"({_f(tp.get('parquet_files'))} files)",
            f"* Parquet / raw ratio: **{_f(tp.get('parquet_vs_raw_ratio', 0) * 100, 2)}%** "
            "(the Parquet dataset holds derived per-object features and calibration, not the raw cloud)",
            "",
        ]

    # -- projection accuracy ----------------------------------------------
    lines += ["## Projection accuracy (projected GT corners vs projected LiDAR hull)", "",
              "*Source: `results/metrics.json` -> `projection_iou`.*", "",
              "IoU between the 2D box built from the projected annotated corners and the 2D hull of "
              "the projected LiDAR returns that landed on the object.", ""]
    proj = metrics.get("projection_iou", {})
    rows = []
    for cam, data in proj.items():
        rows.append(
            {
                "camera": cam,
                "num_objects": data["num_objects"],
                "mean_iou": data["mean_iou"],
                "median_iou": data["median_iou"],
                "p10_iou": data["p10_iou"],
                "p90_iou": data["p90_iou"],
                "fraction_iou>0.5": data["fraction_iou_gt_0_5"],
                "fraction_iou>0.7": data["fraction_iou_gt_0_7"],
            }
        )
    lines += [_table(rows, ["camera", "num_objects", "mean_iou", "median_iou", "p10_iou", "p90_iou",
                            "fraction_iou>0.5", "fraction_iou>0.7"]), ""]
    rows = []
    for cam, data in proj.items():
        for threshold in (3, 5, 10, 20):
            sub = data.get(f"iou_with_at_least_{threshold}_points")
            if not sub:
                continue
            rows.append(
                {
                    "camera": cam,
                    "min_lidar_points": threshold,
                    "num_objects": sub["num_objects"],
                    "mean_iou": sub["mean_iou"],
                    "median_iou": sub["median_iou"],
                    "fraction_iou>0.5": sub["fraction_iou_gt_0_5"],
                    "fraction_iou>0.7": sub["fraction_iou_gt_0_7"],
                }
            )
    lines += ["Restricted to objects with enough returns to form a non-degenerate hull "
              "(a hull from one or two points is a zero-area box, so those objects drag the "
              "headline number down):", "",
              _table(rows, ["camera", "min_lidar_points", "num_objects", "mean_iou", "median_iou",
                            "fraction_iou>0.5", "fraction_iou>0.7"]), ""]
    per_cat = []
    for cam, data in proj.items():
        for cat, vals in data["per_category"].items():
            per_cat.append({"camera": cam, "category": cat, **vals})
    lines += ["Per category:", "",
              _table(per_cat, ["camera", "category", "num_objects", "mean_iou", "median_iou",
                               "fraction_iou_gt_0_5", "num_objects_ge5_points", "mean_iou_ge5_points"]), ""]

    # -- discrepancy -------------------------------------------------------
    disc = metrics.get("discrepancy", {})
    lines += ["## Map-vs-sensor discrepancy detector", "",
              "*Source: `results/metrics.json` -> `discrepancy`; curve image `results/pr_curve.png`. "
              "Ground truth: `data/raw/seg_*/discrepancy_gt.json` (regenerate with `make data`).*", ""]
    if disc.get("operating_point"):
        op = disc["operating_point"]
        cm = disc["confusion_matrix"]
        lines += [
            f"* frames evaluated: **{_f(disc['num_frames'])}** "
            f"({_f(disc['num_positive_frames'])} positive, {_f(disc['num_negative_frames'])} negative, "
            f"positive rate {_f(disc['positive_rate'])}); GT from the injected ground truths.",
            f"* operating threshold: **{_f(op['threshold'], 3)}** "
            f"(requested {_f(disc.get('requested_threshold'))}); best-F1 threshold "
            f"**{_f(disc['best_f1_point']['threshold'], 3)}** at F1 {_f(disc['best_f1_point']['f1'])}",
            f"* precision **{_f(op['precision'])}**, recall **{_f(op['recall'])}**, F1 **{_f(op['f1'])}**",
            f"* confusion matrix: TP {cm['tp']}, FP {cm['fp']}, FN {cm['fn']}, TN {cm['tn']}",
            "",
        ]
        lines += ["Per injected type (recall at the operating threshold):", "",
                  _table(
                      [{"type": k, **v} for k, v in disc["per_type_recall"].items()],
                      ["type", "gt", "detected", "recall"],
                  ), ""]
        lines += ["Threshold sweep (every 4th row of the 40-point PR curve):", "",
                  _table(disc["pr_curve"][::4],
                         ["threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]),
                  "![PR curve](pr_curve.png)", ""]

    # -- preprocessing -----------------------------------------------------
    pre = metrics.get("preprocessing", {})
    lines += ["## Preprocessing effect", "",
              "*Source: `results/metrics.json` -> `preprocessing`.*", ""]
    lines += [
        f"* measured on **{_f(pre.get('sample_frames'))} frames** from "
        f"{_f(pre.get('sample_segments'))} segments ({_f(pre.get('frames_per_segment'))} frames each), "
        f"sampling **{_f(pre.get('static_points_sampled'))} static returns**",
        f"* ego-motion correction applied per static point: mean **{_f(pre.get('motion_correction_mean_m'))} m**, "
        f"p95 **{_f(pre.get('motion_correction_p95_m'))} m**, max "
        f"**{_f(pre.get('motion_correction_max_m'))} m** -- this is the sweep distortion "
        f"(``v * t_offset`` over the {_f(pre.get('sweep_period_s'))} s revolution) that the stage removes",
        f"* local static-structure thickness: before **{_f(pre.get('static_thickness_before_m'))} m**, "
        f"after **{_f(pre.get('static_thickness_after_m'))} m** "
        f"(change **{_f((pre.get('static_thickness_change_fraction') or 0) * 100, 2)}%**)",
        f"* voxel downsampling at {_f(pre.get('voxel_size_m'))} m: "
        f"**{_f(pre.get('voxel_input_points'))} -> {_f(pre.get('voxel_output_points'))}** points "
        f"(**{_f(pre.get('voxel_compression_ratio'), 2)}x** compression, "
        f"{_f((pre.get('voxel_retained_fraction') or 0) * 100, 1)}% retained)",
        "",
        "The thickness figure is expected to be almost unchanged on this dataset: the distortion is a "
        "*shear* along the vehicle's path, and the generated scene's dominant structures (building facades, "
        "barriers) run parallel to that path, so the shear slides each surface along itself instead of "
        "thickening it. The per-point correction is the honest measure of the effect here, and "
        "`tests/test_fusion.py::test_ego_motion_compensation_reduces_static_structure_spread` covers the "
        "perpendicular case, where the same stage removes more than 50% of the spread.",
        "",
    ]

    # -- native ------------------------------------------------------------
    nat = metrics.get("native", {})
    lines += ["## NumPy vs C++ projection kernel", "",
              "*Source: `results/bench_projection.json` and `results/bench_projection.md`.*", ""]
    info = nat.get("info", {})
    if not info.get("available"):
        lines += [
            "> The optional `lcmf_native` extension was **not built** in this environment; "
            "the NumPy backend was used everywhere. Build it with "
            "`python setup.py build_ext --inplace` to enable the comparison.",
            "",
        ]
    bench = nat.get("benchmark")
    if bench:
        rows = []
        for r in bench["results"]:
            rows.append(
                {
                    "num_points": r["num_points"],
                    "numpy_s": r["numpy_seconds"],
                    "numpy_pts_per_s": r["numpy_points_per_s"],
                    "native_s": r["native_seconds"],
                    "native_pts_per_s": r["native_points_per_s"],
                    "speedup": r["speedup"],
                    "parity_ok": r["parity_ok"],
                    "max_abs_diff": r["max_abs_uv_diff"],
                }
            )
        lines += [f"Backend: `{info.get('description', 'n/a')}`", "",
                  _table(rows, ["num_points", "numpy_s", "numpy_pts_per_s", "native_s",
                                "native_pts_per_s", "speedup", "parity_ok", "max_abs_diff"]), ""]

    # -- tests -------------------------------------------------------------
    tests = metrics.get("tests")
    lines += ["## Tests and coverage", "",
              "*Source: `results/tests_summary.json` (raw pytest output in `results/step6_make_test.txt`).*", ""]
    if tests:
        lines += [
            f"* tests passed: **{_f(tests.get('tests_passed') or tests.get('passed'))}**"
            f" (skipped: {_f(tests.get('tests_skipped', 0))}; "
            f"{tests.get('skipped_reason', 'n/a')})",
            f"* ruff: `{tests.get('ruff', 'n/a')}`",
            f"* line coverage on `src/lcmf`: **{_f(tests.get('coverage_percent'), 1)}%** "
            f"({_f(tests.get('lines_covered'))} / {_f(tests.get('lines_total'))} statements, "
            f"{_f(tests.get('branches_covered'))} / {_f(tests.get('branches_total'))} branches)",
            "",
        ]
    else:
        lines += ["_Not recorded in this run._", ""]

    return lines


def main(argv: list[str] | None = None) -> int:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--out", default=RESULTS)
    parser.add_argument("--skip-qa", action="store_true")
    args = parser.parse_args(argv)

    RESULTS = args.out
    os.makedirs(RESULTS, exist_ok=True)
    cfg = FusionConfig()

    if not os.path.isdir(args.processed):
        print(f"ERROR: processed dataset {args.processed!r} not found; run `lcmf build` first.")
        return 1

    metrics = collect_metrics(args.raw, args.processed, cfg)

    print("[5/5] PR curve + QA renders ...", flush=True)
    disc = metrics["discrepancy"]
    if disc.get("pr_curve"):
        write_pr_curve_png(
            disc["pr_curve"], os.path.join(RESULTS, "pr_curve.png"), disc.get("operating_point")
        )
    if args.skip_qa:
        qa = {}
    else:
        try:
            qa = render_qc_images(args.raw, args.processed, cfg)
        except Exception as exc:  # noqa: BLE001 - QA must never lose the metrics
            print(f"WARNING: QA rendering failed ({type(exc).__name__}: {exc}); continuing")
            qa = {"error": f"{type(exc).__name__}: {exc}"}
    metrics["qa_images"] = qa

    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    with open(os.path.join(RESULTS, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write(render_report(metrics))
    # A ready-to-paste fragment so the README's RESULTS section cannot drift from
    # the numbers this run measured.
    with open(os.path.join(RESULTS, "METRICS_SECTION.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(render_metrics_sections(metrics)))
    print(f"wrote {RESULTS}/metrics.json, {RESULTS}/REPORT.md and {RESULTS}/METRICS_SECTION.md")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
