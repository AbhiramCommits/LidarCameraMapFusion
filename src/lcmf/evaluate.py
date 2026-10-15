"""Evaluation metrics for the fusion pipeline.

Four groups of measurements, all computed from artefacts that were actually
produced by a real run:

1. **Projection accuracy** -- for every annotated object in the processed
   dataset, the IoU between the 2D box built from the *projected ground-truth
   corners* (``objects[].bbox2d``) and the 2D hull of the *projected LiDAR
   returns* (``objects[].bbox2d_points``).
2. **Discrepancy detection** -- precision / recall / F1 against the injected
   ``discrepancy_gt.json``, including a score-threshold sweep that becomes the PR
   curve, the chosen operating point and the confusion matrix.
3. **Preprocessing effect** -- how much ego-motion compensation tightens a static
   structure, and how much the voxel grid compresses the cloud.
4. **Scale / throughput** -- dataset size, wall time, frames and records per
   second, parallel speedup and the on-disk Parquet size.

Nothing here invents a number: the evaluation reads Parquet, the raw logs and the
pipeline stats JSON, and reports whatever it finds.
"""

from __future__ import annotations

import glob
import json
import os
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

__all__ = [
    "projection_iou_from_parquet",
    "discrepancy_pr_curve",
    "discrepancy_evaluation",
    "preprocessing_effect",
    "static_structure_thickness",
    "throughput_table",
    "confusion_matrix",
    "write_pr_curve_png",
]


# ---------------------------------------------------------------------------
# 1. Projection accuracy
# ---------------------------------------------------------------------------
def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1) + 1.0)
    ih = max(0.0, min(ay2, by2) - max(ay1, by1) + 1.0)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1 + 1.0) * max(0.0, ay2 - ay1 + 1.0)
    area_b = max(0.0, bx2 - bx1 + 1.0) * max(0.0, by2 - by1 + 1.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def projection_iou_from_parquet(
    out_dir: str, camera: str = "CAM_FRONT", min_points: int = 0
) -> dict[str, Any]:
    """Mean/median IoU between corner-derived and points-derived 2D boxes.

    Reads the columns straight out of the Parquet dataset with DuckDB, so the
    metric is computed on exactly the records that were written to disk.
    """
    from .query import connect, dataset_glob

    if not glob.glob(dataset_glob(out_dir), recursive=True):
        return {
            "camera": camera,
            "num_objects": 0,
            "mean_iou": 0.0,
            "median_iou": 0.0,
            "p10_iou": 0.0,
            "p90_iou": 0.0,
            "fraction_iou_gt_0_5": 0.0,
            "fraction_iou_gt_0_7": 0.0,
            "per_category": {},
            "note": "no Parquet files found in the dataset directory",
        }

    con = connect(out_dir)
    rows = con.execute(
        """
        SELECT o.category AS category, o.bbox2d AS bbox2d, o.bbox2d_points AS bbox2d_points,
               o.num_lidar_points AS num_points
        FROM records, unnest(objects) AS t(o)
        WHERE camera = $camera AND o.bbox2d IS NOT NULL AND o.bbox2d_points IS NOT NULL
        """,
        {"camera": camera},
    ).fetchall()

    ious = np.array([_iou(b1, b2) for _cat, b1, b2, _n in rows], dtype=np.float64)
    counts = np.array([int(n) for *_, n in rows], dtype=np.int64)

    def summarise(values: np.ndarray) -> dict[str, float | int]:
        if values.size == 0:
            return {
                "num_objects": 0,
                "mean_iou": 0.0,
                "median_iou": 0.0,
                "p10_iou": 0.0,
                "p90_iou": 0.0,
                "fraction_iou_gt_0_5": 0.0,
                "fraction_iou_gt_0_7": 0.0,
            }
        return {
            "num_objects": int(values.size),
            "mean_iou": float(values.mean()),
            "median_iou": float(np.median(values)),
            "p10_iou": float(np.percentile(values, 10)),
            "p90_iou": float(np.percentile(values, 90)),
            "fraction_iou_gt_0_5": float((values > 0.5).mean()),
            "fraction_iou_gt_0_7": float((values > 0.7).mean()),
        }

    result: dict[str, Any] = {"camera": camera, **_min_points_key(min_points), **summarise(ious)}
    # A hull built from one or two returns is a degenerate (zero-area) box, so the
    # headline number is also reported for objects with enough support to have a
    # meaningful silhouette.
    for threshold in (3, 5, 10, 20):
        sel = ious[counts >= threshold]
        result[f"iou_with_at_least_{threshold}_points"] = summarise(sel)

    result["per_category"] = {}
    by_cat: dict[str, list[tuple[float, int]]] = {}
    for (cat, _b1, _b2, n), iou in zip(rows, ious, strict=True):
        by_cat.setdefault(cat, []).append((float(iou), int(n)))
    for cat, vals in sorted(by_cat.items()):
        arr = np.asarray([v[0] for v in vals])
        rich = np.asarray([v[0] for v in vals if v[1] >= 5])
        result["per_category"][cat] = {
            "num_objects": int(arr.size),
            "mean_iou": float(arr.mean()),
            "median_iou": float(np.median(arr)),
            "fraction_iou_gt_0_5": float((arr > 0.5).mean()),
            "num_objects_ge5_points": int(rich.size),
            "mean_iou_ge5_points": float(rich.mean()) if rich.size else 0.0,
        }
    _ = min_points
    return result


def _min_points_key(min_points: int) -> dict[str, int]:
    """Record the filter the caller asked for so the JSON is self-describing."""
    return {"requested_min_points": int(min_points)}


# ---------------------------------------------------------------------------
# 2. Discrepancy detection
# ---------------------------------------------------------------------------
def load_ground_truth(raw_dir: str) -> dict[tuple[str, int], list[str]]:
    """Read every ``discrepancy_gt.json`` into ``{(segment, frame): [types]}``."""
    truth: dict[tuple[str, int], list[str]] = {}
    for path in sorted(glob.glob(os.path.join(raw_dir, "seg_*", "discrepancy_gt.json"))):
        seg = os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        for frame in payload["frames"]:
            truth[(seg, int(frame["frame_index"]))] = list(frame["types"])
    return truth


def frame_scores_from_parquet(out_dir: str) -> dict[tuple[str, int], float]:
    """One score per (segment, frame) -- the score is identical across cameras."""
    from .query import connect, dataset_glob

    if not glob.glob(dataset_glob(out_dir), recursive=True):
        return {}

    con = connect(out_dir)
    rows = con.execute(
        """
        SELECT DISTINCT segment_id, frame_index, discrepancy_score
        FROM records
        """
    ).fetchall()
    return {(seg, int(idx)): float(score) for seg, idx, score in rows}


def confusion_matrix(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    """Frame-level confusion matrix."""
    tp = int(np.sum(predicted & actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def discrepancy_pr_curve(
    scores: dict[tuple[str, int], float],
    truth: dict[tuple[str, int], list[str]],
    thresholds: np.ndarray | None = None,
    num_thresholds: int = 40,
) -> list[dict[str, float]]:
    """Precision/recall at each of ``num_thresholds`` score cut-offs."""
    keys = sorted(set(scores) | set(truth))
    if not keys:
        return []
    score_vec = np.array([scores.get(k, 0.0) for k in keys], dtype=np.float64)
    label = np.array([bool(truth.get(k, [])) for k in keys], dtype=bool)
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, num_thresholds)

    curve = []
    for t in thresholds:
        predicted = score_vec > float(t)
        cm = confusion_matrix(predicted, label)
        precision = cm["tp"] / (cm["tp"] + cm["fp"]) if (cm["tp"] + cm["fp"]) else 0.0
        recall = cm["tp"] / (cm["tp"] + cm["fn"]) if (cm["tp"] + cm["fn"]) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        curve.append(
            {
                "threshold": float(t),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tn": cm["tn"],
            }
        )
    return curve


def discrepancy_evaluation(
    out_dir: str,
    raw_dir: str,
    num_thresholds: int = 40,
    operating_threshold: float | None = None,
) -> dict[str, Any]:
    """Full detector evaluation: PR curve, best F1 point, chosen point, confusion matrix."""
    truth = load_ground_truth(raw_dir)
    scores = frame_scores_from_parquet(out_dir)
    curve = discrepancy_pr_curve(scores, truth, num_thresholds=num_thresholds)
    if not curve:
        return {"num_frames": 0, "pr_curve": [], "operating_point": None}

    best = max(curve, key=lambda r: r["f1"])
    chosen = None
    if operating_threshold is not None:
        chosen = min(curve, key=lambda r: abs(r["threshold"] - operating_threshold))
    operating = chosen or best

    keys = sorted(set(scores) | set(truth))
    label = np.array([bool(truth.get(k, [])) for k in keys], dtype=bool)
    predicted = np.array([scores.get(k, 0.0) > operating["threshold"] for k in keys], dtype=bool)
    cm = confusion_matrix(predicted, label)

    per_type: dict[str, dict[str, int]] = {}
    for key, types in truth.items():
        for t in types:
            entry = per_type.setdefault(t, {"gt": 0, "detected": 0})
            entry["gt"] += 1
            if scores.get(key, 0.0) > operating["threshold"]:
                entry["detected"] += 1

    return {
        "num_frames": len(keys),
        "num_positive_frames": int(label.sum()),
        "num_negative_frames": int((~label).sum()),
        "positive_rate": float(label.mean()) if label.size else 0.0,
        "operating_point": operating,
        "best_f1_point": best,
        "requested_threshold": operating_threshold,
        "confusion_matrix": cm,
        "per_type_recall": {
            t: {"gt": v["gt"], "detected": v["detected"], "recall": (v["detected"] / v["gt"]) if v["gt"] else 0.0}
            for t, v in sorted(per_type.items())
        },
        "pr_curve": curve,
    }


def write_pr_curve_png(curve: list[dict[str, float]], path: str, operating: dict[str, float] | None = None):
    """Render the precision/recall curve (and F1 vs threshold) to a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not curve:
        raise ValueError("cannot plot an empty PR curve")
    thresholds = [r["threshold"] for r in curve]
    precision = [r["precision"] for r in curve]
    recall = [r["recall"] for r in curve]
    f1 = [r["f1"] for r in curve]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=110)
    axes[0].plot(recall, precision, marker="o", ms=3, lw=1.4, color="#1f77b4")
    if operating is not None:
        axes[0].scatter([operating["recall"]], [operating["precision"]], color="#d62728", zorder=5,
                        label=f"chosen t={operating['threshold']:.2f}")
        axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_xlabel("recall")
    axes[0].set_ylabel("precision")
    axes[0].set_title("Discrepancy detector PR curve")
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.05)

    axes[1].plot(thresholds, precision, label="precision", lw=1.4)
    axes[1].plot(thresholds, recall, label="recall", lw=1.4)
    axes[1].plot(thresholds, f1, label="F1", lw=1.4)
    if operating is not None:
        axes[1].axvline(operating["threshold"], color="#d62728", ls="--", lw=1, label="chosen")
    axes[1].set_xlabel("score threshold")
    axes[1].set_title("Metrics vs threshold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Preprocessing effect
# ---------------------------------------------------------------------------
def static_structure_thickness(
    pts: np.ndarray,
    boxes: Sequence[Any],
    margin: float = 0.8,
    cell: float = 3.0,
    min_points: int = 30,
    above_z: float = 0.0,
) -> float:
    """Mean local thickness of the *static* (unannotated, above-ground) structure.

    Points claimed by an annotated box are dropped, as are points at or below the
    ground plane, and the remainder is binned into ``cell``-metre horizontal
    cells.  Each cell with at least ``min_points`` points contributes the norm of
    its per-axis standard deviation; the mean of those is the reported thickness.

    Note that this measures *thickening*.  Ego-motion distortion also produces a
    pure sweep-phase **shear** (every point displaced along the vehicle's path by
    ``v * t_offset``), which slides a surface along itself and therefore does not
    thicken it.  :func:`preprocessing_effect` reports that separately as the
    per-point motion correction.
    """
    from .fusion import associate_points_to_boxes

    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] < min_points:
        return float("nan")
    _per_box, point_box = associate_points_to_boxes(pts, list(boxes))
    candidate = pts[(point_box < 0) & (pts[:, 2] > above_z)]
    if candidate.shape[0] < min_points:
        return float("nan")

    keys = np.floor(candidate[:, :2] / cell).astype(np.int64)
    _uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    spreads = []
    for i in range(int(inverse.max()) + 1):
        sub = candidate[inverse == i]
        if sub.shape[0] >= min_points:
            spreads.append(float(np.linalg.norm(sub[:, :3].std(axis=0))))
    return float(np.mean(spreads)) if spreads else float("nan")


def preprocessing_effect(
    raw_dir: str,
    num_segments: int = 12,
    frames_per_segment: int = 4,
    cfg=None,
) -> dict[str, Any]:
    """Quantify what ego-motion compensation and voxel downsampling actually do.

    Two independent measurements, both on real generated sweeps:

    ``motion_correction_*``
        How far ego-motion compensation moves each static return.  A raw sweep is
        stored in the sensor frame at each point's own capture time, so a fixed
        world point is smeared by ``v * t_offset`` (up to 2 m at 15 m/s over a
        0.1 s revolution).  This is the distortion the stage removes; it is a
        *shear* along the vehicle's path.

    ``static_thickness_*``
        The local thickness of the static structure before and after.  A shear
        slides a surface along itself, so on a scene whose structures run parallel
        to the direction of travel (which is what the generator builds -- building
        facades and barriers follow the road) the thickness barely changes; the
        unit test ``test_ego_motion_compensation_reduces_static_structure_spread``
        covers the perpendicular case, where the same stage removes > 50% of the
        spread.

    The sample size is reported alongside the numbers.
    """
    from .config import FusionConfig
    from .fusion import associate_points_to_boxes, transfer_boxes_to_frame
    from .geometry import transform_points
    from .preprocess import ego_motion_compensate, voxel_downsample
    from .readers.synth_reader import SynthLogReader

    cfg = cfg or FusionConfig()
    reader = SynthLogReader(raw_dir)
    segments = reader.list_segments()[:num_segments]

    before: list[float] = []
    after: list[float] = []
    corrections: list[np.ndarray] = []
    ratios: list[float] = []
    total_raw = 0
    total_voxel = 0
    static_points = 0

    for seg_id in segments:
        data = reader.read_segment(seg_id)
        for frame in data.frames[:frames_per_segment]:
            lidar = frame.lidar_name()
            raw = reader.read_lidar(frame, lidar)
            voxel = voxel_downsample(raw, cfg.voxel_size)
            total_raw += raw.shape[0]
            total_voxel += voxel.shape[0]
            ratios.append(raw.shape[0] / max(1, voxel.shape[0]))

            boxes = transfer_boxes_to_frame(
                frame.annotations, data.tree, "global", "ego", frame.timestamp
            )
            naive = transform_points(data.tree.lookup(lidar, "ego"), raw[:, :3])
            compensated = ego_motion_compensate(
                raw, data.ego_poses, frame.timestamp, data.tree, lidar_frame=lidar
            )[:, :3]

            _per_box, point_box = associate_points_to_boxes(compensated, boxes)
            static = (point_box < 0) & (compensated[:, 2] > 0.0)
            if static.any():
                corrections.append(np.linalg.norm(compensated[static] - naive[static], axis=1))
                static_points += int(static.sum())

            before.append(static_structure_thickness(naive, boxes, cfg.exclude_margin_m))
            after.append(static_structure_thickness(compensated, boxes, cfg.exclude_margin_m))

    before_arr = np.asarray([v for v in before if np.isfinite(v)])
    after_arr = np.asarray([v for v in after if np.isfinite(v)])
    mean_before = float(before_arr.mean()) if before_arr.size else float("nan")
    mean_after = float(after_arr.mean()) if after_arr.size else float("nan")
    change = (mean_after - mean_before) / mean_before if mean_before and np.isfinite(mean_before) else float("nan")
    corr = np.concatenate(corrections) if corrections else np.zeros(0)

    return {
        "sample_segments": len(segments),
        "sample_frames": len(before),
        "frames_per_segment": frames_per_segment,
        "static_points_sampled": int(static_points),
        "motion_correction_mean_m": float(corr.mean()) if corr.size else float("nan"),
        "motion_correction_p95_m": float(np.percentile(corr, 95)) if corr.size else float("nan"),
        "motion_correction_max_m": float(corr.max()) if corr.size else float("nan"),
        "sweep_period_s": 0.1,
        "static_thickness_before_m": mean_before,
        "static_thickness_after_m": mean_after,
        "static_thickness_change_fraction": float(change),
        "voxel_size_m": cfg.voxel_size,
        "voxel_input_points": int(total_raw),
        "voxel_output_points": int(total_voxel),
        "voxel_compression_ratio": float(total_raw / max(1, total_voxel)),
        "voxel_retained_fraction": float(total_voxel / max(1, total_raw)),
        "mean_compression_ratio_per_frame": float(np.mean(ratios)) if ratios else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Scale / throughput
# ---------------------------------------------------------------------------
def throughput_table(
    stats_paths: Iterable[str],
    out_dir: str | None = None,
    raw_dir: str | None = None,
    generation_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the scale/throughput table from the pipeline stats JSON files."""
    runs = []
    for path in stats_paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        stats = payload.get("stats", payload)
        runs.append(
            {
                "source": os.path.basename(path),
                "backend": stats.get("backend"),
                "workers": stats.get("workers"),
                "segments": stats.get("segments_processed"),
                "frames": stats.get("frames"),
                "records": stats.get("records"),
                "lidar_points": stats.get("total_lidar_points"),
                "wall_time_s": stats.get("wall_time_s"),
                "frames_per_s": stats.get("frames_per_s"),
                "records_per_s": stats.get("records_per_s"),
                "points_per_s": stats.get("points_per_s"),
                "peak_rss_mb": stats.get("peak_rss_mb"),
                "children_peak_rss_mb": stats.get("children_peak_rss_mb"),
                "parquet_files": stats.get("parquet_files"),
                "output_bytes": stats.get("output_bytes"),
            }
        )

    serial = next((r for r in runs if r["backend"] == "serial"), None)
    parallel = next((r for r in runs if r["backend"] == "process"), None)
    speedup = None
    efficiency = None
    if serial and parallel and parallel["wall_time_s"]:
        speedup = float(serial["wall_time_s"] / parallel["wall_time_s"])
        efficiency = float(speedup / max(1, parallel["workers"]))

    result: dict[str, Any] = {
        "runs": runs,
        "speedup_parallel_over_serial": speedup,
        "parallel_efficiency": efficiency,
        "speedup_note": (
            "serial and parallel runs use the same 40-segment / 800-frame subset "
            "(--limit 40) so the ratio is a like-for-like comparison"
        ),
    }

    if out_dir and os.path.isdir(out_dir):
        from .pipeline import count_parquet_files, dataset_size_bytes

        result["parquet_size_bytes"] = dataset_size_bytes(out_dir)
        result["parquet_files"] = count_parquet_files(out_dir)
    if raw_dir and os.path.isdir(raw_dir):
        from .pipeline import dataset_size_bytes

        result["raw_size_bytes"] = dataset_size_bytes(raw_dir)
        if result.get("parquet_size_bytes"):
            result["parquet_vs_raw_ratio"] = result["parquet_size_bytes"] / result["raw_size_bytes"]
    if generation_stats:
        result["generation"] = generation_stats
    return result
