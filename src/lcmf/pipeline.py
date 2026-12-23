"""Scalable batch pipeline: segments in, partitioned Parquet out.

The unit of work is one log segment.  :func:`process_segment` is deliberately a
module-level, side-effect-free function so it can be shipped to a
``ProcessPoolExecutor`` worker (or a Ray task) without pickling anything exotic.
:func:`run_batch` fans the segments out, collects per-segment failures instead of
dying on the first bad log, flushes to Parquet in bounded-memory waves, and
reports throughput, peak RSS and on-disk size.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import platform
import resource
import time
import zlib
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from typing import Any

from .config import FusionConfig
from .records import build_record, records_to_table, validate_record

_WRITE_COUNTER = itertools.count()

__all__ = [
    "process_segment",
    "run_batch",
    "write_parquet",
    "dataset_size_bytes",
    "segment_bucket",
    "PipelineResult",
    "register_cli",
    "cmd_build",
]


# ---------------------------------------------------------------------------
# Per-segment work
# ---------------------------------------------------------------------------
def segment_bucket(segment_id: str, buckets: int) -> int:
    """Stable bucket index for a segment id (CRC32, so it survives a re-run)."""
    return int(zlib.crc32(segment_id.encode("utf-8")) % max(1, buckets))


def clone_config(cfg: FusionConfig) -> FusionConfig:
    """Deep-copy a config so a worker can attach per-frame scratch state."""
    return FusionConfig(**{f.name: copy.deepcopy(getattr(cfg, f.name)) for f in dataclass_fields(cfg)})


def process_segment(segment_path: str, cfg: FusionConfig) -> list[dict[str, Any]]:
    """Turn one segment directory into a list of ``(frame, camera)`` records.

    Pure with respect to process state: everything it needs comes from the
    arguments, which is what makes it safe to run in a worker process.  The
    LiDAR stages run once per frame and their outputs are reused for every
    camera, so the expensive geometry is paid for once.
    """
    from .fusion import (
        associate_points_to_boxes,
        make_camera_projector,
        per_object_features,
        transfer_boxes_to_frame,
    )
    from .mapping import (
        detect_map_discrepancies,
        frame_map_context,
        moving_object_boxes,
        summarize_discrepancies,
        transform_map_to_ego,
    )
    from .preprocess import ego_motion_compensate, remove_ground, voxel_downsample
    from .readers import open_reader

    segment_path = os.path.abspath(segment_path)
    root, seg_id = os.path.dirname(segment_path), os.path.basename(segment_path)
    reader = open_reader(root, cache_segments=False)
    data = reader.read_segment(seg_id)
    log_map = data.map
    bucket = segment_bucket(seg_id, cfg.segment_buckets)

    records: list[dict[str, Any]] = []
    history: list[float] = []

    for frame in data.frames:
        lidar_name = frame.lidar_name()
        pts_raw = reader.read_lidar(frame, lidar_name)

        pts_voxel = voxel_downsample(pts_raw, cfg.voxel_size)
        pts_ego = ego_motion_compensate(
            pts_voxel, data.ego_poses, frame.timestamp, data.tree, lidar_frame=lidar_name
        )
        # The discrepancy detector runs at full resolution: point-count evidence
        # is what separates an obstacle from an empty lane.
        pts_ego_full = ego_motion_compensate(
            pts_raw, data.ego_poses, frame.timestamp, data.tree, lidar_frame=lidar_name
        )

        ground_keep = remove_ground(
            pts_ego,
            cfg.ground_z_threshold if cfg.ground_method == "z" else None,
            method=cfg.ground_method,
            distance_threshold=cfg.ground_distance_threshold,
            num_iterations=cfg.ground_ransac_iterations,
        )

        boxes_ego = transfer_boxes_to_frame(
            frame.annotations, data.tree, "global", "ego", frame.timestamp
        )
        assoc = associate_points_to_boxes(pts_ego, boxes_ego)

        ctx = frame_map_context(frame, data.tree, log_map, points_ego=pts_ego, cfg=cfg)
        map_ego = transform_map_to_ego(
            log_map, data.tree, frame.timestamp, frame_index=frame.frame_index
        )

        detector_cfg = clone_config(cfg)
        detector_cfg.extra["exclude_boxes"] = moving_object_boxes(boxes_ego, cfg)
        detector_cfg.extra["lateral_offset"] = ctx["lateral_offset_m"]
        detector_cfg.extra["history"] = history
        discrepancy_records = detect_map_discrepancies(pts_ego_full, map_ego, detector_cfg)
        flagged, score, dtype = summarize_discrepancies(discrepancy_records, cfg)
        history.append(ctx["lateral_offset_m"])

        base_counts = {
            "num_points_raw": int(pts_raw.shape[0]),
            "num_points_voxel": int(pts_voxel.shape[0]),
            "num_points_motion_compensated": int(pts_ego.shape[0]),
            "num_points_non_ground": int(ground_keep.sum()),
        }

        for camera in cfg.cameras:
            calib = data.calibrations[camera]
            image_size = (int(calib.width), int(calib.height))
            projector = make_camera_projector(
                data.tree,
                camera,
                calib.intrinsics,
                image_size,
                frame.timestamp,
                min_depth=cfg.min_depth,
                max_depth=cfg.max_depth,
                camera_timestamp=frame.sensors[camera].timestamp,
            )
            _uv, _depth, frustum_mask = projector.project(pts_ego)
            features = per_object_features(
                boxes_ego, assoc, projector=projector, points_ego=pts_ego
            )

            counts = dict(base_counts)
            counts["num_points_in_frustum"] = int(frustum_mask.sum())
            counts["num_points_associated"] = int((assoc[1] >= 0).sum())

            record = build_record(
                segment_id=seg_id,
                frame_index=frame.frame_index,
                timestamp=frame.timestamp,
                camera=camera,
                stage_counts=counts,
                projection_transform=projector.transform_ego_to_camera,
                objects=features,
                map_context=ctx,
                discrepancy_flag=flagged,
                discrepancy_score=score,
                discrepancy_type=dtype,
                overlay_path=None,
                segment_bucket=bucket,
                image_size=image_size,
            )
            validate_record(record)
            records.append(record)

    return records


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def partition_schema():
    """Arrow schema describing the two hive partition keys."""
    import pyarrow as pa

    return pa.schema([("segment_bucket", pa.int32()), ("camera", pa.string())])


def _unique_basename_template() -> str:
    """A per-call unique file-name template.

    ``{uuid}`` is not substituted by every pyarrow version, so the uniqueness has
    to live in the literal part of the name.  Without it, a second flush into the
    same partition would overwrite the first one's file under
    ``existing_data_behavior="overwrite_or_ignore"``.
    """
    import uuid as _uuid

    token = f"{os.getpid()}-{next(_WRITE_COUNTER)}-{_uuid.uuid4().hex[:8]}"
    return f"part-{token}-{{i}}.parquet"


def write_parquet(
    records: Sequence[dict[str, Any]],
    out_dir: str,
    cfg: FusionConfig | None = None,
    basename_template: str | None = None,
) -> int:
    """Append records to a hive-partitioned Parquet dataset.

    Partitioning is ``segment_bucket=<crc32(segment_id) % N>/camera=<CAM>`` with
    zstd compression.  Repeated calls *accumulate* files (existing data is left
    alone), which is what lets :func:`run_batch` stream the output in
    bounded-memory waves instead of holding the whole dataset in RAM.
    """
    import pyarrow.dataset as ds

    if not records:
        return 0
    table = records_to_table(records)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    ds.write_dataset(
        table,
        base_dir=out_dir,
        format="parquet",
        partitioning=ds.partitioning(partition_schema(), flavor="hive"),
        file_options=ds.ParquetFileFormat().make_write_options(compression="zstd", compression_level=9),
        existing_data_behavior="overwrite_or_ignore",
        basename_template=basename_template or _unique_basename_template(),
        max_rows_per_file=200_000,
        max_rows_per_group=100_000,
    )
    _ = cfg  # accepted for symmetry with the other pipeline entry points
    return len(records)


def dataset_size_bytes(path: str) -> int:
    """Total size of every file under ``path`` (the Parquet dataset on disk)."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            fp = os.path.join(dirpath, name)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def count_parquet_files(path: str) -> int:
    """Number of ``*.parquet`` files under ``path``."""
    total = 0
    for _dirpath, _dirnames, filenames in os.walk(path):
        total += sum(1 for f in filenames if f.endswith(".parquet"))
    return total


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------
@dataclass
class PipelineResult:
    """Everything :func:`run_batch` learned about one run."""

    stats: dict[str, Any]
    failures: list[dict[str, Any]] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)


def _peak_rss_mb() -> float:
    """Peak resident set size of this process, in MiB, normalised across platforms."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if platform.system() == "Darwin" else raw / 1024.0


def _children_peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return raw / (1024.0 * 1024.0) if platform.system() == "Darwin" else raw / 1024.0


def _iter_serial_backend(paths: list[str], cfg: FusionConfig, progress: bool) -> Iterable:
    for i, path in enumerate(paths, start=1):
        try:
            records = process_segment(path, cfg)
            if progress:
                print(f"  [{i}/{len(paths)}] {os.path.basename(path)}: {len(records)} records", flush=True)
            yield path, records, None
        except Exception as exc:  # noqa: BLE001 - one bad segment must not kill the run
            if progress:
                print(f"  [{i}/{len(paths)}] {os.path.basename(path)}: FAILED ({exc})", flush=True)
            yield path, None, f"{type(exc).__name__}: {exc}"


def _iter_process_backend(paths: list[str], cfg: FusionConfig, workers: int, progress: bool) -> Iterable:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_segment, p, cfg): p for p in paths}
        for done, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            try:
                records = future.result()
                if progress:
                    print(f"  [{done}/{len(paths)}] {os.path.basename(path)}: {len(records)} records", flush=True)
                yield path, records, None
            except Exception as exc:  # noqa: BLE001
                if progress:
                    print(f"  [{done}/{len(paths)}] {os.path.basename(path)}: FAILED ({exc})", flush=True)
                yield path, None, f"{type(exc).__name__}: {exc}"


def _iter_ray_backend(paths: list[str], cfg: FusionConfig, workers: int, progress: bool) -> Iterable:
    """Yield results using Ray; the import is lazy so Ray stays optional."""
    try:
        import ray
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "backend='ray' requires the ray package (`pip install ray`); use backend='process' instead"
        ) from exc

    if not ray.is_initialized():  # pragma: no cover - requires ray
        ray.init(num_cpus=workers, include_dashboard=False, logging_level="ERROR")
    remote = ray.remote(process_segment)
    pending = {remote.remote(path, cfg): path for path in paths}
    done = 0
    while pending:  # pragma: no cover - requires ray
        ready, _ = ray.wait(list(pending.keys()), num_returns=1)
        for ref in ready:
            path = pending.pop(ref)
            done += 1
            try:
                records = ray.get(ref)
                if progress:
                    print(f"  [{done}/{len(paths)}] {os.path.basename(path)}: {len(records)} records", flush=True)
                yield path, records, None
            except Exception as exc:  # noqa: BLE001
                if progress:
                    print(f"  [{done}/{len(paths)}] {os.path.basename(path)}: FAILED ({exc})", flush=True)
                yield path, None, f"{type(exc).__name__}: {exc}"


def run_batch(
    reader: Any,
    cfg: FusionConfig | None = None,
    workers: int | None = None,
    backend: str = "process",
    out_dir: str | None = None,
    progress: bool = True,
    flush_every: int = 32,
    limit: int | None = None,
) -> PipelineResult:
    """Process many segments in parallel and (optionally) write partitioned Parquet.

    Parameters
    ----------
    reader
        A :class:`~lcmf.readers.base.LogReader` (its ``root`` attribute is used to
        hand plain paths to the workers) or a dataset root path.
    cfg
        Pipeline configuration.
    workers
        Pool size; defaults to ``os.cpu_count()``.
    backend
        ``"process"`` (default), ``"ray"`` (lazy import) or ``"serial"``.
    out_dir
        When given, records are flushed to a hive-partitioned Parquet dataset
        every ``flush_every`` segments, keeping memory bounded.
    limit
        Process only the first ``limit`` segments (used by the speedup benchmark).

    Returns
    -------
    PipelineResult
        Aggregate statistics, a per-segment failure report and -- when
        ``out_dir`` is ``None`` -- the collected records.
    """
    cfg = cfg or FusionConfig()
    root = getattr(reader, "root", reader)
    if hasattr(reader, "list_segments"):
        segment_ids = list(reader.list_segments())
    else:
        segment_ids = sorted(d for d in os.listdir(root) if d.startswith("seg_"))
    if limit is not None:
        segment_ids = segment_ids[:limit]
    paths = [os.path.join(root, s) for s in segment_ids]

    if backend == "serial":
        workers = 1
    elif workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))

    failures: list[dict[str, Any]] = []
    collected: list[dict[str, Any]] = []
    pending_flush: list[dict[str, Any]] = []
    segments_ok = 0
    segments_since_flush = 0
    points_total = 0
    frames_total = 0
    written = 0

    if backend == "serial":
        iterator: Iterable = _iter_serial_backend(paths, cfg, progress)
    elif backend == "process":
        iterator = _iter_process_backend(paths, cfg, workers, progress)
    elif backend == "ray":
        iterator = _iter_ray_backend(paths, cfg, workers, progress)
    else:
        raise ValueError(f"unknown backend {backend!r}; expected 'serial', 'process' or 'ray'")

    t0 = time.perf_counter()
    for path, records, error in iterator:
        if error is not None:
            failures.append({"segment": os.path.basename(path), "error": error})
            continue
        segments_ok += 1
        frames_total += len({r["frame_index"] for r in records})
        points_total += sum(r["num_points_raw"] for r in records if r["camera"] == cfg.cameras[0])

        if out_dir is None:
            collected.extend(records)
        else:
            pending_flush.extend(records)
            segments_since_flush += 1
            if segments_since_flush >= flush_every:
                written += write_parquet(pending_flush, out_dir, cfg)
                pending_flush = []
                segments_since_flush = 0

    if out_dir is not None and pending_flush:
        written += write_parquet(pending_flush, out_dir, cfg)
    wall = time.perf_counter() - t0

    n_records = written if out_dir is not None else len(collected)
    output_bytes = dataset_size_bytes(out_dir) if out_dir is not None else 0
    stats = {
        "backend": backend,
        "workers": workers,
        "segments_requested": len(paths),
        "segments_processed": segments_ok,
        "segments_failed": len(failures),
        "frames": frames_total,
        "records": n_records,
        "total_lidar_points": points_total,
        "wall_time_s": round(wall, 4),
        "frames_per_s": round(frames_total / wall, 3) if wall > 0 else 0.0,
        "records_per_s": round(n_records / wall, 3) if wall > 0 else 0.0,
        "points_per_s": round(points_total / wall, 1) if wall > 0 else 0.0,
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "children_peak_rss_mb": round(_children_peak_rss_mb(), 2),
        "output_bytes": output_bytes,
        "parquet_files": count_parquet_files(out_dir) if out_dir is not None else 0,
        "cameras_per_frame": len(cfg.cameras),
        "config": cfg.to_dict(),
    }
    if out_dir is not None:
        _write_stats(os.path.join(out_dir, "_pipeline_stats.json"), stats, failures)

    return PipelineResult(stats=stats, failures=failures, records=collected)


def _write_stats(path: str, stats: dict[str, Any], failures: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"stats": stats, "failures": failures}, fh, indent=2, default=str)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def register_cli(sub, add_common) -> None:
    """Attach the ``build`` subcommand to the main CLI parser."""
    p = sub.add_parser("build", help="batch-process segments into partitioned Parquet")
    p.add_argument("--in", dest="in_dir", required=True, help="input dataset root (e.g. data/raw)")
    p.add_argument("--out", dest="out_dir", required=True, help="output Parquet dataset directory")
    p.add_argument("--workers", type=int, default=0, help="0 = os.cpu_count()")
    p.add_argument("--backend", choices=["process", "ray", "serial"], default="process")
    p.add_argument("--limit", type=int, default=None, help="process only the first N segments")
    p.add_argument("--flush-every", type=int, default=32)
    p.add_argument("--stats-out", default=None, help="also copy the run stats JSON here")
    add_common(p)
    p.set_defaults(func=cmd_build)


def cmd_build(args) -> int:
    from .readers import open_reader

    cfg = FusionConfig()
    if args.voxel_size is not None:
        cfg.voxel_size = args.voxel_size
    if args.ground_method is not None:
        cfg.ground_method = args.ground_method

    reader = open_reader(args.in_dir)
    workers = args.workers or (os.cpu_count() or 1)
    result = run_batch(
        reader,
        cfg,
        workers=workers,
        backend=args.backend,
        out_dir=args.out_dir,
        progress=not args.quiet,
        flush_every=args.flush_every,
        limit=args.limit,
    )
    payload = {"stats": result.stats, "failures": result.failures}
    print(json.dumps(payload["stats"], indent=2))
    if args.stats_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.stats_out)), exist_ok=True)
        with open(args.stats_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
    return 0 if not result.failures else 2
