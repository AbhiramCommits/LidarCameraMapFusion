"""``python -m lcmf.cli`` -- the command line interface for the whole pipeline.

Subcommands (added across the project's build steps)::

    fuse-frame   run the full chain on a single (frame, camera) and print counts
    build        batch-process many segments into partitioned Parquet
    query        run the named DuckDB analytical queries
    slice        export a filtered frame manifest for training/simulation
    qa           render projection overlays, BEV images and contact sheets
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any

from .config import FusionConfig

__all__ = ["main", "build_parser", "cmd_fuse_frame", "fuse_frame"]


# ---------------------------------------------------------------------------
# Single-frame fusion
# ---------------------------------------------------------------------------
def fuse_frame(
    segment_path: str,
    frame_index: int,
    camera: str,
    cfg: FusionConfig | None = None,
    with_map: bool = False,
) -> dict[str, Any]:
    """Run preprocess -> projection -> association (-> map join) on one frame.

    Returns a JSON-serialisable dict of stage counts and per-object aggregates.
    This is the function both the ``fuse-frame`` CLI and the QA renderers use, so
    the printed counts and the rendered overlays always agree.
    """
    from .fusion import (
        associate_points_to_boxes,
        make_camera_projector,
        per_object_features,
        transfer_boxes_to_frame,
    )
    from .preprocess import ego_motion_compensate, remove_ground, voxel_downsample
    from .readers import open_reader

    cfg = cfg or FusionConfig()
    segment_path = os.path.abspath(segment_path)
    root, seg_id = os.path.dirname(segment_path), os.path.basename(segment_path)
    reader = open_reader(root)
    data = reader.read_segment(seg_id)
    frame = data.get_frame(frame_index)
    calib = data.calibrations[camera]
    if not calib.is_camera:
        raise ValueError(f"{camera!r} is not a camera sensor")
    K = calib.intrinsics
    image_size = (int(calib.width), int(calib.height))

    lidar_name = frame.lidar_name()
    pts_raw = reader.read_lidar(frame, lidar_name)

    pts_voxel = voxel_downsample(pts_raw, cfg.voxel_size)
    pts_ego = ego_motion_compensate(
        pts_voxel, data.ego_poses, frame.timestamp, data.tree, lidar_frame=lidar_name
    )
    # The discrepancy detector needs the full angular resolution: point-count
    # evidence is what distinguishes an obstacle from an empty lane, and voxel
    # downsampling would throw away ~60% of that evidence at range.
    pts_ego_full = ego_motion_compensate(
        pts_raw, data.ego_poses, frame.timestamp, data.tree, lidar_frame=lidar_name
    )

    keep_mask = remove_ground(
        pts_ego,
        cfg.ground_z_threshold if cfg.ground_method == "z" else None,
        method=cfg.ground_method,
        distance_threshold=cfg.ground_distance_threshold,
        num_iterations=cfg.ground_ransac_iterations,
    )

    projector = make_camera_projector(
        data.tree,
        camera,
        K,
        image_size,
        frame.timestamp,
        min_depth=cfg.min_depth,
        max_depth=cfg.max_depth,
        camera_timestamp=frame.sensors[camera].timestamp,
    )
    uv, depth, frustum_mask = projector.project(pts_ego)

    boxes_ego = transfer_boxes_to_frame(frame.annotations, data.tree, "global", "ego", frame.timestamp)
    assoc = associate_points_to_boxes(pts_ego, boxes_ego)
    features = per_object_features(boxes_ego, assoc, projector=projector, points_ego=pts_ego)

    summary: dict[str, Any] = {
        "segment": seg_id,
        "frame": frame_index,
        "timestamp": frame.timestamp,
        "camera": camera,
        "config": {
            "voxel_size": cfg.voxel_size,
            "ground_method": cfg.ground_method,
            "min_depth": cfg.min_depth,
            "max_depth": cfg.max_depth,
        },
        "stages": {
            "num_points_raw": int(pts_raw.shape[0]),
            "num_points_voxel": int(pts_voxel.shape[0]),
            "num_points_motion_compensated": int(pts_ego.shape[0]),
            "num_points_non_ground": int(keep_mask.sum()),
            "num_points_in_frustum": int(frustum_mask.sum()),
            "num_points_associated": int((assoc[1] >= 0).sum()),
        },
        "objects": {
            "num_annotations": len(boxes_ego),
            "num_with_lidar_points": int(sum(1 for f in features if f["num_lidar_points"] > 0)),
            "num_visible_in_camera": int(sum(1 for f in features if f["visible"])),
        },
        "per_object": [
            {
                "track_id": f["track_id"],
                "category": f["category"],
                "num_lidar_points": f["num_lidar_points"],
                "range_m": round(f["range_m"], 3),
                "mean_depth": round(f["mean_depth"], 3),
                "visible": f["visible"],
                "bbox2d": None if f["bbox2d"] is None else [round(v, 1) for v in f["bbox2d"]],
                "occlusion_ratio": round(f["occlusion_ratio"], 3),
            }
            for f in features
        ],
        "_arrays": {
            "pts_ego": pts_ego,
            "frustum_mask": frustum_mask,
            "uv": uv,
            "depth": depth,
            "boxes_ego": boxes_ego,
            "features": features,
            "projector": projector,
            "data": data,
            "frame": frame,
            "cfg": cfg,
        },
    }

    if with_map:
        from .mapping import (
            detect_map_discrepancies,
            frame_map_context,
            moving_object_boxes,
            summarize_discrepancies,
            transform_map_to_ego,
        )

        log_map = data.map
        map_ego = transform_map_to_ego(log_map, data.tree, frame.timestamp, frame_index=frame_index)
        # Rule (c) is defined over consecutive frames, so feed it the recent lane
        # offsets of the preceding frames rather than an empty history.
        window = max(0, cfg.geometry_consecutive_frames - 1)
        history = [
            frame_map_context(data.frames[j], data.tree, log_map, cfg=cfg)["lateral_offset_m"]
            for j in range(max(0, frame_index - window), frame_index)
        ]
        ctx = frame_map_context(frame, data.tree, log_map, points_ego=pts_ego, cfg=cfg)

        detector_cfg = copy.deepcopy(cfg)
        detector_cfg.extra["exclude_boxes"] = moving_object_boxes(boxes_ego, cfg)
        detector_cfg.extra["lateral_offset"] = ctx["lateral_offset_m"]
        detector_cfg.extra["history"] = history
        records = detect_map_discrepancies(pts_ego_full, map_ego, detector_cfg)
        flagged, score, dtype = summarize_discrepancies(records, cfg)

        ctx["history_lateral_offsets_m"] = [round(v, 3) for v in history]
        summary["map_context"] = ctx
        summary["discrepancy"] = {
            "flag": flagged,
            "score": round(float(score), 4),
            "type": dtype,
            "threshold": cfg.discrepancy_threshold,
            "records": [
                {"type": r["type"], "score": round(float(r["score"]), 4), "details": r["details"]}
                for r in records
            ],
        }
        summary["_arrays"]["map_ego"] = map_ego

    return summary


def _strip_internal(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    """Add the options every subcommand shares, skipping any it already declares.

    Idempotence matters because some subcommands (``query``, ``slice``) define
    their own ``--json-out`` with a slightly different meaning.
    """
    existing = {opt for action in parser._actions for opt in action.option_strings}
    common = [
        (("--voxel-size",), {"type": float, "default": None, "help": "voxel edge length in metres"}),
        (("--ground-method",), {"choices": ["ransac", "z"], "default": None}),
        (("--json-out",), {"default": None, "help": "also write the summary JSON to this path"}),
        (("--quiet",), {"action": "store_true"}),
    ]
    for option_strings, kwargs in common:
        if any(opt in existing for opt in option_strings):
            continue
        parser.add_argument(*option_strings, **kwargs)


def cmd_fuse_frame(args: argparse.Namespace) -> int:
    cfg = FusionConfig()
    if args.voxel_size is not None:
        cfg.voxel_size = args.voxel_size
    if args.ground_method is not None:
        cfg.ground_method = args.ground_method

    summary = fuse_frame(args.segment, args.frame, args.camera, cfg, with_map=args.with_map)
    payload = _strip_internal(summary)
    text = json.dumps(payload, indent=2)
    if not args.quiet:
        print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return 0


def _parse_frames(spec: str) -> list[int]:
    out: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(chunk))
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lcmf.cli",
        description="LidarCameraMapFusion command line interface.",
    )
    parser.add_argument("--version", action="store_true", help="print the installed version and exit")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("fuse-frame", help="run the full chain on a single frame and print stage counts")
    p.add_argument("--segment", required=True, help="path to a generated segment directory")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--camera", default="CAM_FRONT")
    p.add_argument("--with-map", action="store_true", help="also print map context and discrepancy scores")
    _add_common(p)
    p.set_defaults(func=cmd_fuse_frame)

    register_extended_subcommands(sub, _add_common)
    return parser


def register_extended_subcommands(sub, add_common) -> None:
    """Hook point for the subcommands introduced in later build steps.

    Imported lazily and defensively so that ``lcmf.cli`` stays importable (and the
    single-frame path keeps working) while the rest of the pipeline is still
    being built out.
    """
    try:
        from . import pipeline  # noqa: F401
    except Exception:  # pragma: no cover - during incremental builds
        return
    if hasattr(pipeline, "register_cli"):
        pipeline.register_cli(sub, add_common)
    try:
        from . import query as query_mod
    except Exception:  # pragma: no cover
        return
    if hasattr(query_mod, "register_cli"):
        query_mod.register_cli(sub, add_common)
    try:
        from . import qa as qa_mod
    except Exception:  # pragma: no cover
        return
    if hasattr(qa_mod, "register_cli"):
        qa_mod.register_cli(sub, add_common)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        from . import __version__

        print(__version__)
        return 0
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
