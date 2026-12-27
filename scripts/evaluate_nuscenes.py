#!/usr/bin/env python
"""Run the map-versus-sensor detector on real nuScenes scenes and check its flags.

``run`` scores every key frame of every scene and compares the flags with what the
dataset can tell us without a person: annotated barriers, cones and debris inside a
mapped lane, and whether the flagged structure stands on the mapped drivable area.

``sample`` draws a random, reproducible sample of flagged frames and renders one
sheet per case for checking by eye. ``summary`` combines both into
``results/nuscenes/summary.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from lcmf.config import FusionConfig
from lcmf.evaluate import projection_iou_from_parquet
from lcmf.fusion import transfer_boxes_to_frame
from lcmf.geometry import box_to_corners, transform_points
from lcmf.mapping import (
    detect_map_discrepancies,
    frame_map_context,
    height_above_road,
    lane_polygons,
    moving_object_boxes,
    points_in_polygon,
    summarize_discrepancies,
    transform_map_to_ego,
)
from lcmf.preprocess import ego_motion_compensate
from lcmf.readers import open_reader

RULES = ("construction_obstacle", "missing_lane", "geometry_mismatch")
OUT = "results/nuscenes"
VERDICTS = os.path.join(OUT, "manual_check.json")
#: Annotated things that block a lane and that no map would contain.
OBSTACLES = ("movable_object.",)


def in_any(xy: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    """Which points lie in at least one polygon."""
    inside = np.zeros(len(xy), dtype=bool)
    for polygon in polygons:
        inside |= points_in_polygon(xy, polygon)
    return inside


def on_drivable_area(xy: Any, areas: list[list[np.ndarray]]) -> bool:
    """Whether a point is on the mapped drivable area, holes excluded."""
    point = np.asarray(xy, dtype=np.float64).reshape(1, 2)
    return any(sum(points_in_polygon(point, r)[0] for r in rings) % 2 for rings in areas)


class Scene:
    """One scene with everything the checks need, in the ego frame of each key frame."""

    def __init__(self, root: str, segment_id: str, cfg: FusionConfig) -> None:
        self.cfg = cfg
        self.reader = open_reader(root)
        self.data = self.reader.read_segment(segment_id)
        self.name = self.data.metadata["scene_name"]
        self.drivable = self.reader.drivable_area(segment_id)

    def frame(self, index: int, history: list[float]) -> dict[str, Any]:
        """Detector output and evidence for one key frame."""
        frame, tree, cfg = self.data.frames[index], self.data.tree, self.cfg
        lidar = frame.lidar_name()
        pts = ego_motion_compensate(
            self.reader.read_lidar(frame, lidar),
            self.data.ego_poses,
            frame.timestamp,
            tree,
            lidar_frame=lidar,
        )
        boxes = transfer_boxes_to_frame(frame.annotations, tree, "global", "ego", frame.timestamp)
        ctx = frame_map_context(frame, tree, self.data.map, cfg=cfg)
        map_ego = transform_map_to_ego(self.data.map, tree, frame.timestamp)
        run_cfg = FusionConfig()
        run_cfg.extra = {
            "exclude_boxes": moving_object_boxes(boxes, cfg),
            "lateral_offset": ctx["lateral_offset_m"],
            "history": history,
        }
        records = detect_map_discrepancies(pts, map_ego, run_cfg)
        return {
            "frame": frame,
            "points": pts,
            "height": height_above_road(pts, cfg),
            "boxes": boxes,
            "context": ctx,
            "map": map_ego,
            "records": {r["type"]: r for r in records},
            "decision": summarize_discrepancies(records, cfg),
        }

    def drivable_ego(self, frame) -> list[list[np.ndarray]]:
        to_ego = self.data.tree.lookup("global", "ego", frame.timestamp)
        return [[transform_points(to_ego, r)[:, :2] for r in rings] for rings in self.drivable]


def obstacles_in_lanes(found: dict[str, Any], cfg: FusionConfig) -> list[dict[str, Any]]:
    """Annotated obstacles standing in a mapped lane that the LiDAR can see."""
    lanes = [polygon for _id, polygon in lane_polygons(found["map"])]
    out = []
    for box in found["boxes"]:
        seen = box.source.num_lidar_points
        top = float(box.center[2] + box.size[2] / 2.0)
        if not box.category.startswith(OBSTACLES) or top <= cfg.drivable_height_m or seen < 1:
            continue
        if in_any(np.asarray(box.center[:2]).reshape(1, 2), lanes)[0]:
            out.append({"category": box.category, "points": int(seen), "range_m": box.range_m})
    return out


def nearest_annotation(found: dict[str, Any], xy: list[float], reach: float = 3.0) -> str:
    """Category of the closest annotated object to a flagged cluster, or an empty string."""
    best = ("", reach)
    for box in found["boxes"]:
        d = float(np.linalg.norm(np.asarray(box.center[:2]) - xy))
        if d < best[1]:
            best = (box.category, d)
    return best[0]


def height_evidence(pts: np.ndarray, height: np.ndarray, xy: list[float], floor: float) -> str:
    """What the returns within 3 m of a flagged cluster look like in height above the road.

    ``flat surface``: every return, low ones included, lies in one thin sheet, which is
    how a road that climbs away from the car looks. ``overhead``: the raised returns are
    mostly above vehicle height, as with tree canopy.
    """
    z = height[np.linalg.norm(pts[:, :2] - xy, axis=1) < 3.0]
    raised = z[z > floor]
    if raised.size and np.median(raised) > 2.5:
        return "overhead"
    if z.size and np.percentile(z, 95) - np.percentile(z, 5) < 0.35:
        return "flat surface"
    return "other"


def score_scene(job: tuple[str, str]) -> list[dict[str, Any]]:
    root, segment_id = job
    cfg = FusionConfig()
    scene = Scene(root, segment_id, cfg)
    rows, history = [], []
    for index in range(len(scene.data.frames)):
        found = scene.frame(index, history)
        history.append(found["context"]["lateral_offset_m"])
        flagged, score, kind = found["decision"]
        obstacles = obstacles_in_lanes(found, cfg)
        drivable = scene.drivable_ego(found["frame"])
        row = {
            "scene": scene.name,
            "frame": index,
            "flagged": flagged,
            "score": round(score, 3),
            "type": kind if flagged else "none",
            "obstacles_in_lanes": len(obstacles),
            "obstacle_points": max((o["points"] for o in obstacles), default=0),
            "ego_on_drivable_area": on_drivable_area((0, 0), drivable),
            "ego_in_mapped_lane": bool(
                in_any(np.zeros((1, 2)), [p for _i, p in lane_polygons(found["map"])])[0]
            ),
            "rules": {},
        }
        for rule, record in found["records"].items():
            entry: dict[str, Any] = {"score": round(record["score"], 3)}
            centre = record["details"].get("center_xy")
            if centre:
                entry["center_xy"] = centre
                entry["range_m"] = record["details"]["range_m"]
                entry["on_drivable_area"] = on_drivable_area(centre, drivable)
                entry["nearest_annotation"] = nearest_annotation(found, centre)
                floor = cfg.drivable_height_m
                if rule == "missing_lane":
                    floor = cfg.structure_height_band[0]
                entry["height"] = height_evidence(
                    found["points"], found["height"], centre, floor
                )
            else:
                entry["lateral_offset_m"] = round(record["details"]["lateral_offset_m"], 2)
            row["rules"][rule] = entry
        rows.append(row)
    return rows


def run(root: str, workers: int) -> None:
    jobs = [(root, s) for s in open_reader(root).list_segments()]
    with ProcessPoolExecutor(workers) as pool:
        rows = [row for scene in pool.map(score_scene, jobs) for row in scene]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "frames.json"), "w", encoding="utf-8") as fh:
        fh.write("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    print(len(rows), "frames", collections.Counter(r["type"] for r in rows))


def load_rows() -> list[dict[str, Any]]:
    with open(os.path.join(OUT, "frames.json"), encoding="utf-8") as fh:
        return json.load(fh)


def draw_sample(rows: list[dict[str, Any]], per_rule: int, seed: int) -> list[tuple[str, dict]]:
    """Random frames per rule, taken evenly over the scenes where the rule fired."""
    rng = np.random.default_rng(seed)
    cfg = FusionConfig()
    picked = []
    for rule in RULES:
        by_scene = collections.defaultdict(list)
        for row in rows:
            if row["rules"].get(rule, {}).get("score", 0.0) > cfg.discrepancy_threshold:
                by_scene[row["scene"]].append(row)
        queues = [list(rng.permutation(len(v))) for v in by_scene.values()]
        groups, taken = list(by_scene.values()), []
        while len(taken) < per_rule and any(queues):
            for k in rng.permutation(len(groups)):
                if queues[k] and len(taken) < per_rule:
                    taken.append(groups[k][queues[k].pop()])
        picked += [(rule, row) for row in taken]
    return picked


def render(scene: Scene, rule: str, row: dict[str, Any], path: str) -> None:
    """Front cameras with the flagged spot marked, next to a bird's-eye view."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from lcmf.fusion import make_camera_projector

    history = [
        frame_map_context(scene.data.frames[j], scene.data.tree, scene.data.map)["lateral_offset_m"]
        for j in range(max(0, row["frame"] - 5), row["frame"])
    ]
    found = scene.frame(row["frame"], history)
    frame, centre = found["frame"], row["rules"][rule].get("center_xy")
    fig = plt.figure(figsize=(17, 9))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.5])
    pts = found["points"]
    for k, camera in enumerate(("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")):
        ax = fig.add_subplot(grid[0, k])
        image = cv2.imread(frame.sensors[camera].path)[:, :, ::-1]
        ax.imshow(image)
        if centre:
            raised = (found["height"] > 0.3) & (found["height"] <= scene.cfg.obstacle_top_m)
            near = pts[(np.linalg.norm(pts[:, :2] - centre, axis=1) < 3.0) & raised]
            calib = scene.data.calibrations[camera]
            projector = make_camera_projector(
                scene.data.tree, camera, calib.intrinsics, (calib.width, calib.height),
                frame.timestamp, camera_timestamp=frame.sensors[camera].timestamp,
            )
            uv, _depth, mask = projector.project(near)
            ax.scatter(uv[mask, 0], uv[mask, 1], s=5, c="red")
        ax.set_xlim(0, 1600)
        ax.set_ylim(900, 0)
        ax.set_title(camera, fontsize=8)
        ax.axis("off")
    for k, reach in enumerate((45.0, 15.0)):
        ax = fig.add_subplot(grid[1, k])
        mid = np.zeros(2) if k == 0 or not centre else np.asarray(centre)
        for rings in scene.drivable_ego(frame):
            for depth, ring in enumerate(rings):
                ax.fill(ring[:, 0], ring[:, 1], color="0.88" if depth == 0 else "white")
        for _id, polygon in lane_polygons(found["map"]):
            ax.plot(*np.vstack([polygon, polygon[:1]]).T, c="tab:blue", lw=0.6)
        high = pts[(found["height"] > 0.4) & (found["height"] <= scene.cfg.obstacle_top_m)]
        ax.scatter(high[:, 0], high[:, 1], s=1, c="k")
        for box in found["boxes"]:
            corners = box_to_corners(box.center, box.size, box.yaw)[:, :2]
            hull = cv2.convexHull(corners.astype(np.float32))[:, 0]
            colour = "tab:orange" if box.category.startswith(OBSTACLES) else "tab:green"
            ax.plot(*np.vstack([hull, hull[:1]]).T, c=colour, lw=1)
        ax.plot(0, 0, "r^")
        if centre:
            ax.add_patch(plt.Circle(centre, 3.0, fill=False, color="red"))
        ax.set_xlim(mid[0] - reach, mid[0] + reach)
        ax.set_ylim(mid[1] - reach, mid[1] + reach)
        ax.set_aspect("equal")
    ax = fig.add_subplot(grid[1, 2])
    ax.axis("off")
    text = [f"{row['scene']} frame {row['frame']}", rule] + [
        f"{k}: {v}" for k, v in row["rules"][rule].items()
    ] + [f"offsets: {[round(h, 1) for h in history]}", f"in lane: {row['ego_in_mapped_lane']}"]
    ax.text(0, 0.9, "\n".join(text), va="top", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def sample(root: str, per_rule: int, seed: int, image_dir: str) -> None:
    picked = draw_sample(load_rows(), per_rule, seed)
    os.makedirs(image_dir, exist_ok=True)
    reader = open_reader(root)
    ids = {reader.segment_name(s): s for s in reader.list_segments()}
    scenes: dict[str, Scene] = {}
    cases = []
    for number, (rule, row) in enumerate(picked):
        if row["scene"] not in scenes:
            scenes[row["scene"]] = Scene(root, ids[row["scene"]], FusionConfig())
        render(scenes[row["scene"]], rule, row, os.path.join(image_dir, f"case_{number:02d}.png"))
        cases.append({"case": number, "rule": rule, "scene": row["scene"], "frame": row["frame"]})
    with open(os.path.join(image_dir, "cases.json"), "w", encoding="utf-8") as fh:
        json.dump(cases, fh, indent=1)
    print(len(cases), "cases in", image_dir)


def ratio(hits: int, total: int) -> dict[str, Any]:
    return {"hits": hits, "of": total, "share": round(hits / total, 3) if total else None}


def summary(processed: str) -> None:
    cfg = FusionConfig()
    rows = load_rows()

    def fired(row: dict[str, Any], rule: str) -> bool:
        return row["rules"].get(rule, {}).get("score", 0.0) > cfg.discrepancy_threshold

    out: dict[str, Any] = {
        "frames": len(rows),
        "scenes": len({r["scene"] for r in rows}),
        "flagged_frames": ratio(sum(r["flagged"] for r in rows), len(rows)),
        "rules": {},
    }
    for rule in RULES:
        hits = [r for r in rows if fired(r, rule)]
        entry: dict[str, Any] = {"fired": ratio(len(hits), len(rows))}
        clusters = [r["rules"][rule] for r in hits if "center_xy" in r["rules"][rule]]
        if clusters:
            entry["strongest_cluster_on_drivable_area"] = ratio(
                sum(c["on_drivable_area"] for c in clusters), len(clusters)
            )
            entry["height_evidence"] = dict(
                collections.Counter(c["height"] for c in clusters).most_common()
            )
            entry["nearest_annotation"] = dict(
                collections.Counter(c["nearest_annotation"] or "none" for c in clusters).most_common()
            )
        out["rules"][rule] = entry
    # Occupancy rule against annotated obstacles standing in mapped lanes.
    visible = [r["obstacle_points"] >= cfg.drivable_min_points for r in rows]
    flag = [fired(r, "construction_obstacle") for r in rows]
    tp = sum(a and b for a, b in zip(visible, flag, strict=True))
    out["occupancy_vs_annotated_obstacles"] = {
        "frames_with_obstacle": ratio(sum(visible), len(rows)),
        "precision": ratio(tp, sum(flag)),
        "recall": ratio(tp, sum(visible)),
    }
    out["geometry_mismatch_while_in_mapped_lane"] = ratio(
        sum(r["ego_in_mapped_lane"] for r in rows if fired(r, "geometry_mismatch")),
        sum(fired(r, "geometry_mismatch") for r in rows),
    )
    if os.path.isdir(processed):
        out["projection_iou"] = {}
        for camera in cfg.cameras:
            iou = projection_iou_from_parquet(processed, camera)
            ten = iou["iou_with_at_least_10_points"]
            out["projection_iou"][camera] = {
                "objects": iou["num_objects"],
                "median_iou": round(iou["median_iou"], 3),
                "objects_with_10_points": ten["num_objects"],
                "median_iou_with_10_points": round(ten["median_iou"], 3),
            }
    if os.path.exists(VERDICTS):
        with open(VERDICTS, encoding="utf-8") as fh:
            checked = json.load(fh)["cases"]
        out["manual_check"] = {}
        for rule in RULES:
            mine = [c for c in checked if c["rule"] == rule]
            out["manual_check"][rule] = {
                "precision": ratio(sum(c["correct"] for c in mine), len(mine)),
                "causes": dict(collections.Counter(c["cause"] for c in mine).most_common()),
            }
        out["manual_check"]["all"] = ratio(sum(c["correct"] for c in checked), len(checked))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "sample", "summary"])
    parser.add_argument("--dataroot", default="data/nuscenes")
    parser.add_argument("--processed", default="data/processed_nuscenes")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-rule", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-dir", default="data/nuscenes_check")
    args = parser.parse_args()
    if args.command == "run":
        run(args.dataroot, args.workers)
    elif args.command == "sample":
        sample(args.dataroot, args.per_rule, args.seed, args.image_dir)
    else:
        summary(args.processed)


if __name__ == "__main__":
    main()
