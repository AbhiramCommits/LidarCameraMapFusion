"""Visual QA renderers: projection overlays, BEV images and contact sheets.

Everything is drawn with OpenCV so that the QA stage adds no new heavyweight
dependency.  The renderers consume the dict returned by
:func:`lcmf.cli.fuse_frame` (which carries the intermediate arrays under its
private ``_arrays`` key), so what you see on the image is exactly what the
pipeline computed -- there is no second, subtly different code path.

Colour conventions
------------------
* projection overlay -- LiDAR points are depth-coloured (blue near, red far),
  annotated boxes are drawn as yellow wireframes with green 2D boxes
* BEV -- ground grey, above-ground points viridis-ish, annotated boxes green,
  ego is a chevron at the origin, discrepancy evidence is bright red
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

__all__ = [
    "cameras_palette",
    "camera_canvas",
    "render_projection_overlay",
    "render_bev",
    "render_contact_sheet",
    "render_segment_frames",
    "register_cli",
    "cmd_qa",
]

#: Box edge order matching :func:`lcmf.geometry.box_to_corners`.
_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

_CATEGORY_COLORS = {
    "vehicle": (60, 220, 60),
    "human": (60, 200, 255),
}


def cameras_palette(n: int) -> list[tuple[int, int, int]]:
    """A small, readable BGR palette for multi-camera contact sheets."""
    base = [(60, 60, 230), (60, 220, 60), (230, 140, 30), (200, 60, 200), (60, 200, 255)]
    return [base[i % len(base)] for i in range(n)]


def _category_color(category: str) -> tuple[int, int, int]:
    for key, color in _CATEGORY_COLORS.items():
        if key in category:
            return color
    return (200, 200, 200)


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], color) -> None:
    """Draw readable text with a dark outline so it survives on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Synthetic camera background
# ---------------------------------------------------------------------------
def camera_canvas(width: int, height: int, horizon: float = 0.44) -> np.ndarray:
    """A neutral sky/ground canvas standing in for the real camera image.

    The synthetic logs do not ship rendered photographs (the scene is analytic
    geometry, not textured meshes), so the QA overlay is drawn on a neutral
    gradient.  It gives the projected points and boxes a legible background
    without pretending to be sensor imagery.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    h = int(np.clip(horizon, 0.0, 1.0) * height)

    sky_top = np.array([90, 78, 66], dtype=np.float32)
    sky_bottom = np.array([176, 168, 158], dtype=np.float32)
    alpha = np.linspace(0.0, 1.0, max(h, 1), dtype=np.float32)[:, None]
    img[:h] = (sky_top[None, :] * (1 - alpha) + sky_bottom[None, :] * alpha).astype(np.uint8)[:, None, :]

    ground_top = np.array([92, 92, 90], dtype=np.float32)
    ground_bottom = np.array([38, 38, 38], dtype=np.float32)
    g = height - h
    beta = np.linspace(0.0, 1.0, max(g, 1), dtype=np.float32)[:, None]
    img[h:] = (ground_top[None, :] * (1 - beta) + ground_bottom[None, :] * beta).astype(np.uint8)[:, None, :]

    cv2.line(img, (0, h), (width, h), (150, 150, 150), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Projection overlay
# ---------------------------------------------------------------------------
def render_projection_overlay(summary: dict[str, Any], camera: str | None = None) -> np.ndarray:
    """Depth-coloured LiDAR points + 3D box wireframes + 2D boxes on one image.

    ``summary`` is the dict returned by :func:`lcmf.cli.fuse_frame` for a single
    (frame, camera) pair.
    """
    arrays = summary["_arrays"]
    cfg = arrays["cfg"]
    projector = arrays["projector"]
    uv = arrays["uv"]
    depth = arrays["depth"]
    mask = arrays["frustum_mask"]
    boxes = arrays["boxes_ego"]
    features = arrays["features"]

    width, height = projector.width, projector.height
    img = camera_canvas(width, height)

    keep = mask & np.isfinite(uv).all(axis=1)
    if keep.any():
        sel = np.flatnonzero(keep)
        order = np.argsort(-depth[sel])  # far first so near points sit on top
        sel = sel[order]
        d = np.clip((depth[sel] - cfg.min_depth) / max(1e-6, cfg.max_depth - cfg.min_depth), 0.0, 1.0)
        colors = cv2.applyColorMap((d * 255.0).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        pixels = np.round(uv[sel]).astype(np.int32)
        for (px, py), color in zip(pixels, colors, strict=True):
            cv2.circle(img, (int(px), int(py)), 1, (int(color[0]), int(color[1]), int(color[2])), -1)

    # 3D wireframes + 2D boxes for the annotated objects.
    for box, feat in zip(boxes, features, strict=True):
        from .geometry import box_to_corners

        corners = box_to_corners(box.center, box.size, box.yaw)
        cuv, cdepth = projector.project_corners(corners)
        valid = np.isfinite(cuv).all(axis=1) & (cdepth > cfg.min_depth)
        if valid.any():
            pts_px = np.round(cuv).astype(np.int32)
            for a, b in _BOX_EDGES:
                if valid[a] and valid[b]:
                    cv2.line(img, tuple(pts_px[a]), tuple(pts_px[b]), (0, 220, 255), 1, cv2.LINE_AA)
        if feat["bbox2d"] is not None:
            x1, y1, x2, y2 = (int(v) for v in feat["bbox2d"])
            color = _category_color(feat["category"])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{feat['category'].split('.')[-1]} #{feat['num_lidar_points']}pts {feat['range_m']:.0f}m"
            _put_label(img, label, (x1, max(12, y1 - 4)), color)

    _put_label(img, f"{summary['segment']} f{summary['frame']:03d} {summary['camera']}", (10, 22), (255, 255, 255))
    _put_label(
        img,
        f"points in frustum {int(mask.sum())} / voxel {summary['stages']['num_points_voxel']}",
        (10, 44),
        (255, 255, 255),
    )
    if "discrepancy" in summary and summary["discrepancy"]["flag"]:
        _put_label(
            img,
            f"DISCREPANCY: {summary['discrepancy']['type']} ({summary['discrepancy']['score']:.2f})",
            (10, height - 16),
            (60, 60, 235),
        )
    return img


# ---------------------------------------------------------------------------
# Bird's-eye view
# ---------------------------------------------------------------------------
def _world_to_pixel(xy: np.ndarray, extent: float, size: int) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    scale = size / (2.0 * extent)
    px = size / 2.0 + xy[:, 0] * scale
    py = size / 2.0 - xy[:, 1] * scale
    return np.stack([px, py], axis=1)


def render_bev(
    summary: dict[str, Any],
    extent: float = 35.0,
    size: int = 900,
    highlight_evidence: bool = True,
) -> np.ndarray:
    """Top-down view: point cloud, map geometry, boxes, ego pose and evidence.

    When the frame is flagged, the unannotated above-ground returns that drove
    rule (a) are repainted bright red and the ego chevron turns red, so the
    discrepancy is visible rather than merely reported.
    """
    from .mapping import exclude_annotated_mask, lane_polygons, points_in_polygon

    arrays = summary["_arrays"]
    pts_ego = arrays["pts_ego"]
    boxes = arrays["boxes_ego"]
    cfg = arrays["cfg"]
    map_ego = arrays.get("map_ego")

    img = np.full((size, size, 3), 26, dtype=np.uint8)
    # 5 m grid
    for g in range(-int(extent), int(extent) + 1, 5):
        p0 = _world_to_pixel(np.array([[g, -extent], [g, extent]]), extent, size)
        p1 = _world_to_pixel(np.array([[-extent, g], [extent, g]]), extent, size)
        color = (60, 60, 60) if g % 10 else (90, 90, 90)
        cv2.line(img, tuple(p0[0].astype(int)), tuple(p0[1].astype(int)), color, 1)
        cv2.line(img, tuple(p1[0].astype(int)), tuple(p1[1].astype(int)), color, 1)

    # --- map ---------------------------------------------------------------
    if map_ego is not None:
        for poly in map_ego.crosswalks:
            px = _world_to_pixel(poly[:, :2], extent, size).astype(np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [px], (60, 120, 180))
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
            cv2.polylines(img, [px], True, (120, 180, 240), 1, cv2.LINE_AA)
        for poly in map_ego.intersections:
            px = _world_to_pixel(poly[:, :2], extent, size).astype(np.int32)
            cv2.polylines(img, [px], True, (160, 160, 160), 1, cv2.LINE_AA)
        for lane in map_ego.lanes:
            px = _world_to_pixel(lane[:, :2], extent, size).astype(np.int32)
            cv2.polylines(img, [px], False, (220, 200, 60), 2, cv2.LINE_AA)

    # --- point cloud -------------------------------------------------------
    inside = (np.abs(pts_ego[:, 0]) <= extent) & (np.abs(pts_ego[:, 1]) <= extent)
    if inside.any():
        ground = inside & (pts_ego[:, 2] < 0.35)
        above = inside & ~ground

        evidence = np.zeros(pts_ego.shape[0], dtype=bool)
        if highlight_evidence and map_ego is not None:
            exclude = exclude_annotated_mask(pts_ego, boxes, cfg.exclude_margin_m)
            candidate = (pts_ego[:, 2] > cfg.drivable_height_m) & ~exclude
            in_lane = np.zeros(pts_ego.shape[0], dtype=bool)
            for _lid, poly in lane_polygons(map_ego):
                in_lane |= points_in_polygon(pts_ego[:, :2], poly)
            evidence = candidate & in_lane & inside

        if ground.any():
            gp = _world_to_pixel(pts_ego[ground][:, :2], extent, size).astype(np.int32)
            for px, py in gp:
                img[int(py), int(px)] = (95, 95, 95)
        if above.any():
            z = pts_ego[above][:, 2]
            norm = np.clip((z - 0.3) / 8.0, 0.0, 1.0)
            cols = cv2.applyColorMap((norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS).reshape(-1, 3)
            ap = _world_to_pixel(pts_ego[above][:, :2], extent, size).astype(np.int32)
            for (px, py), c in zip(ap, cols, strict=True):
                img[int(py), int(px)] = (int(c[0]), int(c[1]), int(c[2]))
        if evidence.any():
            ep = _world_to_pixel(pts_ego[evidence][:, :2], extent, size).astype(np.int32)
            for px, py in ep:
                cv2.circle(img, (int(px), int(py)), 1, (40, 40, 245), -1)

    # --- annotated boxes ---------------------------------------------------
    from .geometry import box_to_corners

    for box, feat in zip(boxes, arrays["features"], strict=True):
        corners = box_to_corners(box.center, box.size, box.yaw)[:4]
        px = _world_to_pixel(corners[:, :2], extent, size).astype(np.int32)
        color = _category_color(feat["category"])
        cv2.polylines(img, [px], True, color, 2, cv2.LINE_AA)
        heading = corners[0] - corners[1]
        heading = heading / (np.linalg.norm(heading) or 1.0)
        c = _world_to_pixel(box.center[:2].reshape(1, 2), extent, size)[0]
        tip = c + heading[:2] * 12.0
        cv2.line(img, (int(c[0]), int(c[1])), (int(tip[0]), int(tip[1])), color, 2, cv2.LINE_AA)

    # --- ego ---------------------------------------------------------------
    flagged = bool(summary.get("discrepancy", {}).get("flag", False))
    ego_color = (40, 40, 245) if flagged else (255, 255, 255)
    forward = _world_to_pixel(np.array([[0.0, 4.4]]), extent, size)[0]
    left = _world_to_pixel(np.array([[0.0, 1.9]]), extent, size)[0]
    right = _world_to_pixel(np.array([[0.0, -1.9]]), extent, size)[0]
    cv2.fillPoly(
        img,
        [np.array([forward, left, right], dtype=np.int32)],
        ego_color,
    )

    _put_label(img, f"BEV {summary['segment']} f{summary['frame']:03d}", (10, 22), (255, 255, 255))
    _put_label(img, f"extent +/-{extent:.0f} m", (10, 42), (200, 200, 200))
    if flagged:
        _put_label(
            img,
            f"FLAGGED {summary['discrepancy']['type']} score={summary['discrepancy']['score']:.2f}",
            (10, size - 14),
            (60, 60, 245),
        )
    if highlight_evidence:
        _put_label(img, "red = unannotated in-lane returns", (10, size - 34), (60, 60, 245))
    return img


# ---------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------
def render_contact_sheet(
    images: Sequence[np.ndarray],
    labels: Sequence[str] | None = None,
    cols: int = 3,
    tile: tuple[int, int] = (480, 270),
) -> np.ndarray:
    """Tile images into one grid, each scaled to ``tile`` and captioned."""
    if not images:
        raise ValueError("no images to tile")
    tw, th = tile
    rows = int(math.ceil(len(images) / cols))
    sheet = np.full((rows * th, cols * tw, 3), 18, dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized
        if labels:
            _put_label(sheet, labels[i], (c * tw + 8, r * th + 20), (255, 255, 255))
        cv2.rectangle(sheet, (c * tw, r * th), (c * tw + tw - 1, r * th + th - 1), (60, 60, 60), 1)
    return sheet


# ---------------------------------------------------------------------------
# Driver + CLI
# ---------------------------------------------------------------------------
def render_segment_frames(
    segment_path: str,
    frame_indices: Sequence[int],
    out_dir: str,
    cameras: Sequence[str] | None = None,
    cfg=None,
    extent: float = 35.0,
    make_contact_sheets: bool = True,
    verbose: bool = True,
) -> dict[str, list[str]]:
    """Render projection overlays and BEV images for a handful of frames.

    Returns ``{"overlay": [...paths], "bev": [...paths], "sheets": [...]}``.
    """
    import cv2 as _cv2

    from .cli import fuse_frame
    from .config import FusionConfig

    cfg = cfg or FusionConfig()
    cameras = list(cameras or cfg.cameras)

    # Clamp the requested frames to the segment: asking for frame 10 of a
    # 4-frame segment should render what exists rather than crash.
    from .readers.synth_reader import SynthLogReader

    segment_path = os.path.abspath(segment_path)
    reader = SynthLogReader(os.path.dirname(segment_path))
    segment = reader.read_segment(os.path.basename(segment_path))
    n_frames = len(segment.frames)
    requested = list(frame_indices)
    frame_indices = [f for f in requested if 0 <= f < n_frames]
    if not frame_indices:
        frame_indices = [0]
    if verbose and frame_indices != requested:
        print(
            f"  note: segment {segment.segment_id} has {n_frames} frames; "
            f"clamped {requested} -> {frame_indices}",
            flush=True,
        )

    os.makedirs(out_dir, exist_ok=True)
    written: dict[str, list[str]] = {"overlay": [], "bev": [], "sheets": []}
    overlay_imgs: list[np.ndarray] = []
    overlay_labels: list[str] = []
    bev_imgs: list[np.ndarray] = []
    bev_labels: list[str] = []

    for frame_index in frame_indices:
        first = True
        for camera in cameras:
            summary = fuse_frame(segment_path, frame_index, camera, cfg, with_map=True)
            overlay = render_projection_overlay(summary, camera)
            path = os.path.join(out_dir, f"overlay_{camera}_f{frame_index:03d}.png")
            _cv2.imwrite(path, overlay)
            written["overlay"].append(path)
            overlay_imgs.append(overlay)
            overlay_labels.append(f"{camera} f{frame_index}")
            if verbose:
                print(f"  wrote {path}", flush=True)
            if first:
                bev = render_bev(summary, extent=extent)
                bev_path = os.path.join(out_dir, f"bev_f{frame_index:03d}.png")
                _cv2.imwrite(bev_path, bev)
                written["bev"].append(bev_path)
                bev_imgs.append(bev)
                bev_labels.append(f"BEV f{frame_index}")
                if verbose:
                    print(f"  wrote {bev_path}", flush=True)
                first = False

    if make_contact_sheets:
        if overlay_imgs:
            sheet = render_contact_sheet(overlay_imgs, overlay_labels, cols=min(3, len(overlay_imgs)))
            p = os.path.join(out_dir, "contact_sheet_overlays.png")
            _cv2.imwrite(p, sheet)
            written["sheets"].append(p)
        if bev_imgs:
            sheet = render_contact_sheet(bev_imgs, bev_labels, cols=min(3, len(bev_imgs)), tile=(420, 420))
            p = os.path.join(out_dir, "contact_sheet_bev.png")
            _cv2.imwrite(p, sheet)
            written["sheets"].append(p)
        if verbose:
            print(f"  wrote {len(written['sheets'])} contact sheet(s)", flush=True)
    return written


def register_cli(sub, add_common) -> None:
    p = sub.add_parser("qa", help="render projection overlays, BEV images and contact sheets")
    p.add_argument("--segment", required=True, help="path to a generated segment directory")
    p.add_argument("--frames", default="0,5,10", help="comma-separated frame indices, e.g. 0,5,10")
    p.add_argument("--cameras", default=None, help="comma-separated camera channels (default: all)")
    p.add_argument("--out", default="results/qa")
    p.add_argument("--extent", type=float, default=35.0, help="BEV half-extent in metres")
    p.add_argument("--no-sheets", action="store_true")
    add_common(p)
    p.set_defaults(func=cmd_qa)


def cmd_qa(args) -> int:
    frames = [int(x) for x in args.frames.split(",") if x.strip()]
    cameras = list(args.cameras.split(",")) if args.cameras else None
    written = render_segment_frames(
        args.segment,
        frames,
        args.out,
        cameras=cameras,
        extent=args.extent,
        make_contact_sheets=not args.no_sheets,
        verbose=not args.quiet,
    )
    if args.json_out:
        import json

        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(written, fh, indent=2)
    total = sum(len(v) for v in written.values())
    print(f"wrote {total} QA image(s) to {args.out}")
    return 0
