"""CLI entry point for the synthetic nuScenes-style log generator.

The real nuScenes / Waymo archives need a licence and are far too large for CI,
so this module emits data with the *same schema shape* as nuScenes:

* ``segment.json``      -- sensor list, per-sensor calibration (translation +
  ``(w, x, y, z)`` rotation, intrinsics for cameras) and a per-frame ego pose.
* ``annotations.json``  -- per-frame 3D boxes in the **global** frame
  (``center``/``size``/``yaw``), exactly like ``sample_annotation``.
* ``map.json``          -- lane centre-lines, crosswalk polygons and intersection
  polygons in global coordinates, in the spirit of the nuScenes map expansion.
* ``discrepancy_gt.json`` -- ground truth about which frames carry an injected
  map-vs-sensor inconsistency.
* ``lidar/NNNN.npy``    -- ``(N, 5)`` float32 arrays ``[x, y, z, intensity,
  t_offset]`` expressed in the **LiDAR frame at each point's own capture time**.

The per-point ``t_offset`` is the fraction of the 0.1 s sweep at which the return
was measured.  Because each point is stored in the sensor frame *at its own
capture time*, a static structure is smeared across the sweep by the vehicle's
motion -- which is exactly what makes ego-motion compensation a meaningful
pipeline stage rather than a no-op.

Usage
-----
``python -m lcmf.synth.generate --out data/raw --segments 40 --frames-per-segment 25 --seed 7``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Scene / sensor constants
# ---------------------------------------------------------------------------
LANE_OFFSETS = (-3.5, 0.0, 3.5)
LANE_WIDTH = 3.5
SIDEWALK_LATERAL = (9.0, 12.0)  # poles
BUILDING_LATERAL = (13.0, 22.0)
SWEEP_PERIOD = 0.1  # one LiDAR revolution = 100 ms
HZ = 10.0
DT = 1.0 / HZ

#: Lateral displacement applied to the whole lane group when a
#: ``geometry_mismatch`` is injected.  It is chosen so that the *nearest* lane
#: ends up 1.8 m from the ego: the lanes sit at -3.5/0/+3.5 m, so a shift of
#: ``d`` leaves the closest centreline at ``min(|d|, |d-3.5|)`` metres.  Values
#: above 2.5 m would merely walk the neighbouring lane back on top of the ego.
GEOMETRY_SHIFT_M = 1.8

CAMERA_CHANNELS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")

#: nuScenes-style camera calibration: 1600x900, fx == fy ~= 1266 px.
_CAMERA_INTRINSICS = [
    [1266.417, 0.0, 816.267],
    [0.0, 1266.417, 491.507],
    [0.0, 0.0, 1.0],
]
_CAMERA_SIZE = (1600, 900)

#: Camera placement in the ego frame (translation) and their extra yaw/pitch
#: relative to the straight-ahead optical convention.
_CAMERA_EXTRINSICS = {
    "CAM_FRONT": {"translation": [1.70, 0.0, 1.55], "yaw": -1.0, "pitch": 0.5},
    "CAM_FRONT_LEFT": {"translation": [1.50, 0.55, 1.50], "yaw": 55.0, "pitch": 0.5},
    "CAM_FRONT_RIGHT": {"translation": [1.50, -0.55, 1.50], "yaw": -55.0, "pitch": 0.5},
}

LIDAR_TRANSLATION = [0.0, 0.0, 1.84]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class GenConfig:
    """All knobs needed to (re)generate a dataset deterministically.

    Being a plain dataclass of primitives, it pickles cleanly and can be shipped
    to worker processes.
    """

    out_dir: str = "data/raw"
    segments: int = 40
    frames_per_segment: int = 25
    seed: int = 7
    beams: int = 32
    azimuth_steps: int = 1024
    max_range: float = 80.0
    elevation_min_deg: float = -30.0
    elevation_max_deg: float = 10.0
    point_noise_sigma: float = 0.015
    inject_prob: float = 0.25
    gt_visible_range: float = 45.0
    #: Must match ``FusionConfig.geometry_offset_threshold_m`` so the injected
    #: geometry-mismatch ground truth is expressed on the detector's scale.
    geometry_offset_threshold_m: float = 1.0
    geometry_consecutive_frames: int = 3
    ignore_existing: bool = False


# ---------------------------------------------------------------------------
# Small geometry helpers (kept local so the generator has no heavy deps)
# ---------------------------------------------------------------------------
def _rz(theta: np.ndarray | float) -> np.ndarray:
    """Rotation about +z by ``theta``; supports scalar or ``(N,)`` input."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 0:
        c, s = math.cos(float(theta)), math.sin(float(theta))
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros(theta.shape + (3, 3), dtype=np.float64)
    R[..., 0, 0], R[..., 1, 1], R[..., 2, 2] = c, c, 1.0
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    return R


def _yaw_quaternion(yaw: float) -> list[float]:
    """``(w, x, y, z)`` quaternion for a pure rotation about +z."""
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _camera_to_ego_rotation(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """Rotation mapping camera-optical axes into the ego (x-fwd, y-left, z-up) frame.

    The base rotation maps the standard OpenCV optical frame (x right, y down,
    z forward) onto a forward-looking ego frame.  Extra yaw (positive = to the
    left) and pitch are then applied in the ego frame.
    """
    base = np.array(
        [
            [0.0, 0.0, 1.0],  # ego x (forward)  <- cam z
            [-1.0, 0.0, 0.0],  # ego y (left)     <- -cam x
            [0.0, -1.0, 0.0],  # ego z (up)       <- -cam y
        ],
        dtype=np.float64,
    )
    return _rz(math.radians(yaw_deg)) @ _pitch(math.radians(pitch_deg)) @ base


def _pitch(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _mat_to_tf(R: np.ndarray, t) -> list[list[float]]:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T.tolist()


# ---------------------------------------------------------------------------
# Ego trajectory
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    """Discretised but continuously-queryable ego trajectory."""

    times: np.ndarray  # (n,) seconds
    pos: np.ndarray  # (n, 3)
    heading: np.ndarray  # (n,) radians
    s: np.ndarray  # (n,) cumulative arc length

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate position and heading at arbitrary times ``t`` (vectorised).

        Position is interpolated linearly and heading linearly (the heading is a
        smooth scalar so this is exact to well under a milliradian at the 10 Hz
        sampling used here).
        """
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        px = np.interp(t, self.times, self.pos[:, 0])
        py = np.interp(t, self.times, self.pos[:, 1])
        pz = np.interp(t, self.times, self.pos[:, 2])
        hd = np.interp(t, self.times, self.heading)
        return np.stack([px, py, pz], axis=1), hd


def build_trajectory(rng: np.random.Generator, n: int, speed: float) -> Trajectory:
    """Arc-then-straight ego path with a little steering noise.

    The first half of the segment is driven at constant curvature (the "arc"),
    the second half goes straight; a small sinusoidal steering wobble keeps the
    path from being a perfect primitive.  Returns a :class:`Trajectory` sampled
    at 10 Hz.
    """
    times = np.arange(n, dtype=np.float64) * DT
    pos = np.zeros((n, 3), dtype=np.float64)
    heading = np.zeros(n, dtype=np.float64)

    start_xy = rng.uniform(-200.0, 200.0, size=2)
    pos[0, 0], pos[0, 1] = start_xy
    heading[0] = rng.uniform(0.0, 2.0 * math.pi)

    curvature = rng.uniform(0.004, 0.012) * rng.choice([-1.0, 1.0])
    arc_frames = max(2, n // 2)
    wobble_amp = rng.uniform(0.002, 0.006)
    wobble_freq = rng.uniform(0.5, 1.5)

    for k in range(1, n):
        t = times[k]
        ramp = 1.0 if k < arc_frames else 0.0
        kappa = curvature * ramp + wobble_amp * math.sin(2.0 * math.pi * wobble_freq * t)
        v = speed * (1.0 + 0.03 * math.sin(2.0 * math.pi * 0.25 * t))
        heading[k] = heading[k - 1] + kappa * v * DT
        pos[k, 0] = pos[k - 1, 0] + v * math.cos(heading[k - 1]) * DT
        pos[k, 1] = pos[k - 1, 1] + v * math.sin(heading[k - 1]) * DT

    ds = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))])
    return Trajectory(times=times, pos=pos, heading=heading, s=ds)


def path_at_s(traj: Trajectory, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length parameterisation of the trajectory with linear extrapolation.

    ``s`` is measured from the start of the segment; values outside the driven
    range are extrapolated along the end tangents so that map polylines can
    extend beyond the part of the road the ego actually covered.
    """
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    ds = traj.s
    xy = np.zeros((s.size, 2), dtype=np.float64)
    hd = np.zeros(s.size, dtype=np.float64)

    inside = (s >= ds[0]) & (s <= ds[-1])
    xy[inside, 0] = np.interp(s[inside], ds, traj.pos[:, 0])
    xy[inside, 1] = np.interp(s[inside], ds, traj.pos[:, 1])
    hd[inside] = np.interp(s[inside], ds, traj.heading)

    before = s < ds[0]
    if before.any():
        d = s[before] - ds[0]
        xy[before, 0] = traj.pos[0, 0] + d * math.cos(traj.heading[0])
        xy[before, 1] = traj.pos[0, 1] + d * math.sin(traj.heading[0])
        hd[before] = traj.heading[0]

    after = s > ds[-1]
    if after.any():
        d = s[after] - ds[-1]
        xy[after, 0] = traj.pos[-1, 0] + d * math.cos(traj.heading[-1])
        xy[after, 1] = traj.pos[-1, 1] + d * math.sin(traj.heading[-1])
        hd[after] = traj.heading[-1]
    return xy, hd


def _normal(heading: np.ndarray | float) -> np.ndarray:
    """Unit left-normal of the path at the given heading(s)."""
    h = np.asarray(heading, dtype=np.float64)
    return np.stack([-np.sin(h), np.cos(h)], axis=-1)


# ---------------------------------------------------------------------------
# Scene primitives
# ---------------------------------------------------------------------------
@dataclass
class Scene:
    """Static + dynamic geometry used for ray casting."""

    wall_p1: np.ndarray  # (W, 2)
    wall_p2: np.ndarray  # (W, 2)
    wall_z0: np.ndarray  # (W,)
    wall_z1: np.ndarray  # (W,)
    wall_int: np.ndarray  # (W,)
    pole_c: np.ndarray  # (P, 2)
    pole_r: np.ndarray  # (P,)
    pole_z0: np.ndarray
    pole_z1: np.ndarray
    pole_int: np.ndarray
    box_center: np.ndarray  # (B, 3) global
    box_size: np.ndarray  # (B, 3) wlh
    box_yaw: np.ndarray  # (B,)
    box_int: np.ndarray
    ground_int: float = 0.15


def _empty_scene() -> Scene:
    return Scene(
        wall_p1=np.zeros((0, 2)),
        wall_p2=np.zeros((0, 2)),
        wall_z0=np.zeros(0),
        wall_z1=np.zeros(0),
        wall_int=np.zeros(0),
        pole_c=np.zeros((0, 2)),
        pole_r=np.zeros(0),
        pole_z0=np.zeros(0),
        pole_z1=np.zeros(0),
        pole_int=np.zeros(0),
        box_center=np.zeros((0, 3)),
        box_size=np.zeros((0, 3)),
        box_yaw=np.zeros(0),
        box_int=np.zeros(0),
    )


def _concat_scene(a: Scene, b: Scene) -> Scene:
    return Scene(
        wall_p1=np.concatenate([a.wall_p1, b.wall_p1]),
        wall_p2=np.concatenate([a.wall_p2, b.wall_p2]),
        wall_z0=np.concatenate([a.wall_z0, b.wall_z0]),
        wall_z1=np.concatenate([a.wall_z1, b.wall_z1]),
        wall_int=np.concatenate([a.wall_int, b.wall_int]),
        pole_c=np.concatenate([a.pole_c, b.pole_c]),
        pole_r=np.concatenate([a.pole_r, b.pole_r]),
        pole_z0=np.concatenate([a.pole_z0, b.pole_z0]),
        pole_z1=np.concatenate([a.pole_z1, b.pole_z1]),
        pole_int=np.concatenate([a.pole_int, b.pole_int]),
        box_center=np.concatenate([a.box_center, b.box_center]),
        box_size=np.concatenate([a.box_size, b.box_size]),
        box_yaw=np.concatenate([a.box_yaw, b.box_yaw]),
        box_int=np.concatenate([a.box_int, b.box_int]),
        ground_int=a.ground_int,
    )


def build_static_scene(rng: np.random.Generator, traj: Trajectory) -> Scene:
    """Buildings, poles and the ground plane along the driven corridor."""
    s_end = float(traj.s[-1])
    walls: list[tuple] = []
    poles: list[tuple] = []

    # Buildings sit well outside the lane polygons so that the discrepancy
    # detector's "structure inside the road corridor" test is unambiguous.
    s = -40.0
    while s < s_end + 40.0:
        seg_len = rng.uniform(14.0, 26.0)
        gap = rng.uniform(0.0, 10.0)
        for side in (-1.0, 1.0):
            if rng.random() < 0.15:  # occasional gap in the building line
                continue
            lateral = side * rng.uniform(*BUILDING_LATERAL)
            xy, hd = path_at_s(traj, np.array([s, s + seg_len]))
            nrm = _normal(hd)
            p1 = xy[0] + lateral * nrm[0]
            p2 = xy[1] + lateral * nrm[1]
            z1 = rng.uniform(6.0, 20.0)
            inten = rng.uniform(0.35, 0.6)
            walls.append((p1, p2, 0.0, z1, inten))
        s += seg_len + gap

    s = -20.0
    side = 1.0
    while s < s_end + 20.0:
        xy, hd = path_at_s(traj, np.array([s]))
        lateral = side * rng.uniform(*SIDEWALK_LATERAL)
        c = xy[0] + lateral * _normal(hd[0])
        poles.append(
            (
                c,
                rng.uniform(0.12, 0.28),
                0.0,
                rng.uniform(5.0, 9.0),
                rng.uniform(0.5, 0.8),
            )
        )
        side *= -1.0
        s += rng.uniform(9.0, 16.0)

    scene = _empty_scene()
    if walls:
        scene.wall_p1 = np.array([w[0] for w in walls])
        scene.wall_p2 = np.array([w[1] for w in walls])
        scene.wall_z0 = np.array([w[2] for w in walls])
        scene.wall_z1 = np.array([w[3] for w in walls])
        scene.wall_int = np.array([w[4] for w in walls])
    if poles:
        scene.pole_c = np.array([p[0] for p in poles])
        scene.pole_r = np.array([p[1] for p in poles])
        scene.pole_z0 = np.array([p[2] for p in poles])
        scene.pole_z1 = np.array([p[3] for p in poles])
        scene.pole_int = np.array([p[4] for p in poles])
    return scene


# ---------------------------------------------------------------------------
# Actors
# ---------------------------------------------------------------------------
VEHICLE_SIZE = (1.90, 4.60, 1.72)
PEDESTRIAN_SIZE = (0.70, 0.70, 1.75)


@dataclass
class Actor:
    track_id: str
    category: str
    size: tuple[float, float, float]
    s0: float
    v_s: float
    lat0: float
    v_lat: float
    yaw_offset: float

    @property
    def z_center(self) -> float:
        return self.size[2] / 2.0

    def pose(self, traj: Trajectory, t: float) -> tuple[np.ndarray, float]:
        s = self.s0 + self.v_s * t
        lat = self.lat0 + self.v_lat * t
        xy, hd = path_at_s(traj, np.array([s]))
        yaw = float(hd[0]) + self.yaw_offset
        nrm = _normal(yaw)
        center = np.array([xy[0, 0] + lat * nrm[0], xy[0, 1] + lat * nrm[1], self.z_center])
        return center, yaw


def build_actors(rng: np.random.Generator, traj: Trajectory) -> list[Actor]:
    """3-12 moving actors, biased toward the ego's forward field of view."""
    n = int(rng.integers(3, 13))
    s_end = float(traj.s[-1])
    actors: list[Actor] = []
    for i in range(n):
        is_ped = rng.random() < 0.3
        if is_ped:
            size = PEDESTRIAN_SIZE
            category = "human.pedestrian.adult"
            lat0 = rng.choice([-1.0, 1.0]) * rng.uniform(3.2, 4.6)
            v_lat = -math.copysign(rng.uniform(0.8, 1.6), lat0)
            v_s = rng.uniform(-0.2, 0.2)
            s0 = rng.uniform(-5.0, s_end + 25.0)
            yaw_off = 0.0
        else:
            size = VEHICLE_SIZE
            category = "vehicle.car"
            lat0 = float(rng.choice(list(LANE_OFFSETS)))
            oncoming = rng.random() < 0.35
            v_s = -rng.uniform(6.0, 13.0) if oncoming else rng.uniform(2.0, 8.0)
            yaw_off = math.pi if oncoming else 0.0
            s0 = rng.uniform(5.0, s_end + 30.0)
            v_lat = rng.uniform(-0.1, 0.1)
        actors.append(
            Actor(
                track_id=f"track_{i:03d}",
                category=category,
                size=size,
                s0=s0,
                v_s=v_s,
                lat0=lat0,
                v_lat=v_lat,
                yaw_offset=yaw_off,
            )
        )
    return actors


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------
def build_map(rng: np.random.Generator, traj: Trajectory) -> dict[str, Any]:
    """Lane centre-lines, crosswalks and intersections in global coordinates."""
    s_end = float(traj.s[-1])
    s_samples = np.arange(-100.0, s_end + 100.0 + 1e-6, 2.0)

    lanes = []
    for i, off in enumerate(LANE_OFFSETS):
        xy, hd = path_at_s(traj, s_samples)
        nrm = _normal(hd)
        centre = xy + off * nrm
        left = xy + (off + LANE_WIDTH / 2.0) * nrm
        right = xy + (off - LANE_WIDTH / 2.0) * nrm
        lanes.append(
            {
                "lane_id": f"lane_{i}",
                "lane_offset": float(off),
                "width": LANE_WIDTH,
                "centerline": _to_xyz(centre),
                "left_boundary": _to_xyz(left),
                "right_boundary": _to_xyz(right),
            }
        )

    crosswalks = []
    for j, frac in enumerate((0.25, 0.7)):
        s_c = frac * s_end
        xy, hd = path_at_s(traj, np.array([s_c - 2.0, s_c + 2.0]))
        nrm = _normal(hd)
        corners = []
        for k, along_off in ((0, -5.5), (1, -5.5), (0, 5.5), (1, 5.5)):
            corners.append(xy[k] + along_off * nrm[k])
        # Order: start-left, start-right, end-right, end-left
        poly = [corners[0], corners[1], corners[3], corners[2]]
        crosswalks.append({"polygon_id": f"crosswalk_{j}", "polygon": _to_xyz(np.array(poly))})

    intersections = []
    s_i = 0.5 * s_end
    xy, hd = path_at_s(traj, np.array([s_i - 9.0, s_i + 9.0]))
    nrm = _normal(hd)
    poly = [
        xy[0] - 9.0 * nrm[0],
        xy[0] + 9.0 * nrm[0],
        xy[1] + 9.0 * nrm[1],
        xy[1] - 9.0 * nrm[1],
    ]
    intersections.append({"polygon_id": "intersection_0", "polygon": _to_xyz(np.array(poly))})

    return {
        "lanes": lanes,
        "crosswalks": crosswalks,
        "intersections": intersections,
        "lane_width": LANE_WIDTH,
    }


def _to_xyz(xy: np.ndarray) -> list[list[float]]:
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    return np.concatenate([xy, np.zeros((xy.shape[0], 1))], axis=1).tolist()


# ---------------------------------------------------------------------------
# Ray casting
# ---------------------------------------------------------------------------
def raycast(
    origins: np.ndarray, dirs: np.ndarray, scene: Scene, max_range: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest-hit ray casting against the analytic scene.

    Returns ``(t, intensity, hit_kind)`` where ``t`` is ``inf`` for rays that
    miss everything.  All primitives are solved in closed form and vectorised
    over the ray batch, which is what keeps generation of hundreds of thousands
    of rays per second possible in pure NumPy.
    """
    n = origins.shape[0]
    best_t = np.full(n, np.inf, dtype=np.float64)
    best_i = np.zeros(n, dtype=np.float64)
    best_k = np.zeros(n, dtype=np.int8)

    def update(t: np.ndarray, inten, kind: int) -> None:
        nonlocal best_t, best_i, best_k
        m = t < best_t
        if not m.any():
            return
        best_t = np.where(m, t, best_t)
        if np.isscalar(inten):
            best_i = np.where(m, float(inten), best_i)
        else:
            best_i = np.where(m, inten, best_i)
        best_k = np.where(m, np.int8(kind), best_k)

    # --- ground plane z = 0 -------------------------------------------------
    dz = dirs[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_g = -origins[:, 2] / dz
    t_g = np.where(dz < -1e-9, t_g, np.inf)
    t_g = np.where(t_g > 0.0, t_g, np.inf)
    update(t_g, scene.ground_int, 0)

    # --- vertical wall rectangles ------------------------------------------
    for w in range(scene.wall_p1.shape[0]):
        p1 = scene.wall_p1[w]
        p2 = scene.wall_p2[w]
        e = p2 - p1
        length = float(np.hypot(e[0], e[1]))
        if length < 1e-6:
            continue
        nrm = np.array([-e[1], e[0]]) / length
        denom = dirs[:, 0] * nrm[0] + dirs[:, 1] * nrm[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((p1[0] - origins[:, 0]) * nrm[0] + (p1[1] - origins[:, 1]) * nrm[1]) / denom
        valid = np.isfinite(t) & (t > 0.0)
        hx = origins[:, 0] + t * dirs[:, 0]
        hy = origins[:, 1] + t * dirs[:, 1]
        hz = origins[:, 2] + t * dirs[:, 2]
        proj = ((hx - p1[0]) * e[0] + (hy - p1[1]) * e[1]) / (length * length)
        valid &= (proj >= 0.0) & (proj <= 1.0)
        valid &= (hz >= scene.wall_z0[w]) & (hz <= scene.wall_z1[w])
        update(np.where(valid, t, np.inf), float(scene.wall_int[w]), 1)

    # --- vertical cylinders (poles) ----------------------------------------
    for p in range(scene.pole_c.shape[0]):
        c = scene.pole_c[p]
        r = float(scene.pole_r[p])
        ox = origins[:, 0] - c[0]
        oy = origins[:, 1] - c[1]
        dx = dirs[:, 0]
        dy = dirs[:, 1]
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        cc = ox * ox + oy * oy - r * r
        disc = b * b - 4.0 * a * cc
        with np.errstate(invalid="ignore", divide="ignore"):
            sq = np.sqrt(np.where(disc > 0.0, disc, np.nan))
            t = (-b - sq) / (2.0 * a)
        valid = np.isfinite(t) & (t > 0.0)
        hz = origins[:, 2] + t * dirs[:, 2]
        valid &= (hz >= scene.pole_z0[p]) & (hz <= scene.pole_z1[p])
        update(np.where(valid, t, np.inf), float(scene.pole_int[p]), 2)

    # --- oriented boxes (actors) -------------------------------------------
    for b in range(scene.box_center.shape[0]):
        c = scene.box_center[b]
        w_, l_, h_ = scene.box_size[b]
        yaw = float(scene.box_yaw[b])
        cy, sy = math.cos(yaw), math.sin(yaw)
        d = origins - c
        lox = cy * d[:, 0] + sy * d[:, 1]
        loy = -sy * d[:, 0] + cy * d[:, 1]
        loz = d[:, 2]
        ldx = cy * dirs[:, 0] + sy * dirs[:, 1]
        ldy = -sy * dirs[:, 0] + cy * dirs[:, 1]
        ldz = dirs[:, 2]
        half = np.array([l_ / 2.0, w_ / 2.0, h_ / 2.0])
        lo = np.stack([lox, loy, loz], axis=1)
        ld = np.stack([ldx, ldy, ldz], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-half - lo) / ld
            t2 = (half - lo) / ld
        tnear = np.nanmax(np.minimum(t1, t2), axis=1)
        tfar = np.nanmin(np.maximum(t1, t2), axis=1)
        valid = (tfar >= np.maximum(tnear, 0.0)) & np.isfinite(tnear) & np.isfinite(tfar)
        t = np.where(tnear > 0.0, tnear, tfar)
        valid &= t > 0.0
        update(np.where(valid, t, np.inf), float(scene.box_int[b]), 3)

    # --- range + validity filtering ----------------------------------------
    best_t = np.where(best_t <= max_range, best_t, np.inf)
    return best_t, best_i, best_k


# ---------------------------------------------------------------------------
# LiDAR sweep generation
# ---------------------------------------------------------------------------
def _beam_directions(cfg: GenConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-ray unit directions (LiDAR frame) and sweep time offsets."""
    elev = np.deg2rad(np.linspace(cfg.elevation_min_deg, cfg.elevation_max_deg, cfg.beams))
    az = np.linspace(0.0, 2.0 * math.pi, cfg.azimuth_steps, endpoint=False)
    AZ, EL = np.meshgrid(az, elev, indexing="ij")
    dx = np.cos(EL) * np.cos(AZ)
    dy = np.cos(EL) * np.sin(AZ)
    dz = np.sin(EL)
    dirs = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
    # Ignore the tiny elevation-dependent component of the sweep offset; the
    # azimuth term dominates and is what matters for motion compensation.
    t_off = (AZ.reshape(-1) / (2.0 * math.pi)) * SWEEP_PERIOD
    return dirs, t_off, EL.reshape(-1)


def generate_sweep(
    cfg: GenConfig,
    traj: Trajectory,
    scene: Scene,
    t_ref: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ray cast one LiDAR sweep and return it in the sensor frame at capture time.

    Each ray is fired from the sensor's *actual* pose at its own capture
    ``t_ref + t_offset`` and the hit is then expressed in the sensor frame at
    that same instant.  Consequently a static structure appears smeared in the
    stored cloud and motion compensation has real work to do.
    """
    dirs_lidar, t_off, _ = _beam_directions(cfg)
    t_i = t_ref + t_off

    pos, hd = traj.at(t_i)  # (N, 3), (N,)
    lst = np.asarray(LIDAR_TRANSLATION, dtype=np.float64)

    # LiDAR origin in global coordinates.
    off_x = lst[0] * np.cos(hd) - lst[1] * np.sin(hd)
    off_y = lst[0] * np.sin(hd) + lst[1] * np.cos(hd)
    origins = np.stack([pos[:, 0] + off_x, pos[:, 1] + off_y, pos[:, 2] + lst[2]], axis=1)

    # Rotate beam directions from the (identity-oriented) LiDAR frame to global.
    c, s = np.cos(hd), np.sin(hd)
    gx = c * dirs_lidar[:, 0] - s * dirs_lidar[:, 1]
    gy = s * dirs_lidar[:, 0] + c * dirs_lidar[:, 1]
    gz = dirs_lidar[:, 2]
    gdirs = np.stack([gx, gy, gz], axis=1)

    t_hit, intensity, _ = raycast(origins, gdirs, scene, cfg.max_range)
    hit = np.isfinite(t_hit)
    if not hit.any():
        return np.zeros((0, 5), dtype=np.float32)

    t_hit = t_hit[hit]
    gpts = origins[hit] + t_hit[:, None] * gdirs[hit]
    inten = intensity[hit]
    t_off_hit = t_off[hit]
    hd_hit = hd[hit]

    # Global -> sensor frame at the capture instant.
    d = gpts - origins[hit]
    cc, ss = np.cos(-hd_hit), np.sin(-hd_hit)
    ex = cc * d[:, 0] - ss * d[:, 1]
    ey = ss * d[:, 0] + cc * d[:, 1]
    ez = d[:, 2]

    noise = rng.normal(0.0, cfg.point_noise_sigma, size=(ex.size, 3))
    ex += noise[:, 0]
    ey += noise[:, 1]
    ez += noise[:, 2]
    inten = np.clip(inten + rng.normal(0.0, 0.03, size=inten.size), 0.0, 1.0)

    return np.stack([ex, ey, ez, inten, t_off_hit], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Discrepancy injection
# ---------------------------------------------------------------------------
def _raised_cosine(u: np.ndarray) -> np.ndarray:
    """Smooth 0-1 ramp, ``u`` in [0, 1] -> [0, 1]."""
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0))


@dataclass
class Injection:
    """One deliberately injected map-vs-sensor inconsistency."""

    kind: str
    s_center: float
    half_window: float
    ramp: float = 6.0

    def shift_profile(self, s: np.ndarray) -> np.ndarray:
        """Lateral shift applied to lane polylines for the geometry-mismatch case."""
        s = np.asarray(s, dtype=np.float64)
        d = np.abs(s - self.s_center)
        u = (self.half_window - d) / max(self.ramp, 1e-6)
        return _raised_cosine(u)


def choose_injections(rng: np.random.Generator, s_end: float, prob: float) -> list[Injection]:
    """Pick 0 or 1 isolated injection event for this segment."""
    if rng.random() > prob or s_end < 10.0:
        return []
    kind = str(rng.choice(["construction_obstacle", "missing_lane", "geometry_mismatch"]))
    if kind == "geometry_mismatch":
        # A laterally shifted stretch of map that the ego drives through.  The
        # window scales with the drive so that the shift saturates over several
        # frames rather than only tiptoeing past the threshold.
        s_center = float(rng.uniform(0.35, 0.65) * s_end)
        half = float(rng.uniform(0.30, 0.50) * s_end)
        ramp = float(min(6.0, max(1.5, 0.25 * half)))
        return [Injection(kind=kind, s_center=s_center, half_window=half, ramp=ramp)]
    if kind == "missing_lane":
        s_center = float(rng.uniform(0.2, 0.8) * s_end)
        half = 25.0
    else:
        s_center = float(rng.uniform(0.35, 0.8) * s_end)
        half = 8.0
    return [Injection(kind=kind, s_center=s_center, half_window=half)]


def apply_injection(
    inj: Injection, traj: Trajectory, map_data: dict[str, Any]
) -> tuple[Scene, dict[str, Any]]:
    """Materialise an injection into scene geometry and (for the map cases) the map.

    Returns the extra scene primitives plus the (possibly mutated) map.  The
    ``geometry_mismatch`` case shifts every lane centre-line laterally so the ego
    ends up genuinely off-lane; ``missing_lane`` deletes one lane and erects a
    barrier where it used to be; ``construction_obstacle`` adds an unannotated
    box sitting in the ego's own lane.
    """
    extra = _empty_scene()
    s_end = float(traj.s[-1])

    if inj.kind == "geometry_mismatch":
        s_lane = np.arange(-100.0, s_end + 100.0 + 1e-6, 2.0)
        shift = GEOMETRY_SHIFT_M * inj.shift_profile(s_lane)
        for lane in map_data["lanes"]:
            for key in ("centerline", "left_boundary", "right_boundary"):
                arr = np.asarray(lane[key], dtype=np.float64)
                # Lateral offset is positive along the left normal.
                lane[key] = _shift_polyline(arr, s_lane, shift)
        return extra, map_data

    if inj.kind == "missing_lane":
        # Delete the outer +3.5 m lane over the window and put a barrier there.
        # The lane must be *split* rather than have a hole punched in it: a
        # polyline with an interior gap would be closed up by a straight chord
        # that sweeps across the whole road.
        s_lane = np.arange(-100.0, s_end + 100.0 + 1e-6, 2.0)
        keep = []
        for lane in map_data["lanes"]:
            if lane["lane_offset"] <= 0:
                keep.append(lane)
                continue
            in_win = np.abs(s_lane - inj.s_center) <= inj.half_window
            runs: list[list[int]] = []
            current: list[int] = []
            for i, inside in enumerate(in_win):
                if inside:
                    if current:
                        runs.append(current)
                        current = []
                else:
                    current.append(i)
            if current:
                runs.append(current)
            for part, run in enumerate(runs):
                if len(run) < 3:
                    continue
                idx = np.asarray(run)
                new_lane = dict(lane)
                new_lane["lane_id"] = f"{lane['lane_id']}_part{part}"
                new_lane["centerline"] = np.asarray(lane["centerline"])[idx].tolist()
                for key in ("left_boundary", "right_boundary"):
                    if lane.get(key):
                        new_lane[key] = np.asarray(lane[key])[idx].tolist()
                keep.append(new_lane)
        map_data["lanes"] = keep

        s0 = inj.s_center - inj.half_window
        s1 = inj.s_center + inj.half_window
        xy, hd = path_at_s(traj, np.array([s0, s1]))
        nrm = _normal(hd)
        off = 3.5
        p1 = xy[0] + off * nrm[0]
        p2 = xy[1] + off * nrm[1]
        extra.wall_p1 = p1.reshape(1, 2)
        extra.wall_p2 = p2.reshape(1, 2)
        extra.wall_z0 = np.array([0.0])
        extra.wall_z1 = np.array([1.2])
        extra.wall_int = np.array([0.65])
        return extra, map_data

    # construction_obstacle: an unannotated box parked in the ego's lane.
    s_box = inj.s_center
    xy, hd = path_at_s(traj, np.array([s_box]))
    yaw = float(hd[0])
    center = np.array([float(xy[0, 0]), float(xy[0, 1]), 1.1])
    extra.box_center = center.reshape(1, 3)
    extra.box_size = np.array([[2.6, 6.0, 2.2]])
    extra.box_yaw = np.array([yaw])
    extra.box_int = np.array([0.45])
    return extra, map_data


def _shift_polyline(arr: np.ndarray, s_lane: np.ndarray, shift: np.ndarray) -> list[list[float]]:
    """Apply a lateral shift (along the local left normal) to a map polyline."""
    n = min(arr.shape[0], s_lane.size)
    xy = arr[:n, :2].copy()
    d = np.gradient(xy, axis=0)
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    tangent = d / norms
    left = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    xy = xy + left * shift[:n, None]
    out = np.concatenate([xy, arr[:n, 2:3]], axis=1)
    return out.tolist()


# ---------------------------------------------------------------------------
# Ground truth for the discrepancy detector
# ---------------------------------------------------------------------------
def compute_discrepancy_gt(
    cfg: GenConfig,
    traj: Trajectory,
    injections: list[Injection],
    n_frames: int,
    construction_center: np.ndarray | None,
    barrier_xy: tuple[np.ndarray, np.ndarray] | None,
) -> list[dict[str, Any]]:
    """Oracle frame labels derived from the injections themselves.

    A frame is labelled discrepant when the injected evidence is physically
    present for that frame: an obstacle/barrier within ``gt_visible_range``
    metres of the ego, or an ego position inside a laterally shifted map window.
    """
    frames = []
    cfg_geometry_threshold = float(getattr(cfg, "geometry_offset_threshold_m", 1.0))
    cfg_geometry_run = int(getattr(cfg, "geometry_consecutive_frames", 3))

    # Rule (c) is defined over *consecutive* frames, so the injected-profile ground
    # truth is computed run-wise: a frame is labelled only when it sits inside a
    # stretch at least ``geometry_consecutive_frames`` long during which the lane
    # group was actually displaced by more than the tolerance.
    applied = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        s_ego = float(traj.s[k])
        for inj in injections:
            if inj.kind == "geometry_mismatch":
                applied[k] = max(
                    applied[k],
                    GEOMETRY_SHIFT_M * float(inj.shift_profile(np.array([s_ego]))[0]),
                )
    above = applied > cfg_geometry_threshold
    geometry_flagged = np.zeros(n_frames, dtype=bool)
    start = 0
    for k in range(n_frames + 1):
        if k == n_frames or not above[k]:
            if k - start >= cfg_geometry_run and k > start:
                geometry_flagged[start:k] = True
            start = k + 1

    for k in range(n_frames):
        s_ego = float(traj.s[k])
        ego_xy = traj.pos[k, :2]
        types: list[str] = []
        for inj in injections:
            if inj.kind == "geometry_mismatch":
                if geometry_flagged[k]:
                    types.append("geometry_mismatch")
            elif inj.kind == "missing_lane":
                if barrier_xy is not None:
                    dist = _point_segment_distance(
                        ego_xy, barrier_xy[0][:2], barrier_xy[1][:2]
                    )
                    if dist <= cfg.gt_visible_range:
                        types.append("missing_lane")
            elif inj.kind == "construction_obstacle" and construction_center is not None:
                dist = float(np.linalg.norm(ego_xy - construction_center[:2]))
                if dist <= cfg.gt_visible_range:
                    types.append("construction_obstacle")
        frames.append(
            {
                "frame_index": k,
                "discrepant": bool(types),
                "types": types,
            }
        )
    return frames


def _point_segment_distance(p, a, b) -> float:
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


# ---------------------------------------------------------------------------
# Sensor calibration JSON
# ---------------------------------------------------------------------------
def sensor_calibrations() -> dict[str, dict[str, Any]]:
    """Fixed, non-trivial calibration for one LiDAR and three cameras."""
    cams: dict[str, dict[str, Any]] = {}
    for channel in CAMERA_CHANNELS:
        spec = _CAMERA_EXTRINSICS[channel]
        R = _camera_to_ego_rotation(spec["yaw"], spec["pitch"])
        cams[channel] = {
            "modality": "camera",
            "translation": list(spec["translation"]),
            "rotation": _matrix_to_quaternion(R),
            "transform_sensor_to_ego": _mat_to_tf(R, spec["translation"]),
            "intrinsics": _CAMERA_INTRINSICS,
            "width": _CAMERA_SIZE[0],
            "height": _CAMERA_SIZE[1],
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            "fov_yaw_deg": spec["yaw"],
        }
    cams["LIDAR_TOP"] = {
        "modality": "lidar",
        "translation": LIDAR_TRANSLATION,
        "rotation": [1.0, 0.0, 0.0, 0.0],
        "transform_sensor_to_ego": _mat_to_tf(np.eye(3), LIDAR_TRANSLATION),
        "num_beams": 32,
        "sweep_period_s": SWEEP_PERIOD,
        "min_range": 1.0,
        "max_range": 80.0,
    }
    return cams


def _matrix_to_quaternion(R: np.ndarray) -> list[float]:
    """Rotation matrix -> ``(w, x, y, z)`` quaternion (Shepperd's method)."""
    trace = float(R[0, 0] + R[1, 1] + R[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    norm = math.sqrt(sum(v * v for v in q)) or 1.0
    q = [v / norm for v in q]
    if q[0] < 0.0:
        q = [-v for v in q]
    return q


# ---------------------------------------------------------------------------
# Segment generation
# ---------------------------------------------------------------------------
def generate_segment(cfg: GenConfig, seg_idx: int) -> dict[str, Any]:
    """Generate one complete log segment and write it to ``cfg.out_dir``.

    Pure with respect to process state: the RNG is seeded from ``cfg.seed`` and
    ``seg_idx`` only, so results are byte-identical whatever the worker layout.
    """
    rng = np.random.default_rng(cfg.seed * 1_000_003 + seg_idx)
    seg_name = f"seg_{seg_idx:04d}"
    seg_dir = os.path.join(cfg.out_dir, seg_name)
    os.makedirs(os.path.join(seg_dir, "lidar"), exist_ok=True)

    n_frames = cfg.frames_per_segment
    # Two extra poses so sweeps that start near the end still have a valid pose.
    speed = float(rng.uniform(9.0, 16.0))
    traj = build_trajectory(rng, n_frames + 3, speed)
    s_end = float(traj.s[n_frames - 1])

    static = build_static_scene(rng, traj)
    actors = build_actors(rng, traj)
    map_data = build_map(rng, traj)

    injections = choose_injections(rng, s_end, cfg.inject_prob)
    extra = _empty_scene()
    construction_center: np.ndarray | None = None
    barrier_xy: tuple[np.ndarray, np.ndarray] | None = None
    for inj in injections:
        added, map_data = apply_injection(inj, traj, map_data)
        extra = _concat_scene(extra, added)
        if inj.kind == "construction_obstacle" and added.box_center.shape[0]:
            construction_center = added.box_center[0]
        if inj.kind == "missing_lane" and added.wall_p1.shape[0]:
            barrier_xy = (added.wall_p1[0], added.wall_p2[0])

    gt_frames = compute_discrepancy_gt(
        cfg, traj, injections, n_frames, construction_center, barrier_xy
    )

    base_epoch = 1_500_000_000.0 + seg_idx * 60.0
    sensors = sensor_calibrations()

    frames_json: list[dict[str, Any]] = []
    annotations_json: list[dict[str, Any]] = []
    total_points = 0

    for k in range(n_frames):
        t_ref = base_epoch + k * DT
        pos = traj.pos[k]
        yaw = float(traj.heading[k])

        # Scene for this frame = static geometry + injected statics + actors.
        scene = static
        if extra.wall_p1.shape[0] or extra.box_center.shape[0]:
            scene = _concat_scene(scene, extra)

        t_rel = k * DT
        act_centers = []
        act_sizes = []
        act_yaws = []
        act_int = []
        act_meta = []
        for a in actors:
            c, y_ = a.pose(traj, t_rel)
            act_centers.append(c)
            act_sizes.append(a.size)
            act_yaws.append(y_)
            act_int.append(0.75 if a.category.startswith("vehicle") else 0.4)
            act_meta.append((a, c, y_))
        if act_centers:
            scene = _concat_scene(
                scene,
                Scene(
                    wall_p1=np.zeros((0, 2)),
                    wall_p2=np.zeros((0, 2)),
                    wall_z0=np.zeros(0),
                    wall_z1=np.zeros(0),
                    wall_int=np.zeros(0),
                    pole_c=np.zeros((0, 2)),
                    pole_r=np.zeros(0),
                    pole_z0=np.zeros(0),
                    pole_z1=np.zeros(0),
                    pole_int=np.zeros(0),
                    box_center=np.array(act_centers),
                    box_size=np.array(act_sizes),
                    box_yaw=np.array(act_yaws),
                    box_int=np.array(act_int),
                ),
            )

        pts = generate_sweep(cfg, traj, scene, t_rel, rng)
        npy_path = os.path.join(seg_dir, "lidar", f"{k:04d}.npy")
        np.save(npy_path, pts)
        total_points += int(pts.shape[0])

        frames_json.append(
            {
                "frame_index": k,
                "timestamp": t_ref,
                "ego_pose": {
                    "translation": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "rotation": _yaw_quaternion(yaw),
                },
                "lidar_path": f"lidar/{k:04d}.npy",
                "num_points": int(pts.shape[0]),
                "sensors": {
                    ch: {"timestamp": t_ref, "path": None} for ch in sensors
                },
            }
        )

        anns = []
        for a, c, y_ in act_meta:
            anns.append(
                {
                    "track_id": a.track_id,
                    "category": a.category,
                    "center": [float(c[0]), float(c[1]), float(c[2])],
                    "size": [float(s) for s in a.size],
                    "yaw": float(y_),
                    "velocity": [float(a.v_s), float(a.v_lat)],
                    "num_lidar_points": -1,
                    "num_radar_pts": 0,
                    "attribute": "vehicle.moving" if a.category.startswith("vehicle") else "pedestrian.moving",
                }
            )
        annotations_json.append({"frame_index": k, "annotations": anns})
        if k % 5 == 0:
            _log(f"  {seg_name}: frame {k + 1}/{n_frames} ({pts.shape[0]} points)")

    segment = {
        "segment_id": seg_name,
        "version": "1.0",
        "hz": HZ,
        "sweep_period_s": SWEEP_PERIOD,
        "num_frames": n_frames,
        "sensors": sensors,
        "frames": frames_json,
        "source": "synthetic",
    }
    _write_json(os.path.join(seg_dir, "segment.json"), segment)
    _write_json(
        os.path.join(seg_dir, "annotations.json"),
        {"segment_id": seg_name, "frames": annotations_json},
    )
    map_data["segment_id"] = seg_name
    _write_json(os.path.join(seg_dir, "map.json"), map_data)
    _write_json(
        os.path.join(seg_dir, "discrepancy_gt.json"),
        {
            "segment_id": seg_name,
            "injections": [asdict(i) for i in injections],
            "frames": gt_frames,
        },
    )

    return {
        "segment_id": seg_name,
        "frames": n_frames,
        "points": total_points,
        "actors": len(actors),
        "injections": [i.kind for i in injections],
        "discrepant_frames": sum(1 for f in gt_frames if f["discrepant"]),
    }


def _write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)


_VERBOSE = True


def _log(msg: str) -> None:
    if _VERBOSE:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m lcmf.synth.generate",
        description="Generate nuScenes-style synthetic logs with a LiDAR/camera/map sensor suite.",
    )
    p.add_argument("--out", default="data/raw", help="output directory (default: data/raw)")
    p.add_argument("--segments", type=int, default=40, help="number of log segments")
    p.add_argument("--frames-per-segment", type=int, default=25)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--beams", type=int, default=32, help="LiDAR beam count")
    p.add_argument("--azimuth-steps", type=int, default=1024, help="azimuth samples per revolution")
    p.add_argument("--max-range", type=float, default=80.0)
    p.add_argument("--inject-prob", type=float, default=0.25)
    p.add_argument("--workers", type=int, default=0, help="0 = os.cpu_count()")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--force", action="store_true", help="regenerate existing segments")
    return p


def main(argv: list[str] | None = None) -> int:
    global _VERBOSE
    args = build_parser().parse_args(argv)
    _VERBOSE = not args.quiet
    t_start = time.perf_counter()

    cfg = GenConfig(
        out_dir=args.out,
        segments=args.segments,
        frames_per_segment=args.frames_per_segment,
        seed=args.seed,
        beams=args.beams,
        azimuth_steps=args.azimuth_steps,
        max_range=args.max_range,
        inject_prob=args.inject_prob,
    )
    os.makedirs(cfg.out_dir, exist_ok=True)

    todo = []
    for i in range(cfg.segments):
        seg_dir = os.path.join(cfg.out_dir, f"seg_{i:04d}")
        if os.path.exists(os.path.join(seg_dir, "segment.json")) and not args.force:
            continue
        todo.append(i)

    workers = args.workers or (os.cpu_count() or 1)
    workers = max(1, min(workers, len(todo) or 1))

    summaries: list[dict[str, Any]] = []
    if workers == 1 or len(todo) <= 1:
        for i in todo:
            summaries.append(generate_segment(cfg, i))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(generate_segment, cfg, i): i for i in todo}
            for fut in as_completed(futures):
                summaries.append(fut.result())

    # Summarise the *whole* dataset on disk, not just what we just generated.
    all_segs = sorted(
        d for d in os.listdir(cfg.out_dir) if d.startswith("seg_") and os.path.isdir(os.path.join(cfg.out_dir, d))
    )
    total_frames = 0
    total_points = 0
    for name in all_segs:
        with open(os.path.join(cfg.out_dir, name, "segment.json"), encoding="utf-8") as fh:
            seg = json.load(fh)
        total_frames += seg["num_frames"]
        total_points += sum(f["num_points"] for f in seg["frames"])

    print(
        f"generated {len(summaries)} new segment(s); dataset now has "
        f"{len(all_segs)} segments, {total_frames} frames, {total_points} points",
        flush=True,
    )
    index = {
        "segments": all_segs,
        "num_segments": len(all_segs),
        "num_frames": total_frames,
        "num_points": total_points,
        "generation_seconds": round(time.perf_counter() - t_start, 3),
        "generation_frames_per_s": round(total_frames / max(1e-9, time.perf_counter() - t_start), 3),
        "generation_points_per_s": round(total_points / max(1e-9, time.perf_counter() - t_start), 1),
        "workers": workers,
        "config": asdict(cfg),
    }
    _write_json(os.path.join(cfg.out_dir, "index.json"), index)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
