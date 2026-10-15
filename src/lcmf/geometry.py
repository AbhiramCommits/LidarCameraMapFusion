"""Pure-NumPy 3D geometry primitives for the LtC fusion pipeline.

Conventions used everywhere in ``lcmf``
=======================================

Frames
------
* **Sensor frames** (``LIDAR_TOP``, ``CAM_FRONT``, ...): each sensor has its own
  frame.  Cameras use the OpenCV *optical* convention, i.e. ``x`` right, ``y``
  down, ``z`` forward.  The LiDAR uses the automotive convention ``x`` forward,
  ``y`` left, ``z`` up.
* **Ego frame**: right-handed, ``x`` forward, ``y`` left, ``z`` up, origin at the
  rear-axle centre of the vehicle.
* **Global / map frame**: right-handed, ``x`` east, ``y`` north, ``z`` up.  Also
  called the *world* frame.

Quaternions
-----------
Quaternions are stored as ``(w, x, y, z)`` where ``w`` is the scalar part.  This
matches the nuScenes devkit and scipy's default ``scalar-first`` layout.  All
rotation helpers normalise their input, so slightly denormalised values coming
out of JSON are safe to pass in.

Homogeneous transforms
----------------------
A transform is a ``4x4`` matrix ``T`` such that ``p_parent = T @ p_child`` where
``p`` are homogeneous column vectors ``[x, y, z, 1]``.  ``T`` is stored as a
plain ``numpy.ndarray`` with ``dtype=float64``.

Nothing in this module imports anything other than NumPy, so it can be reasoned
about (and tested) in isolation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "quat_to_rotmat",
    "rotmat_to_quat",
    "quat_normalize",
    "quat_multiply",
    "slerp",
    "make_transform",
    "invert_transform",
    "compose",
    "transform_points",
    "interpolate_pose",
    "project_to_image",
    "clip_to_frustum",
    "box_to_corners",
    "points_in_box",
    "TransformTree",
    "TransformLookupError",
]


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------
def quat_normalize(q: Sequence[float]) -> np.ndarray:
    """Return ``q`` scaled to unit length.

    Raises ``ValueError`` for a (near) zero quaternion, which is always a bug.
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("cannot normalise a zero quaternion")
    return q / norm


def quat_to_rotmat(q: Sequence[float]) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a ``3x3`` rotation matrix.

    The returned matrix ``R`` satisfies ``R @ p = q * p * q^-1`` for the
    rotation represented by ``q``.
    """
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a ``3x3`` rotation matrix to a ``(w, x, y, z)`` quaternion.

    Uses Shepperd's method (branch on the largest diagonal term) which is
    numerically stable for all inputs, including 180-degree rotations and the
    identity.  The returned quaternion has ``w >= 0``.
    """
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"expected a 3x3 matrix, got shape {R.shape}")

    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    q = quat_normalize(q)
    if q[0] < 0.0:
        q = -q
    return q


def quat_multiply(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Hamilton product ``a * b`` of two ``(w, x, y, z)`` quaternions.

    Composition order matches matrix multiplication: ``R(a*b) = R(a) @ R(b)``.
    """
    aw, ax, ay, az = quat_normalize(a)
    bw, bx, by, bz = quat_normalize(b)
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def slerp(q0: Sequence[float], q1: Sequence[float], alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions.

    ``alpha`` in ``[0, 1]``.  The shorter arc is taken (the sign of ``q1`` is
    flipped when the dot product is negative) so the interpolation never spins
    the long way round.  Falls back to normalised linear interpolation when the
    inputs are nearly identical, which is the numerically stable thing to do.
    """
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return quat_normalize(q0 + alpha * (q1 - q0))
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * alpha
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return quat_normalize(s0 * q0 + s1 * q1)


# ---------------------------------------------------------------------------
# Homogeneous transforms
# ---------------------------------------------------------------------------
def make_transform(translation: Sequence[float], quaternion: Sequence[float]) -> np.ndarray:
    """Build a ``4x4`` homogeneous transform from translation + quaternion.

    ``T = [[R, t], [0, 0, 0, 1]]`` with ``R = quat_to_rotmat(quaternion)``.
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(quaternion)
    T[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Invert a rigid ``4x4`` transform *without* ``np.linalg.inv``.

    For a rigid body transform the inverse is ``[[R^T, -R^T t], [0, 0, 0, 1]]``.
    This is both faster and better conditioned than a general matrix inverse.
    """
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"expected a 4x4 transform, got shape {T.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def compose(*Ts: np.ndarray) -> np.ndarray:
    """Left-to-right composition of transforms.

    ``compose(A, B, C) == A @ B @ C``.  Called with no arguments it returns the
    identity, which makes it convenient as a fold seed.
    """
    out = np.eye(4, dtype=np.float64)
    for T in Ts:
        T = np.asarray(T, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"expected 4x4 transforms, got shape {T.shape}")
        out = out @ T
    return out


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a ``4x4`` transform to an ``(N, 3)`` array of points.

    Returns a new ``(N, 3)`` array.  An empty input yields an empty output.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected points with shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    return pts @ T[:3, :3].T + T[:3, 3]


def transform_points_h(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Like :func:`transform_points` but returns homogeneous ``(N, 4)`` points."""
    out = transform_points(T, pts)
    return np.concatenate([out, np.ones((out.shape[0], 1), dtype=np.float64)], axis=1)


def interpolate_pose(
    p0: Sequence[float],
    q0: Sequence[float],
    p1: Sequence[float],
    q1: Sequence[float],
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear translation + spherical rotation interpolation between two poses.

    Returns ``(translation, quaternion)`` at the interpolation fraction
    ``alpha`` in ``[0, 1]``.  Used to recover a continuous ego trajectory from
    the 10 Hz keyframes so that per-point LiDAR timestamps (which fall *inside*
    a sweep) can be placed at the correct pose.
    """
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(3)
    alpha = float(alpha)
    translation = p0 + alpha * (p1 - p0)
    quaternion = slerp(q0, q1, alpha)
    return translation, quaternion


# ---------------------------------------------------------------------------
# Camera model
# ---------------------------------------------------------------------------
def project_to_image(pts_cam: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of camera-frame points onto the image plane.

    Parameters
    ----------
    pts_cam
        ``(N, 3)`` points in the camera *optical* frame (``z`` forward).
    K
        ``3x3`` camera intrinsic matrix.

    Returns
    -------
    uv
        ``(N, 2)`` pixel coordinates ``(u, v)``.  For points at or behind the
        image plane (``z <= 0``) the returned values are ``inf``/``nan`` and the
        caller is expected to have filtered them with :func:`clip_to_frustum`
        or a ``depth > 0`` check.
    depth
        ``(N,)`` the ``z`` coordinate, i.e. the forward distance in metres.
    """
    pts_cam = np.asarray(pts_cam, dtype=np.float64)
    if pts_cam.ndim != 2 or pts_cam.shape[1] != 3:
        raise ValueError(f"expected (N, 3) camera points, got {pts_cam.shape}")
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"expected a 3x3 intrinsic matrix, got {K.shape}")

    depth = pts_cam[:, 2].copy()
    # Guard the division so that behind-camera points do not emit warnings and
    # instead come back as inf, which the frustum mask rejects cleanly.
    safe_depth = np.where(np.abs(depth) < 1e-9, np.nan, depth)
    x = pts_cam[:, 0] / safe_depth
    y = pts_cam[:, 1] / safe_depth
    u = K[0, 0] * x + K[0, 1] * y + K[0, 2]
    v = K[1, 0] * x + K[1, 1] * y + K[1, 2]
    uv = np.stack([u, v], axis=1)
    return uv, depth


def clip_to_frustum(
    pts_cam: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> np.ndarray:
    """Boolean mask of camera-frame points that fall inside the image frustum.

    A point is kept when ``min_depth <= z <= max_depth`` and its projection lies
    inside ``[0, width) x [0, height)``.
    """
    uv, depth = project_to_image(pts_cam, K)
    finite = np.isfinite(uv).all(axis=1)
    inside = (
        finite
        & (depth >= min_depth)
        & (depth <= max_depth)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(height))
    )
    return inside


# ---------------------------------------------------------------------------
# 3D boxes
# ---------------------------------------------------------------------------
def box_to_corners(center: Sequence[float], size: Sequence[float], yaw: float) -> np.ndarray:
    """Return the 8 corners of an oriented 3D box as ``(8, 3)``.

    Parameters
    ----------
    center
        ``(x, y, z)`` centre of the box.
    size
        ``(width, length, height)`` -- this is nuScenes' ``wlh`` ordering, where
        ``length`` runs along the box's local ``x`` axis and ``width`` along its
        local ``y`` axis.  This mirrors ``nuscenes.utils.data_classes.Box`` so
        that annotations can be compared directly against the devkit.
    yaw
        Rotation of the box about the ``z`` axis, in radians, following the
        right-hand rule.

    The corner order matches the nuScenes devkit (top face first, then bottom),
    which makes downstream IoU / wireframe rendering consistent.
    """
    center = np.asarray(center, dtype=np.float64).reshape(3)
    w, length, h = np.asarray(size, dtype=np.float64).reshape(3)

    x_corners = np.array([length, length, -length, -length, length, length, -length, -length]) / 2.0
    y_corners = np.array([w, -w, -w, w, w, -w, -w, w]) / 2.0
    z_corners = np.array([h, h, h, h, -h, -h, -h, -h]) / 2.0

    corners = np.stack([x_corners, y_corners, z_corners], axis=1)

    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return corners @ R.T + center


def points_in_box(
    pts: np.ndarray,
    center: Sequence[float],
    size: Sequence[float],
    yaw: float,
) -> np.ndarray:
    """Boolean mask of which points fall inside an oriented 3D box.

    Works by rotating the points into the box's local frame and doing an
    axis-aligned comparison, which is exact and vectorised.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected points with shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    center = np.asarray(center, dtype=np.float64).reshape(3)
    w, length, h = np.asarray(size, dtype=np.float64).reshape(3)

    shifted = pts - center
    c, s = np.cos(-yaw), np.sin(-yaw)
    # Inverse rotation about z applied to (x, y): R(-yaw) @ p.
    lx = c * shifted[:, 0] - s * shifted[:, 1]
    ly = s * shifted[:, 0] + c * shifted[:, 1]
    lz = shifted[:, 2]

    return (
        (np.abs(lx) <= length / 2.0)
        & (np.abs(ly) <= w / 2.0)
        & (np.abs(lz) <= h / 2.0)
    )


# ---------------------------------------------------------------------------
# Transform tree
# ---------------------------------------------------------------------------
class TransformLookupError(KeyError):
    """Raised when a frame chain cannot be resolved inside a :class:`TransformTree`."""


@dataclass
class _TimedEdge:
    """A transform that varies with time, sampled at known timestamps."""

    times: np.ndarray
    transforms: list[np.ndarray] = field(default_factory=list)


class TransformTree:
    """A small transform graph that resolves frame chains at a given time.

    Edges are directed *parent <- child*: an edge registered as
    ``add_transform("ego", "lidar", T)`` stores the transform that maps points
    expressed in the ``lidar`` frame into the ``ego`` frame.

    Static edges (sensor calibrations) are stored once.  Timed edges (the ego
    pose over the log) are stored as a time series and interpolated on lookup
    with the requested timestamp, which is what makes
    :func:`lcmf.preprocess.ego_motion_compensate` possible.

    The graph is undirected for path finding: ``lookup("lidar", "global", t)``
    traverses ``lidar <- ego <- global`` and inverts edges as required.

    Example
    -------
    >>> t = TransformTree()
    >>> t.add_transform("ego", "lidar", make_transform([1, 0, 0], [1, 0, 0, 0]))
    >>> t.add_transform("global", "ego", make_transform([0, 0, 0], [1, 0, 0, 0]))
    >>> t.lookup("lidar", "global", 0.0)  # doctest: +ELLIPSIS
    array([[ 1., -0.,  0.,  1.],
           [ 0.,  1.,  0.,  0.],
           [ 0.,  0.,  1.,  0.],
           [ 0.,  0.,  0.,  1.]])
    """

    def __init__(self) -> None:
        # adjacency: node -> list of (neighbour, parent, child)
        self._adjacency: dict[str, list[tuple[str, str, str]]] = {}
        self._static: dict[tuple[str, str], np.ndarray] = {}
        self._timed: dict[tuple[str, str], _TimedEdge] = {}

    # -- construction ------------------------------------------------------
    def _link(self, parent: str, child: str) -> None:
        """Record an undirected traversal edge, remembering its stored direction.

        Both endpoints get an entry so that the graph can be walked in either
        direction; each entry carries the ``(parent, child)`` key needed to
        fetch (and possibly invert) the underlying transform.
        """
        self._adjacency.setdefault(parent, [])
        self._adjacency.setdefault(child, [])
        for node, neighbour in ((parent, child), (child, parent)):
            if not any(n == neighbour for n, _, _ in self._adjacency[node]):
                self._adjacency[node].append((neighbour, parent, child))

    def add_transform(self, parent: str, child: str, T: np.ndarray) -> None:
        """Register a static transform mapping ``child`` -> ``parent``."""
        T = np.asarray(T, dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"expected a 4x4 transform, got {T.shape}")
        self._static[(parent, child)] = T
        self._timed.pop((parent, child), None)
        self._link(parent, child)

    def add_timed_transform(
        self,
        parent: str,
        child: str,
        timestamps: Iterable[float],
        transforms: Sequence[np.ndarray],
    ) -> None:
        """Register a time-varying transform mapping ``child`` -> ``parent``.

        ``timestamps`` must be strictly increasing.  Lookups interpolate the
        translation linearly and the rotation with :func:`slerp`; requests
        outside the sampled range clamp to the nearest endpoint.
        """
        times = np.asarray(sorted(float(t) for t in timestamps), dtype=np.float64)
        transforms = [np.asarray(T, dtype=np.float64) for T in transforms]
        if len(times) != len(transforms):
            raise ValueError("timestamps and transforms must have the same length")
        if len(times) == 0:
            raise ValueError("need at least one timed sample")
        # Keep the (time, transform) pairs sorted together.
        order = np.argsort(times)
        self._timed[(parent, child)] = _TimedEdge(
            times=times[order], transforms=[transforms[i] for i in order]
        )
        self._static.pop((parent, child), None)
        self._link(parent, child)

    @classmethod
    def from_calibrations(
        cls,
        calibrations: dict[str, np.ndarray],
        ego_times: Sequence[float],
        ego_transforms: Sequence[np.ndarray],
    ) -> "TransformTree":
        """Build a tree from sensor calibrations plus an ego pose series.

        ``calibrations`` maps a sensor frame name to its ``sensor -> ego``
        transform; ``ego_transforms`` is the ``ego -> global`` series sampled at
        ``ego_times``.
        """
        tree = cls()
        for sensor, T in calibrations.items():
            tree.add_transform("ego", sensor, T)
        tree.add_timed_transform("global", "ego", ego_times, ego_transforms)
        return tree

    # -- introspection -----------------------------------------------------
    @property
    def frames(self) -> set[str]:
        """All frame names known to the tree."""
        return set(self._adjacency)

    def _resolve_edge(self, parent: str, child: str, timestamp: float | None) -> np.ndarray:
        if (parent, child) in self._static:
            return self._static[(parent, child)]
        if (parent, child) in self._timed:
            edge = self._timed[(parent, child)]
            if timestamp is None:
                raise TransformLookupError(
                    f"frame pair ({parent!r}, {child!r}) is time dependent; "
                    "pass a timestamp to lookup()"
                )
            return _interpolate_transform(edge, float(timestamp))
        raise TransformLookupError(f"no edge registered for ({parent!r}, {child!r})")

    def lookup(self, src_frame: str, dst_frame: str, timestamp: float | None = None) -> np.ndarray:
        """Return the transform mapping points from ``src_frame`` to ``dst_frame``.

        The chain is resolved by breadth-first search over the (undirected)
        transform graph and composed along the path, inverting edges that are
        traversed backwards.  A clear :class:`TransformLookupError` is raised
        when no path exists or an intermediate time-dependent edge is queried
        without a timestamp.
        """
        if src_frame == dst_frame:
            return np.eye(4, dtype=np.float64)
        if src_frame not in self._adjacency or dst_frame not in self._adjacency:
            missing = src_frame if src_frame not in self._adjacency else dst_frame
            raise TransformLookupError(
                f"frame {missing!r} is not part of the transform tree; "
                f"known frames: {sorted(self.frames)}"
            )

        # BFS from src_frame, remembering how we arrived at each node.
        parent_of: dict[str, tuple[str, str, str]] = {}
        visited = {src_frame}
        queue: deque[str] = deque([src_frame])
        found = False
        while queue:
            node = queue.popleft()
            for neighbour, parent, child in self._adjacency[node]:
                # The adjacency list is stored as undirected edges.
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                parent_of[neighbour] = (node, parent, child)
                if neighbour == dst_frame:
                    found = True
                    queue.clear()
                    break
                queue.append(neighbour)
        if not found:
            raise TransformLookupError(
                f"no transform chain from {src_frame!r} to {dst_frame!r}; "
                f"known frames: {sorted(self.frames)}"
            )

        # Walk back from dst to src, accumulating T_{dst <- node}.
        chain: list[np.ndarray] = []
        node = dst_frame
        while node != src_frame:
            came_from, parent, child = parent_of[node]
            # Edge is stored parent <- child.  Moving from `node` to
            # `came_from` uses the inverse of that edge.
            if node == child:
                T_parent_child = self._resolve_edge(parent, child, timestamp)
                chain.append(invert_transform(T_parent_child))
            else:  # node == parent, going to the child
                T_parent_child = self._resolve_edge(parent, child, timestamp)
                chain.append(T_parent_child)
            node = came_from

        # ``chain`` holds T_{n_{i-1} <- n_i} walking dst back to src, with element
        # 0 being T_{f_{m-1} <- dst}.  The final transform is the product in that
        # same order: T_{src <- dst} = chain[0] @ chain[1] @ ... @ chain[-1].
        out = np.eye(4, dtype=np.float64)
        for T in chain:
            out = out @ T
        return out


def _interpolate_transform(edge: _TimedEdge, timestamp: float) -> np.ndarray:
    """Interpolate a timed edge at ``timestamp`` (clamped at the ends)."""
    times = edge.times
    if timestamp <= times[0]:
        return edge.transforms[0].copy()
    if timestamp >= times[-1]:
        return edge.transforms[-1].copy()
    hi = int(np.searchsorted(times, timestamp, side="right"))
    lo = hi - 1
    span = times[hi] - times[lo]
    alpha = 0.0 if span <= 0 else (timestamp - times[lo]) / span
    T0, T1 = edge.transforms[lo], edge.transforms[hi]
    p0, R0 = T0[:3, 3], T0[:3, :3]
    p1, R1 = T1[:3, 3], T1[:3, :3]
    translation, quaternion = interpolate_pose(
        p0, rotmat_to_quat(R0), p1, rotmat_to_quat(R1), alpha
    )
    return make_transform(translation, quaternion)
