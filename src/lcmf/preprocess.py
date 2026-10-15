"""LiDAR point-cloud preprocessing.

Everything here operates on ``(N, 3)`` or ``(N, 5)`` arrays where the first three
columns are ``x, y, z`` and any extra columns (intensity, per-point time offset,
...) are carried through unchanged.  Unless stated otherwise, points are in the
**sensor or ego frame** as named by the individual function.

The module is pure NumPy except for the optional Open3D voxel-grid helper, which
is imported lazily so the package works on machines without an Open3D wheel.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .geometry import (
    TransformTree,
    interpolate_pose,
    transform_points,
)

__all__ = [
    "voxel_downsample",
    "voxel_downsample_o3d",
    "open3d_available",
    "interpolate_pose",
    "interpolate_poses",
    "ego_motion_compensate",
    "frustum_crop",
    "fit_plane_ransac",
    "remove_ground",
]


# ---------------------------------------------------------------------------
# Voxel downsampling
# ---------------------------------------------------------------------------
def voxel_downsample(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Replace each occupied voxel with the mean of the points inside it.

    A pure-NumPy hash-grid implementation: points are quantised to integer voxel
    keys, the keys are sorted/grouped with :func:`numpy.unique`, and every column
    (``x, y, z`` *and* any extra channels) is averaged within each group.  The
    result is deterministic and independent of input ordering.

    Parameters
    ----------
    pts
        ``(N, C)`` array with ``C >= 3``.
    voxel_size
        Edge length of the cubic voxels, in the same units as ``pts``.

    Returns
    -------
    numpy.ndarray
        ``(M, C)`` array with ``M <= N``, sorted by voxel key.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"expected an (N, >=3) array, got {pts.shape}")
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if pts.shape[0] == 0:
        return pts.copy()

    keys = np.floor(pts[:, :3] / float(voxel_size)).astype(np.int64)
    # Hashing the three integer keys into a single structured scalar makes
    # np.unique use a fast contiguous sort instead of a row-wise lexsort.
    packed = np.ascontiguousarray(keys).view(
        np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
    ).ravel()
    _, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)

    n_groups = counts.shape[0]
    sums = np.empty((n_groups, pts.shape[1]), dtype=np.float64)
    for col in range(pts.shape[1]):
        sums[:, col] = np.bincount(inverse, weights=pts[:, col], minlength=n_groups)
    return sums / counts[:, None]


def open3d_available() -> bool:
    """True when the optional Open3D wheel is importable."""
    try:  # pragma: no cover - trivial import probe
        import open3d  # noqa: F401
    except Exception:
        return False
    return True


def voxel_downsample_o3d(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    """Reference voxel downsampling using Open3D, when it is installed.

    Kept so that :func:`voxel_downsample` can be cross-checked against an
    independent implementation (the test suite asserts the two agree to within
    2% in point count, since the two libraries define the grid origin slightly
    differently).  Only the ``xyz`` columns are preserved by Open3D; any extra
    channels are dropped, which is why the NumPy version remains the default.
    """
    import open3d as o3d  # noqa: PLC0415  (optional dependency)

    pts = np.asarray(pts, dtype=np.float64)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(pts[:, :3])
    down = cloud.voxel_down_sample(voxel_size=float(voxel_size))
    return np.asarray(down.points, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pose interpolation / ego-motion compensation
# ---------------------------------------------------------------------------
def interpolate_poses(
    times: Sequence[float],
    translations: np.ndarray,
    quaternions: np.ndarray,
    query_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised pose interpolation: linear translation, spherical rotation.

    This is the batch form of :func:`lcmf.geometry.interpolate_pose` and is what
    makes per-point ego-motion compensation affordable: a sweep has one distinct
    timestamp per azimuth step, so the whole sweep needs a few hundred (not tens
    of thousands of) interpolations.

    Returns ``(rotations (M, 3, 3), translations (M, 3))`` for the ``M`` query
    times, clamped at both ends of the sampled trajectory.
    """
    times = np.asarray(times, dtype=np.float64)
    translations = np.asarray(translations, dtype=np.float64)
    quaternions = np.asarray(quaternions, dtype=np.float64)
    query = np.atleast_1d(np.asarray(query_times, dtype=np.float64))
    if times.shape[0] < 2:
        raise ValueError("need at least two poses to interpolate")

    hi = np.clip(np.searchsorted(times, query, side="right"), 1, times.shape[0] - 1)
    lo = hi - 1
    span = times[hi] - times[lo]
    span = np.where(np.abs(span) < 1e-12, 1.0, span)
    alpha = np.clip((query - times[lo]) / span, 0.0, 1.0)

    q0 = quaternions[lo]
    q1 = quaternions[hi]
    dot = np.sum(q0 * q1, axis=1)
    flip = dot < 0.0
    q1 = np.where(flip[:, None], -q1, q1)
    dot = np.abs(dot)

    small = dot > 0.9995
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin0 = np.maximum(np.sin(theta0), 1e-12)
    a = alpha[:, None]
    s0 = np.sin((1.0 - alpha) * theta0) / sin0
    s1 = np.sin(alpha * theta0) / sin0
    q_slerp = s0[:, None] * q0 + s1[:, None] * q1
    q_lerp = (1.0 - a) * q0 + a * q1
    q = np.where(small[:, None], q_lerp, q_slerp)
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    q = q / norm

    translations_out = translations[lo] + alpha[:, None] * (translations[hi] - translations[lo])
    return _quat_to_rotmat_batch(q), translations_out


def _quat_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    """``(M, 4)`` ``(w, x, y, z)`` quaternions -> ``(M, 3, 3)`` rotation matrices."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def ego_motion_compensate(
    pts_with_t: np.ndarray,
    ego_poses,
    ref_timestamp: float,
    tree: TransformTree,
    lidar_frame: str = "LIDAR_TOP",
    ego_frame: str = "ego",
    global_frame: str = "global",
) -> np.ndarray:
    """Undo the vehicle's motion inside one LiDAR sweep.

    Points are stored in the sensor frame *at their own capture time*
    (``ref_timestamp + t_offset``), so a static structure is smeared by the
    distance the car travels during the 0.1 s revolution.  Each point is pushed
    to the global frame with the interpolated pose of its capture instant and
    then pulled back into the ego frame **at ``ref_timestamp``**:

    ``p_ego(ref) = T_ego<-global(ref) · T_global<-ego(t_i) · T_ego<-lidar · p_lidar``

    Parameters
    ----------
    pts_with_t
        ``(N, >=4)`` array ``[x, y, z, ..., t_offset]`` in the LiDAR frame; the
        **last** column is the offset within the sweep, in seconds.
    ego_poses
        Ordered sequence of :class:`~lcmf.readers.base.EgoPose` (``ego -> global``).
    ref_timestamp
        Reference (sweep start / frame) timestamp the output is expressed in.
    tree
        Transform tree used for the static ``lidar -> ego`` calibration and for
        ``ego <-> global`` at the reference timestamp.

    Returns
    -------
    numpy.ndarray
        ``(N, C)`` points in the ego frame at ``ref_timestamp``.  Extra columns
        (intensity, offset) are preserved unchanged.
    """
    pts = np.asarray(pts_with_t, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 4:
        raise ValueError(f"expected (N, >=4) [x, y, z, ..., t_offset], got {pts.shape}")
    if pts.shape[0] == 0:
        return pts.copy()

    times = np.asarray([p.timestamp for p in ego_poses], dtype=np.float64)
    translations = np.asarray([p.translation for p in ego_poses], dtype=np.float64)
    quaternions = np.asarray([p.rotation for p in ego_poses], dtype=np.float64)

    t_offsets = pts[:, -1]
    capture_times = ref_timestamp + t_offsets

    unique_t, inverse = np.unique(capture_times, return_inverse=True)
    inverse = inverse.reshape(-1)
    R_u, t_u = interpolate_poses(times, translations, quaternions, unique_t)

    T_lidar_to_ego = tree.lookup(lidar_frame, ego_frame)
    pts_ego_capture = transform_points(T_lidar_to_ego, pts[:, :3])

    pts_global = np.einsum("nij,nj->ni", R_u[inverse], pts_ego_capture) + t_u[inverse]

    T_ego_from_global = tree.lookup(global_frame, ego_frame, ref_timestamp)
    pts_ref = transform_points(T_ego_from_global, pts_global)

    out = pts.copy()
    out[:, :3] = pts_ref
    return out


# ---------------------------------------------------------------------------
# Frustum cropping
# ---------------------------------------------------------------------------
def frustum_crop(
    pts_lidar: np.ndarray,
    tree: TransformTree,
    camera: str,
    K: np.ndarray,
    image_size: tuple[int, int],
    lidar_frame: str = "LIDAR_TOP",
    min_depth: float = 1.0,
    max_depth: float = 80.0,
    timestamp: float | None = None,
) -> np.ndarray:
    """Boolean mask of LiDAR points that land inside a camera's image frustum.

    The LiDAR cloud is transformed through the full ``lidar -> ego -> camera``
    chain held by ``tree`` (so any calibration mistake shows up here first) and
    then tested against the pinhole frustum via
    :func:`lcmf.geometry.clip_to_frustum`.

    Returns a boolean mask; index the original array with it to get the points::

        mask = frustum_crop(pts, tree, "CAM_FRONT", K, (1600, 900))
        visible = pts[mask]
    """
    from .geometry import clip_to_frustum  # local import keeps the module import graph flat

    T_cam_from_lidar = tree.lookup(lidar_frame, camera, timestamp)
    pts_cam = transform_points(T_cam_from_lidar, np.asarray(pts_lidar, dtype=np.float64)[:, :3])
    width, height = image_size
    return clip_to_frustum(pts_cam, K, width, height, min_depth, max_depth)


# ---------------------------------------------------------------------------
# Ground removal
# ---------------------------------------------------------------------------
def fit_plane_ransac(
    pts: np.ndarray,
    distance_threshold: float = 0.15,
    num_iterations: int = 200,
    seed: int = 0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Robustly fit the dominant plane (the ground) with RANSAC.

    Three random points define a candidate plane; the plane with the most
    inliers within ``distance_threshold`` wins.  A final least-squares refit of
    the inliers removes the noise introduced by the random sampling.

    Returns ``(normal, offset, inlier_mask)`` where the plane is
    ``normal · p + offset = 0`` with ``|normal| = 1``.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"expected an (N, >=3) array, got {pts.shape}")
    if pts.shape[0] < 3:
        raise ValueError("need at least three points to fit a plane")

    xyz = pts[:, :3]
    rng = np.random.default_rng(seed)
    n = xyz.shape[0]
    best_count = -1
    best_mask = np.zeros(n, dtype=bool)
    best_normal = np.array([0.0, 0.0, 1.0])
    best_offset = 0.0

    for _ in range(int(num_iterations)):
        idx = rng.choice(n, size=3, replace=False)
        a, b, c = xyz[idx]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        offset = -float(normal @ a)
        dist = np.abs(xyz @ normal + offset)
        mask = dist <= distance_threshold
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
            best_normal = normal
            best_offset = offset

    if best_count >= 3:
        inliers = xyz[best_mask]
        centroid = inliers.mean(axis=0)
        # Smallest singular vector of the centred inliers is the plane normal.
        _, _, vh = np.linalg.svd(inliers - centroid, full_matrices=False)
        normal = vh[-1]
        if normal[2] < 0.0:
            normal = -normal
        offset = -float(normal @ centroid)
        dist = np.abs(xyz @ normal + offset)
        best_mask = dist <= distance_threshold
        best_normal, best_offset = normal, offset
    return best_normal, best_offset, best_mask


def remove_ground(
    pts: np.ndarray,
    z_threshold: float | None = None,
    *,
    method: str = "ransac",
    distance_threshold: float = 0.15,
    num_iterations: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """Mask of points that are *not* ground.

    Two strategies are supported:

    ``method="z"``
        A fixed height cut: points with ``z <= z_threshold`` are ground.  Cheap
        and predictable when the sensor is already levelled and the ego pose is
        known.
    ``method="ransac"``
        A RANSAC plane fit that copes with pitch/roll and sloped terrain.  The
        ground is whatever lies within ``distance_threshold`` of the fitted
        plane; ``z_threshold`` acts as a sanity limit when supplied.

    Returns a boolean mask that is ``True`` for the points worth keeping.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.zeros((0,), dtype=bool)

    if method == "z":
        if z_threshold is None:
            raise ValueError("method='z' requires z_threshold")
        return pts[:, 2] > float(z_threshold)

    if method != "ransac":
        raise ValueError(f"unknown ground-removal method {method!r}")

    normal, offset, ground_mask = fit_plane_ransac(
        pts, distance_threshold=distance_threshold, num_iterations=num_iterations, seed=seed
    )
    keep = ~ground_mask
    if z_threshold is not None:
        # Only call a point ground if it is *also* below the height limit.
        keep |= pts[:, 2] > float(z_threshold)
    return keep
