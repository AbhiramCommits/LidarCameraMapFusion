# Coordinate frames and the transform chain

Everything spatial in `lcmf` follows the conventions below. They are the same
conventions nuScenes uses, so an annotation from the devkit can be dropped into
the pipeline unchanged.

## 1. Frame definitions

| Frame | Axes | Origin | Notes |
|---|---|---|---|
| `LIDAR_TOP` | `x` forward, `y` left, `z` up | sensor centre | right-handed; 1.84 m above the ground in the ego frame. This is the synthetic mounting; on nuScenes `x` points right and `y` forward, which the calibration takes care of |
| `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT` | `x` right, `y` down, `z` forward | camera optical centre | the **OpenCV optical convention** |
| `ego` | `x` forward, `y` left, `z` up | rear-axle centre, on the ground plane | right-handed |
| `global` (a.k.a. map/world) | `x` east, `y` north, `z` up | map origin | right-handed |

The camera frame is the odd one out on purpose: a pinhole projection is only a
plain `u = fx·x/z + cx` when `z` points along the optical axis and `y` points
down, and pretending otherwise is a classic source of mirrored images.

## 2. Quaternions

Quaternions are `(w, x, y, z)` — scalar part first, matching nuScenes and scipy's
default. `q` and `-q` encode the same rotation, so code that compares
quaternions must compare rotations (`quat_to_rotmat`) rather than components.

```python
R = quat_to_rotmat(q)             # (w, x, y, z) -> 3x3, normalises internally
q = rotmat_to_quat(R)             # Shepperd's method, stable at 180 degrees
q = slerp(q0, q1, alpha)          # shortest arc, nlerp fallback when q0 ~ q1
```

## 3. Homogeneous transforms

A transform `T` is a 4×4 matrix acting on homogeneous **column** vectors:

```
p_dst = T · [x, y, z, 1]ᵀ
```

so the translation lives in `T[:3, 3]` and the rotation in `T[:3, :3]`.

```python
T = make_transform(translation, quaternion)   # [[R, t], [0, 0, 0, 1]]
T_inv = invert_transform(T)                   # [[Rᵀ, -Rᵀt], [0, 0, 0, 1]]
T = compose(A, B, C)                          # == A @ B @ C
pts_dst = transform_points(T, pts_src)        # (N, 3) in, (N, 3) out
```

`invert_transform` exploits rigidity (`R⁻¹ = Rᵀ`) instead of `np.linalg.inv`:
it is faster and exactly orthonormal. The test suite asserts it agrees with
`np.linalg.inv` to `1e-10` and that `T · T⁻¹` round-trips points to `1e-9`.

## 4. Naming: `T_<to>_from_<from>`

Every transform variable is named after the direction it maps *into* and *from*.
`T_ego_from_lidar` takes points expressed in the LiDAR frame and produces points
in the ego frame. This makes the composition order readable:

```
p_cam = T_cam_from_ego · T_ego_from_lidar · p_lidar
```

## 5. The transform tree

`lcmf.geometry.TransformTree` stores each edge as **`parent <- child`**: an edge
registered with `add_transform("ego", "lidar", T)` holds `T_ego_from_lidar`.
Edges are time-dependent (the ego pose) or static (calibrations).

```python
tree = TransformTree.from_calibrations(
    {"LIDAR_TOP": T_ego_from_lidar, "CAM_FRONT": T_ego_from_cam_front},
    ego_times, [T_global_from_ego(t) for t in ego_times],
)
T = tree.lookup(src_frame, dst_frame, timestamp)   # returns T_dst_from_src
```

`lookup` runs a breadth-first search over the undirected transform graph,
composing the hops from `src` to `dst` and inverting any edge that is traversed
against its stored direction:

```
chain = [T_{n_{i-1} ← n_i}]  for the path dst = n_m, n_{m-1}, …, n_0 = src
T_dst_from_src = chain[0] · chain[1] · … · chain[m-1]
```

**The argument order matters** — `tree.lookup("global", "ego", t)` returns
`T_ego_from_global`, not `T_global_from_ego`. Every call site in the codebase
names its variable after the returned direction so a mistake is visible at a
glance. Time-dependent edges are interpolated: linear in translation, spherical
(`slerp`) in rotation, clamped outside the sampled range; asking for a timed edge
without a timestamp raises `TransformLookupError`, as does an unreachable frame
(the message lists the frames that do exist).

## 6. The LiDAR-to-camera chain, end to end

For a frame whose reference timestamp is `t_ref` and a point stored as
`p_lidar = [x, y, z, intensity, t_offset]`:

1. **Resolve the chain** — `T_cam_from_lidar = T_cam_from_ego · T_ego_from_lidar`.
   Both factors come out of the tree; the whole first stage is
   `fusion.project_lidar_to_camera`.
2. **Project** — with `p_cam = [X, Y, Z]ᵀ`:

   ```
   u = fx · X/Z + cx
   v = fy · Y/Z + cy
   depth = Z
   ```

   Points with `Z <= 0` are behind the lens: `Z` is guarded to `NaN` before the
   division so they come back as non-finite instead of raising, and the frustum
   test rejects them.
3. **Clip** — a point survives when

   ```
   min_depth ≤ Z ≤ max_depth  and  0 ≤ u < width  and  0 ≤ v < height
   ```

   with `min_depth = 1.0 m` and `max_depth = 80.0 m` by default.

The C++ kernel in `cpp/projection.cpp` implements steps 1-3 with exactly the same
operation order, which is why the benchmark finds them **bit-identical**
(`max_abs_uv_diff == 0`) rather than merely close.

## 7. Ego-motion compensation

A real LiDAR driver emits every return in the sensor frame *at its own capture
time*, while the frame is timestamped at the start of the 0.1 s revolution. A
static structure therefore appears smeared by however far the car moved during
the sweep. `preprocess.ego_motion_compensate` undoes exactly that, per point:

```
t_i     = t_ref + t_offset
p_global = T_global_from_ego(t_i) · T_ego_from_lidar · p_lidar
p_ego_ref = T_ego_from_global(t_ref) · p_global
```

`T_global_from_ego(t_i)` is the interpolated ego pose at the point's own capture
instant — the key to the whole stage, and the reason `TransformTree` supports
timed edges. Because a sweep has one distinct timestamp per azimuth step, the
implementation interpolates a few hundred poses per frame (vectorised in
`preprocess.interpolate_poses`) rather than tens of thousands.

The synthetic generator exploits this deliberately: it stores points in the
sensor frame at capture time, so the compensation stage has a measurable effect
(reported in `results/REPORT.md`): about 0.6 m per static point on average. The
public nuScenes release has no per-point times, so the stage does nothing there.

## 7b. Cameras fire at their own time

In nuScenes each camera image has its own timestamp, tens of milliseconds away from
the LiDAR sweep. Points in the ego frame at the LiDAR time are therefore carried
through `global` to the ego pose at the camera time before they are projected:

```
p_cam = T_cam_from_ego · T_ego_from_global(t_cam) · T_global_from_ego(t_lidar) · p_ego
```

## 8. Boxes

`box_to_corners(center, size, yaw)` follows the nuScenes devkit exactly:

* `size = [width, length, height]`,
* `length` runs along the box's local `x`, `width` along local `y`,
* `yaw` rotates about `+z` (right-hand rule),
* the eight corners come back top face first.

A point is inside the box when its coordinates in the box's local frame satisfy
`|x| ≤ length/2`, `|y| ≤ width/2`, `|z| ≤ height/2`, which is what
`points_in_box` computes (and what the brute-force corner-based test in
`tests/test_geometry.py` cross-checks).

## 9. Map geometry

Lanes are stored as polylines in `global`; the pipeline moves them into the ego
frame with `T_ego_from_global(timestamp)` before any comparison, so "the ego's
lateral offset from the lane" is a signed distance in the ego frame —
positive to the left of the lane's direction of travel. A lane's drivable polygon
is its surveyed outline when the map has one (nuScenes lanes do), and otherwise the
centre-line buffered by `width/2` along its local left normal.
