# Processed dataset schema

Version: **1.0.0** (`lcmf.records.RECORD_SCHEMA_VERSION`)

The pipeline writes one Parquet **row per `(frame, camera)` pair**. A row is
self-contained: it carries the calibration that was used, the per-object
features, the map context and the discrepancy verdict, so a training job never
has to re-open the raw logs.

The schema is a `pyarrow.Schema` object in `src/lcmf/records.py`; every record is
validated against it before being written (`validate_record`), and the schema is
documented here field by field. Adding, removing or retyping a field means
bumping `RECORD_SCHEMA_VERSION`.

## Dataset layout

```
data/processed/
├── _pipeline_stats.json                       # run statistics + failure report
├── segment_bucket=00/
│   ├── camera=CAM_FRONT/
│   │   ├── part-<pid>-<n>-<uuid>-0.parquet
│   │   └── ...
│   ├── camera=CAM_FRONT_LEFT/
│   └── camera=CAM_FRONT_RIGHT/
├── segment_bucket=01/
└── ...
```

* **Partitioning** is hive-style on `segment_bucket` and `camera`.
  `segment_bucket = crc32(segment_id) % cfg.segment_buckets` (default 64), which
  is stable across runs and spreads segments over buckets without needing to know
  the segment count up front. DuckDB reconstructs both columns from the paths, so
  `SELECT * FROM read_parquet('data/processed/**/*.parquet')` just works.
* **Compression** is zstd at level 9. Files are appended, never rewritten: each
  flush of the batch pipeline adds new uniquely-named files to the partitions it
  touched, which is what keeps the writer's memory bounded.
* Because the partitions live in the directory *names* as well as in the file
  columns, a reader that disables hive partitioning would silently lose them —
  `lcmf.query.create_view` therefore leaves hive partitioning on.

## Columns

### Identity

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | `"1.0.0"`; the contract for this row |
| `segment_id` | string | log segment, e.g. `seg_0042` |
| `segment_bucket` | int32 | `crc32(segment_id) % 64` (partition key) |
| `frame_index` | int32 | 0-based frame index inside the segment |
| `timestamp` | float64 | frame reference time in seconds (the LiDAR sweep start) |
| `camera` | string | `CAM_FRONT` / `CAM_FRONT_LEFT` / `CAM_FRONT_RIGHT` (partition key) |

### Stage counts

Point counts at each preprocessing step, all measured on the same frame.

| Field | Type | Meaning |
|---|---|---|
| `num_points_raw` | int32 | points as read from the log |
| `num_points_voxel` | int32 | after `voxel_downsample` (`cfg.voxel_size`, default 0.2 m) |
| `num_points_motion_compensated` | int32 | after ego-motion compensation (same count; the stage moves points, it does not drop them) |
| `num_points_non_ground` | int32 | points kept by `remove_ground` |
| `num_points_in_frustum` | int32 | voxel points that project inside **this** camera's image with depth in `[min_depth, max_depth]` |
| `num_points_associated` | int32 | voxel points inside at least one annotated 3D box |

### Calibration and projection

| Field | Type | Meaning |
|---|---|---|
| `projection_transform` | list&lt;float64&gt; × 16 | the **ego → camera** 4×4 homogeneous matrix actually used, row-major. Composing it with the inverse of the stored `ego_pose`... see `docs/COORDINATE_FRAMES.md` for the full chain. |
| `image_width`, `image_height` | int32 | image size in pixels (1600 × 900 here) |

The camera intrinsics themselves are not duplicated per row: they are fixed for
the dataset and are stored in each segment's `segment.json`
(`sensors[CAM_*].intrinsics`). `projection_transform` is the part that changes
per frame.

### Objects

`objects` is a `list<struct<...>>`, one entry per annotation in the frame,
ordered as the annotations appear in `annotations.json`. All spatial values are in
the **ego frame at `timestamp`**, with nuScenes `wlh` box ordering
(`size = [width, length, height]`).

| Field | Type | Meaning |
|---|---|---|
| `track_id` | string | instance id from the log |
| `category` | string | nuScenes-style category, e.g. `vehicle.car` |
| `num_lidar_points` | int32 | voxel points associated with this box |
| `range_m` | float64 | distance from the ego origin to the box centre |
| `mean_depth_m` | float64 | mean distance of the associated points (the LiDAR's view of the object) |
| `nearest_point_range_m` | float64 | range of the closest associated point |
| `visible` | bool | the projected box footprint is ≥ 2 × 2 px inside the image |
| `bbox2d` | list&lt;float32&gt; × 4 | `[x1, y1, x2, y2]` of the **projected annotated corners**, clipped to the image; `null` when nothing projects in front of the camera |
| `bbox2d_points` | list&lt;float32&gt; × 4 | `[x1, y1, x2, y2]` hull of the **projected sweep points** that landed on the object; `null` when no point is in the frustum. Comparing this with `bbox2d` is the projection-accuracy metric |
| `num_points_in_frustum` | int32 | associated points that project inside the image |
| `occlusion_ratio` | float64 | `num_lidar_points / expected_points(range)`, where `expected` is an inverse-square sensor model calibrated at 150 points @ 20 m. Values well below 1 suggest a partially occluded object |
| `center_ego` | list&lt;float32&gt; × 3 | box centre in the ego frame |
| `size` | list&lt;float32&gt; × 3 | `[width, length, height]` |
| `yaw` | float32 | box yaw about +z in the ego frame, radians |

### Map context

| Field | Type | Meaning |
|---|---|---|
| `ego_lane_id` | string | id of the nearest lane centre-line in the 50 m map crop (`""` when the crop has no lanes) |
| `lateral_offset_m` | float64 | signed distance from the ego to that centre-line, **positive to the left** of the lane direction |
| `heading_error_rad` | float64 | angle between the lane tangent and the ego heading, wrapped to `[-π, π]` |
| `distance_to_intersection_m` | float64 | distance to the nearest intersection polygon (0 if inside); `-1` when there is none in the crop |
| `in_crosswalk_zone` | bool | ego origin within 2 m of a crosswalk polygon |
| `num_lanes_within_50m` | int32 | lanes present in the map crop |

### Discrepancy

| Field | Type | Meaning |
|---|---|---|
| `discrepancy_flag` | bool | `discrepancy_score > cfg.discrepancy_threshold` (default 0.5) |
| `discrepancy_score` | float64 | score of the best rule, in `[0, 1]` |
| `discrepancy_type` | string | `construction_obstacle` \| `missing_lane` \| `geometry_mismatch` \| `none` |

The three rules and their scores are described in `docs/COORDINATE_FRAMES.md`'s
sibling section of the README and implemented in `src/lcmf/mapping.py`. Note that
the flag is a *frame-level* verdict: all three cameras of a frame share it,
because the evidence is LiDAR-and-map evidence, not camera evidence.

### Artefacts

| Field | Type | Meaning |
|---|---|---|
| `overlay_path` | string \| null | path to a QA projection overlay for this row, when one was rendered. Always `null` for the batch pipeline (QA is rendered on demand) |

## Example query

```sql
-- mean LiDAR support per category in the 0-20 m band, for the front camera
SELECT o.category,
       count(*)                          AS objects,
       round(avg(o.num_lidar_points), 2) AS mean_points
FROM read_parquet('data/processed/**/*.parquet')
     , unnest(objects) AS t(o)
WHERE camera = 'CAM_FRONT' AND o.range_m < 20
GROUP BY 1
ORDER BY objects DESC;
```
