# DuckDB query results

## `dataset_totals`

Dataset scale: records, segments, cameras, frames and LiDAR points.

| num_records | num_segments | num_cameras | num_frames | num_objects | total_lidar_points | total_voxel_points | total_points_in_frustum | mean_points_in_frustum | mean_objects_per_record |
|---|---|---|---|---|---|---|---|---|---|
| 72,000 | 1,200 | 3 | 24,000 | 537,480 | 1,034,622,885 | 552,829,632 | 76,271,676 | 1,059.3288 | 7.465 |

## `objects_per_category`

Object histogram by category with mean LiDAR support and range.

| category | num_objects | mean_lidar_points | median_lidar_points | mean_range_m |
|---|---|---|---|---|
| vehicle.car | 379,920 | 31.33 | 9 | 22.94 |
| human.pedestrian.adult | 157,560 | 11.24 | 4 | 18.5 |

## `mean_points_by_range_bucket`

Mean LiDAR points per object in the 0-20 / 20-40 / 40+ m bands.

| range_bucket | num_objects | mean_lidar_points | median_lidar_points | mean_occlusion_ratio |
|---|---|---|---|---|
| 0-20 m | 276,318 | 45.49 | 31 | 0.0407 |
| 20-40 m | 190,284 | 5.25 | 3 | 0.0572 |
| 40+ m | 70,878 | 1.47 | 1 | 0.0474 |

## `visible_fraction`

Fraction of annotated objects that land inside the camera frustum.

| category | num_objects | num_visible | visible_fraction |
|---|---|---|---|
| vehicle.car | 379,920 | 123,521 | 0.3251 |
| human.pedestrian.adult | 157,560 | 38,054 | 0.2415 |

## `discrepancy_rate_per_segment`

Per-segment flag rate and score distribution (top 30 by flagged records).

| segment_id | num_records | num_flagged | flag_rate | mean_score | max_score |
|---|---|---|---|---|---|
| seg_0003 | 60 | 60 | 1 | 1 | 1 |
| seg_0019 | 60 | 60 | 1 | 1 | 1 |
| seg_0025 | 60 | 60 | 1 | 1 | 1 |
| seg_0026 | 60 | 60 | 1 | 1 | 1 |
| seg_0031 | 60 | 60 | 1 | 0.9483 | 1 |
| seg_0035 | 60 | 60 | 1 | 1 | 1 |
| seg_0074 | 60 | 60 | 1 | 1 | 1 |
| seg_0077 | 60 | 60 | 1 | 1 | 1 |
| seg_0081 | 60 | 60 | 1 | 1 | 1 |
| seg_0090 | 60 | 60 | 1 | 1 | 1 |
| seg_0095 | 60 | 60 | 1 | 1 | 1 |
| seg_0127 | 60 | 60 | 1 | 1 | 1 |
| seg_0133 | 60 | 60 | 1 | 1 | 1 |
| seg_0145 | 60 | 60 | 1 | 1 | 1 |
| seg_0148 | 60 | 60 | 1 | 1 | 1 |
| seg_0158 | 60 | 60 | 1 | 1 | 1 |
| seg_0159 | 60 | 60 | 1 | 0.9875 | 1 |
| seg_0162 | 60 | 60 | 1 | 1 | 1 |
| seg_0168 | 60 | 60 | 1 | 1 | 1 |
| seg_0169 | 60 | 60 | 1 | 1 | 1 |
| seg_0171 | 60 | 60 | 1 | 1 | 1 |
| seg_0179 | 60 | 60 | 1 | 1 | 1 |
| seg_0199 | 60 | 60 | 1 | 0.9975 | 1 |
| seg_0217 | 60 | 60 | 1 | 1 | 1 |
| seg_0237 | 60 | 60 | 1 | 1 | 1 |
| seg_0244 | 60 | 60 | 1 | 1 | 1 |
| seg_0255 | 60 | 60 | 1 | 1 | 1 |
| seg_0268 | 60 | 60 | 1 | 1 | 1 |
| seg_0276 | 60 | 60 | 1 | 1 | 1 |
| seg_0291 | 60 | 60 | 1 | 1 | 1 |

## `hard_frames`

Top-20 hardest frames: very few points in the frustum plus a high discrepancy score.

| segment_id | frame_index | camera | num_points_in_frustum | num_objects | discrepancy_flag | discrepancy_type | discrepancy_score | difficulty |
|---|---|---|---|---|---|---|---|---|
| seg_0081 | 14 | CAM_FRONT_RIGHT | 0 | 11 | 1 | construction_obstacle | 1 | 100 |
| seg_0809 | 9 | CAM_FRONT_LEFT | 0 | 6 | 1 | construction_obstacle | 1 | 100 |
| seg_0750 | 7 | CAM_FRONT | 0 | 9 | 1 | construction_obstacle | 1 | 100 |
| seg_0750 | 8 | CAM_FRONT_LEFT | 0 | 9 | 1 | construction_obstacle | 1 | 100 |
| seg_0400 | 12 | CAM_FRONT_LEFT | 0 | 5 | 1 | construction_obstacle | 1 | 100 |
| seg_1052 | 8 | CAM_FRONT | 0 | 8 | 1 | construction_obstacle | 1 | 100 |
| seg_1052 | 9 | CAM_FRONT | 0 | 8 | 1 | construction_obstacle | 1 | 100 |
| seg_0035 | 15 | CAM_FRONT_RIGHT | 0 | 4 | 1 | construction_obstacle | 1 | 100 |
| seg_0162 | 4 | CAM_FRONT | 0 | 3 | 1 | construction_obstacle | 1 | 100 |
| seg_0162 | 8 | CAM_FRONT | 0 | 3 | 1 | construction_obstacle | 1 | 100 |
| seg_0162 | 9 | CAM_FRONT | 0 | 3 | 1 | construction_obstacle | 1 | 100 |
| seg_0293 | 16 | CAM_FRONT_RIGHT | 0 | 12 | 1 | construction_obstacle | 1 | 100 |
| seg_1052 | 9 | CAM_FRONT_LEFT | 0 | 8 | 1 | construction_obstacle | 1 | 100 |
| seg_0632 | 12 | CAM_FRONT | 0 | 10 | 1 | construction_obstacle | 1 | 100 |
| seg_0765 | 7 | CAM_FRONT | 0 | 9 | 1 | construction_obstacle | 1 | 100 |
| seg_0217 | 6 | CAM_FRONT_LEFT | 0 | 10 | 1 | construction_obstacle | 1 | 100 |
| seg_0217 | 11 | CAM_FRONT_LEFT | 0 | 10 | 1 | construction_obstacle | 1 | 100 |
| seg_0217 | 12 | CAM_FRONT_LEFT | 0 | 10 | 1 | construction_obstacle | 1 | 100 |
| seg_0400 | 11 | CAM_FRONT | 0 | 5 | 1 | construction_obstacle | 1 | 100 |
| seg_0632 | 13 | CAM_FRONT_LEFT | 0 | 10 | 1 | construction_obstacle | 1 | 100 |
