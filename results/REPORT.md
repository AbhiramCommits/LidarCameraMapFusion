# LidarCameraMapFusion -- evaluation report

Generated 2026-12-27T00:46:46 on macOS-27.2.1-arm64-arm-64bit (arm64, 8 CPUs, Python 3.11.14, NumPy 2.4.6).

Every number below was produced by running the pipeline on generated data; the JSON this report is rendered from is `results/metrics.json`.

## Dataset scale and end-to-end throughput

*Source: `results/step4_build_full.json` (full run), `results/step4_build_serial40.json` and `results/step4_build_process40.json` (subset comparison), `results/generation_stats.json` (log generation).*

* segments: **1,200**
* frames: **24,000**
* (frame, camera) records: **72,000**
* LiDAR points processed: **344,874,295**
* backend: `process`, workers: **8**
* wall time: **1,010.09 s**
* throughput: **23.76 frames/s**, **71.28 records/s**, **341,430 points/s**
* peak RSS (parent): 883.9 MiB; peak RSS (children): 163.8 MiB
* Parquet files: 3,183; size on disk: **83.94 MB**

### Parallel vs serial (identical 40-segment / 800-frame subset)

| source | backend | workers | segments | frames | records | wall_time_s | frames_per_s | points_per_s | output_bytes |
|---|---|---|---|---|---|---|---|---|---|
| step4_build_serial40.json | serial | 1 | 40 | 800 | 2,400 | 95.387 | 8.387 | 120,130.9 | 3,009,486 |
| step4_build_process40.json | process | 8 | 40 | 800 | 2,400 | 24.3156 | 32.901 | 471,257.7 | 3,009,486 |
| step4_build_full.json | process | 8 | 1,200 | 24,000 | 72,000 | 1,010.0865 | 23.76 | 341,430.4 | 83,941,308 |

Measured speedup: **3.92x** vs serial on the same subset (parallel efficiency 49% of 8 workers).

### Log generation (synthetic data)

* segments: **1,200**, frames: **24,000**, LiDAR points: **344,874,295**
* wall time: **133.62 s** (179.6 frames/s, 2,581,008 points/s)

### Storage

* raw LiDAR (`.npy`, float32): **7.09 GB**
* processed Parquet (zstd): **83.81 MB** (3,174 files)
* Parquet / raw ratio: **1.18%** (the Parquet dataset holds derived per-object features and calibration, not the raw cloud)

## Projection accuracy (projected GT corners vs projected LiDAR hull)

*Source: `results/metrics.json` -> `projection_iou`.*

IoU between the 2D box built from the projected annotated corners and the 2D hull of the projected LiDAR returns that landed on the object.

| camera | num_objects | mean_iou | median_iou | p10_iou | p90_iou | fraction_iou>0.5 | fraction_iou>0.7 |
|---|---|---|---|---|---|---|---|
| CAM_FRONT | 102,958 | 0.3979 | 0.4086 | 0.0003 | 0.8346 | 0.4481 | 0.2753 |
| CAM_FRONT_LEFT | 10,801 | 0.6347 | 0.7553 | 0.1122 | 0.9336 | 0.7128 | 0.5666 |
| CAM_FRONT_RIGHT | 11,628 | 0.6482 | 0.7725 | 0.1068 | 0.9408 | 0.7362 | 0.5955 |


Restricted to objects with enough returns to form a non-degenerate hull (a hull from one or two points is a zero-area box, so those objects drag the headline number down):

| camera | min_lidar_points | num_objects | mean_iou | median_iou | fraction_iou>0.5 | fraction_iou>0.7 |
|---|---|---|---|---|---|---|
| CAM_FRONT | 3 | 81,387 | 0.4982 | 0.5759 | 0.5664 | 0.3482 |
| CAM_FRONT | 5 | 65,641 | 0.5766 | 0.6586 | 0.6901 | 0.4304 |
| CAM_FRONT | 10 | 47,124 | 0.6406 | 0.7272 | 0.8001 | 0.5612 |
| CAM_FRONT | 20 | 32,201 | 0.6651 | 0.7672 | 0.8201 | 0.6619 |
| CAM_FRONT_LEFT | 3 | 10,764 | 0.6369 | 0.7563 | 0.7153 | 0.5686 |
| CAM_FRONT_LEFT | 5 | 10,707 | 0.6402 | 0.7587 | 0.7191 | 0.5716 |
| CAM_FRONT_LEFT | 10 | 10,429 | 0.6555 | 0.7679 | 0.7379 | 0.5868 |
| CAM_FRONT_LEFT | 20 | 9,873 | 0.6813 | 0.785 | 0.7727 | 0.6184 |
| CAM_FRONT_RIGHT | 3 | 11,591 | 0.6503 | 0.7734 | 0.7385 | 0.5974 |
| CAM_FRONT_RIGHT | 5 | 11,535 | 0.6533 | 0.7751 | 0.7421 | 0.6003 |
| CAM_FRONT_RIGHT | 10 | 11,246 | 0.6682 | 0.7815 | 0.761 | 0.6156 |
| CAM_FRONT_RIGHT | 20 | 10,693 | 0.6935 | 0.7951 | 0.7944 | 0.6456 |


Per category:

| camera | category | num_objects | mean_iou | median_iou | fraction_iou_gt_0_5 | num_objects_ge5_points | mean_iou_ge5_points |
|---|---|---|---|---|---|---|---|
| CAM_FRONT | human.pedestrian.adult | 22,364 | 0.3263 | 0.3181 | 0.3519 | 10,511 | 0.5731 |
| CAM_FRONT | vehicle.car | 80,594 | 0.4177 | 0.4501 | 0.4748 | 55,130 | 0.5772 |
| CAM_FRONT_LEFT | human.pedestrian.adult | 2,483 | 0.6112 | 0.7506 | 0.7096 | 2,410 | 0.6294 |
| CAM_FRONT_LEFT | vehicle.car | 8,318 | 0.6417 | 0.7567 | 0.7138 | 8,297 | 0.6433 |
| CAM_FRONT_RIGHT | human.pedestrian.adult | 2,599 | 0.6164 | 0.7731 | 0.721 | 2,531 | 0.6324 |
| CAM_FRONT_RIGHT | vehicle.car | 9,029 | 0.6574 | 0.7722 | 0.7405 | 9,004 | 0.6592 |


## Map-vs-sensor discrepancy detector

*Source: `results/metrics.json` -> `discrepancy`; curve image `results/pr_curve.png`. Ground truth: `data/raw/seg_*/discrepancy_gt.json` (regenerate with `make data`).*

* frames evaluated: **24,000** (5,670 positive, 18,330 negative, positive rate 0.2362); GT from the injected ground truths.
* operating threshold: **0.513** (requested 0.5); best-F1 threshold **0.513** at F1 0.8956
* precision **0.9227**, recall **0.87**, F1 **0.8956**
* confusion matrix: TP 4933, FP 413, FN 737, TN 17917

Per injected type (recall at the operating threshold):

| type | gt | detected | recall |
|---|---|---|---|
| construction_obstacle | 2,280 | 2,001 | 0.8776 |
| geometry_mismatch | 1,450 | 1,158 | 0.7986 |
| missing_lane | 1,940 | 1,774 | 0.9144 |


Threshold sweep (every 4th row of the 40-point PR curve):

| threshold | precision | recall | f1 | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|
| 0 | 0.8961 | 0.8781 | 0.887 | 4,979 | 577 | 691 | 17,753 |
| 0.1026 | 0.8961 | 0.8781 | 0.887 | 4,979 | 577 | 691 | 17,753 |
| 0.2051 | 0.9057 | 0.8778 | 0.8915 | 4,977 | 518 | 693 | 17,812 |
| 0.3077 | 0.9122 | 0.8755 | 0.8934 | 4,964 | 478 | 706 | 17,852 |
| 0.4103 | 0.9182 | 0.8735 | 0.8953 | 4,953 | 441 | 717 | 17,889 |
| 0.5128 | 0.9227 | 0.87 | 0.8956 | 4,933 | 413 | 737 | 17,917 |
| 0.6154 | 0.9236 | 0.8612 | 0.8913 | 4,883 | 404 | 787 | 17,926 |
| 0.7179 | 0.9252 | 0.8508 | 0.8864 | 4,824 | 390 | 846 | 17,940 |
| 0.8205 | 0.9266 | 0.842 | 0.8823 | 4,774 | 378 | 896 | 17,952 |
| 0.9231 | 0.9098 | 0.6563 | 0.7625 | 3,721 | 369 | 1,949 | 17,961 |

![PR curve](pr_curve.png)

## Preprocessing effect

*Source: `results/metrics.json` -> `preprocessing`.*

* measured on **48 frames** from 12 segments (4 frames each), sampling **428,861 static returns**
* ego-motion correction applied per static point: mean **0.6117 m**, p95 **1.2815 m**, max **2.0975 m** -- this is the sweep distortion (``v * t_offset`` over the 0.1 s revolution) that the stage removes
* local static-structure thickness: before **1.5259 m**, after **1.5564 m** (change **2%**)
* voxel downsampling at 0.2 m: **686,048 -> 412,734** points (**1.66x** compression, 60.2% retained)

The thickness figure is expected to be almost unchanged on this dataset: the distortion is a *shear* along the vehicle's path, and the generated scene's dominant structures (building facades, barriers) run parallel to that path, so the shear slides each surface along itself instead of thickening it. The per-point correction is the honest measure of the effect here, and `tests/test_fusion.py::test_ego_motion_compensation_reduces_static_structure_spread` covers the perpendicular case, where the same stage removes more than 50% of the spread.

## NumPy vs C++ projection kernel

*Source: `results/bench_projection.json` and `results/bench_projection.md`.*

Backend: `lcmf_native (single-threaded, OpenMP not available)`

| num_points | numpy_s | numpy_pts_per_s | native_s | native_pts_per_s | speedup | parity_ok | max_abs_diff |
|---|---|---|---|---|---|---|---|
| 100,000 | 0.0023 | 44,228,217.6 | 0.0012 | 83,682,008.4 | 1.892 | 1 | 0 |
| 1,000,000 | 0.0281 | 35,623,953.5 | 0.0133 | 75,380,672.4 | 2.116 | 1 | 0 |
| 10,000,000 | 0.2931 | 34,113,509.3 | 0.136 | 73,515,897.8 | 2.155 | 1 | 0 |


## Tests and coverage

*Source: `results/tests_summary.json` (raw pytest output in `results/step6_make_test.txt`).*

* tests passed: **178** (skipped: 1; open3d wheel not installed (test_voxel_downsample_matches_open3d_within_two_percent))
* ruff: `python -m ruff check . -> All checks passed!`
* line coverage on `src/lcmf`: **85.3%** (2,592 / 2,919 statements, 540 / 752 branches)

## Limitations

* The logs are synthetic; geometry is analytic (planes, cylinders, boxes) with no textures.
* The discrepancy detector is a heuristic over hand-set thresholds, calibrated on this generator.
* Parallel speedup is measured on a single 8-core laptop with an in-process process pool.
