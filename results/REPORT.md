# LidarCameraMapFusion -- evaluation report

Generated 2026-10-15T05:27:55 on macOS-27.0.1-arm64-arm-64bit (arm64, 8 CPUs, Python 3.11.14, NumPy 2.4.6).

Every number below was produced by running the pipeline on generated data; the JSON this report is rendered from is `results/metrics.json`.

## Dataset scale and end-to-end throughput

*Source: `results/step4_build_full.json` (full run), `results/step4_build_serial40.json` and `results/step4_build_process40.json` (subset comparison), `results/generation_stats.json` (log generation).*

* segments: **1,200**
* frames: **24,000**
* (frame, camera) records: **72,000**
* LiDAR points processed: **344,874,295**
* backend: `process`, workers: **8**
* wall time: **2,262.33 s**
* throughput: **10.61 frames/s**, **31.83 records/s**, **152,442 points/s**
* peak RSS (parent): 803.2 MiB; peak RSS (children): 1,083.6 MiB
* Parquet files: 3,168; size on disk: **82.47 MB**

### Parallel vs serial (identical 40-segment / 800-frame subset)

| source | backend | workers | segments | frames | records | wall_time_s | frames_per_s | points_per_s | output_bytes |
|---|---|---|---|---|---|---|---|---|---|
| step4_build_serial40.json | serial | 1 | 40 | 800 | 2,400 | 215.6515 | 3.71 | 53,136.3 | 2,833,290 |
| step4_build_process40.json | process | 8 | 40 | 800 | 2,400 | 67.4698 | 11.857 | 169,837.7 | 2,833,290 |
| step4_build_full.json | process | 8 | 1,200 | 24,000 | 72,000 | 2,262.3272 | 10.609 | 152,442.3 | 82,469,002 |

Measured speedup: **3.2x** vs serial on the same subset (parallel efficiency 40% of 8 workers).

### Log generation (synthetic data)

* segments: **1,200**, frames: **24,000**, LiDAR points: **344,874,295**
* wall time: **133.62 s** (179.6 frames/s, 2,581,008 points/s)

### Storage

* raw LiDAR (`.npy`, float32): **7.09 GB**
* processed Parquet (zstd): **82.47 MB** (3,168 files)
* Parquet / raw ratio: **1.16%** (the Parquet dataset holds derived per-object features and calibration, not the raw cloud)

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
* operating threshold: **0.513** (requested 0.5); best-F1 threshold **0.513** at F1 0.8963
* precision **0.9182**, recall **0.8753**, F1 **0.8963**
* confusion matrix: TP 4963, FP 442, FN 707, TN 17888

Per injected type (recall at the operating threshold):

| type | gt | detected | recall |
|---|---|---|---|
| construction_obstacle | 2,280 | 2,014 | 0.8833 |
| geometry_mismatch | 1,450 | 1,158 | 0.7986 |
| missing_lane | 1,940 | 1,791 | 0.9232 |


Threshold sweep (every 4th row of the 40-point PR curve):

| threshold | precision | recall | f1 | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|
| 0 | 0.8899 | 0.8869 | 0.8884 | 5,029 | 622 | 641 | 17,708 |
| 0.1026 | 0.8899 | 0.8869 | 0.8884 | 5,029 | 622 | 641 | 17,708 |
| 0.2051 | 0.9004 | 0.885 | 0.8926 | 5,018 | 555 | 652 | 17,775 |
| 0.3077 | 0.9083 | 0.881 | 0.8944 | 4,995 | 504 | 675 | 17,826 |
| 0.4103 | 0.9133 | 0.8783 | 0.8954 | 4,980 | 473 | 690 | 17,857 |
| 0.5128 | 0.9182 | 0.8753 | 0.8963 | 4,963 | 442 | 707 | 17,888 |
| 0.6154 | 0.9203 | 0.8677 | 0.8932 | 4,920 | 426 | 750 | 17,904 |
| 0.7179 | 0.9228 | 0.8578 | 0.8891 | 4,864 | 407 | 806 | 17,923 |
| 0.8205 | 0.9243 | 0.849 | 0.8851 | 4,814 | 394 | 856 | 17,936 |
| 0.9231 | 0.9081 | 0.664 | 0.7671 | 3,765 | 381 | 1,905 | 17,949 |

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
