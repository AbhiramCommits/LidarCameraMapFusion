# LidarCameraMapFusion

A multimodal autonomous-driving sensor-fusion pipeline that turns raw LiDAR +
camera + map logs into ML-ready, SQL-queryable training records and automatically
flags where the recorded map disagrees with what the sensors see. LiDAR point
clouds are projected into camera frames using real calibration intrinsics and
extrinsics through a full coordinate-frame chain (sensor → ego → global/map);
point clouds are preprocessed (voxel downsampling, ego-motion compensation,
frustum cropping, per-object association); every frame is joined against 3D lane
and crosswalk geometry and scored for map-versus-sensor inconsistency
(unrecorded construction obstacles, missing lanes, lane-geometry mismatches);
thousands of log segments are batch-processed in parallel into partitioned
Parquet; the result is sliced with columnar SQL through DuckDB; and visual QA
overlays plus a small C++ projection kernel benchmarked against NumPy make the
whole thing inspectable.

---

## Architecture

```
 raw logs  (synthetic .npy + JSON  |  real nuScenes devkit via the LogReader protocol)
     │
     ▼
 ┌───────────────────┐
 │  reader adapter   │  lcmf/readers/  (synth_reader · nuscenes_reader)
 └─────────┬─────────┘
           ▼
 ┌───────────────────┐
 │  preprocessing    │  voxel downsample · ego-motion compensation · ground removal
 └─────────┬─────────┘
           ▼
 ┌───────────────────────────────────┐
 │  transform tree                   │  LIDAR/CAM ──► ego ──► global(map)
 └─────────┬─────────────────────────┘  static calibration + timed ego pose, interpolated
           ▼
 ┌───────────────────┐        ┌────────────────────┐
 │  projection       │        │  object association│
 │  lidar → camera   │        │  points ↔ 3D boxes │
 └─────────┬─────────┘        └─────────┬──────────┘
           └───────────┬────────────────┘
                       ▼
             ┌──────────────────────────┐
             │  map join + discrepancy  │  lane association · construction /
             │  detection               │  missing-lane / geometry-mismatch rules
             └───────────┬──────────────┘
                         ▼
             ┌──────────────────────────┐
             │  record builder          │  versioned pyarrow schema, validated per row
             └───────────┬──────────────┘
                         ▼
             ┌──────────────────────────┐
             │  partitioned Parquet     │  zstd, hive: segment_bucket=…/camera=…
             └───────────┬──────────────┘
                    ┌────┴─────────────────────────┐
                    ▼                              ▼
        ┌───────────────────────┐      ┌──────────────────────────┐
        │  DuckDB SQL slicing   │      │  QA renders + evaluation │
        │  → training manifests │      │  overlays · BEV · P/R    │
        └───────────────────────┘      └──────────────────────────┘
```

### Modules

| Path | Owns | Key entry points |
|---|---|---|
| `src/lcmf/geometry.py` | Pure-NumPy 3D maths: quaternions, homogeneous transforms, the `TransformTree` frame graph, pinhole projection, oriented boxes | `TransformTree.lookup`, `make_transform`, `invert_transform`, `project_to_image`, `clip_to_frustum`, `box_to_corners`, `points_in_box` |
| `src/lcmf/synth/generate.py` | Synthetic nuScenes-style log generator: ego trajectories, analytic scene ray-casting, lane maps, injected discrepancies | `python -m lcmf.synth.generate` |
| `src/lcmf/readers/base.py` | The `LogReader` protocol and the shared data model (`Frame`, `EgoPose`, `SensorCalibration`, `BoundingBox3D`, `LogMap`) | `LogReader`, `make_transform_tree` |
| `src/lcmf/readers/synth_reader.py` | Reads the generated logs | `SynthLogReader` |
| `src/lcmf/readers/nuscenes_reader.py` | Wraps the real nuScenes devkit behind the same protocol (lazy import, not exercised in CI) | `NuScenesLogReader` |
| `src/lcmf/preprocess.py` | Voxel downsampling, vectorised pose interpolation, ego-motion compensation, frustum cropping, RANSAC ground removal | `voxel_downsample`, `ego_motion_compensate`, `remove_ground` |
| `src/lcmf/fusion.py` | Calibrated LiDAR→camera projection and per-object feature extraction | `project_lidar_to_camera`, `associate_points_to_boxes`, `per_object_features` |
| `src/lcmf/mapping.py` | Map join, lane association, the three discrepancy rules | `nearest_lane`, `frame_map_context`, `detect_map_discrepancies` |
| `src/lcmf/records.py` | The versioned Parquet schema and the record builder/validator | `RECORD_SCHEMA`, `build_record`, `validate_record` |
| `src/lcmf/pipeline.py` | Parallel batch processing, failure isolation, partitioned Parquet writing, throughput stats | `process_segment`, `run_batch`, `write_parquet` |
| `src/lcmf/query.py` | The named DuckDB analytical queries and the dataset slicer | `QUERIES`, `run_query`, `slice_dataset` |
| `src/lcmf/native.py` | Optional C++ projection backend with a transparent NumPy fallback | `project_backend`, `available_backends` |
| `src/lcmf/qa.py` | Visual QA: projection overlays, BEV images, contact sheets | `render_projection_overlay`, `render_bev`, `render_contact_sheet` |
| `src/lcmf/evaluate.py` | Projection-IoU, discrepancy precision/recall, preprocessing and throughput metrics | `projection_iou_from_parquet`, `discrepancy_evaluation`, `preprocessing_effect` |
| `src/lcmf/cli.py` | The single CLI surface | `fuse-frame`, `build`, `query`, `slice`, `qa` |
| `cpp/projection.cpp` | The pybind11 projection kernel (plain loops, optional OpenMP) | `lcmf_native.project` |

### Coordinate frames and quaternions (short version)

* **LiDAR**: `x` forward, `y` left, `z` up. **Ego**: `x` forward, `y` left, `z` up,
  origin at the rear-axle centre on the ground plane. **Global/map**: `x` east,
  `y` north, `z` up. **Cameras**: the OpenCV optical convention, `x` right,
  `y` down, `z` forward.
* **Quaternions** are `(w, x, y, z)`, scalar first, matching nuScenes and scipy.
  `q` and `-q` are the same rotation.
* **Transforms** are 4×4 homogeneous matrices acting on column vectors,
  `p_dst = T · p_src`, named `T_<to>_from_<from>` so the composition order reads
  like the maths: `p_cam = T_cam_from_ego · T_ego_from_lidar · p_lidar`.
* `TransformTree.lookup(src, dst, t)` returns `T_dst_from_src`, chaining and
  inverting edges as needed and interpolating time-dependent ones (linear in
  translation, `slerp` in rotation).

`docs/COORDINATE_FRAMES.md` derives the full chain, and
`docs/SCHEMA.md` documents the Parquet record field by field.

---

## How to run

```bash
git clone <this repo> && cd LidarCameraMapFusion

python3.11 -m venv .venv
make install            # pip install -r requirements.txt && pip install -e .
```

`make install` also builds the optional C++ projection kernel. If no C++17
compiler is present the build prints a warning and the NumPy backend is used
instead — nothing else changes.

```bash
make data               # generate the synthetic logs into data/raw
make build              # batch-process into partitioned Parquet at data/processed
make eval               # metrics + PR curve + report  -> results/
make qa                 # projection overlays + BEV images -> results/qa
make test               # pytest with coverage on src/lcmf
make lint               # ruff
make all                # lint, test, data, build, eval
```

`make data` scales through `SEGMENTS`, `FRAMES`, `SEED` and `AZIMUTH` (the LiDAR
azimuth resolution); `make build` scales through `WORKERS`. Everything the
pipeline writes under `data/` is gitignored.

### Single-frame deep dive

```bash
python -m lcmf.cli fuse-frame --segment data/raw/seg_0000 --frame 10 \
    --camera CAM_FRONT --with-map
```

prints the stage-by-stage point counts, the per-object LiDAR/camera features, the
map context (ego lane, lateral offset, heading error, distance to the next
intersection) and the discrepancy verdict. Add `--json-out out.json` to capture it.

### SQL slicing

```bash
python -m lcmf.cli query --all --out results/queries.md
```

```bash
python -m lcmf.cli slice --camera CAM_FRONT --discrepant-only --min-objects 3 \
    --out results/slice_hard.csv
```

```text
$ python -m lcmf.cli query --query dataset_totals --out /tmp/q.md
## `dataset_totals`

| num_records | num_segments | num_cameras | num_frames | num_objects | total_lidar_points | total_voxel_points | total_points_in_frustum | mean_points_in_frustum | mean_objects_per_record |
|---|---|---|---|---|---|---|---|---|---|
| 72,000 | 1,200 | 3 | 24,000 | 537,480 | 1,034,622,885 | 552,829,632 | 76,271,676 | 1,059.3288 | 7.465 |

$ python -m lcmf.cli slice --camera CAM_FRONT --discrepant-only --min-objects 3 \
      --out results/slice_hard.csv
selected 5406 frames -> results/slice_hard.csv
   {"segment_id": "seg_0000", "frame_index": 19, "camera": "CAM_FRONT", "timestamp": 1500000001.9,
    "num_points_raw": 14992, "num_points_in_frustum": 349, "num_objects": 4, "num_objects_visible": 3,
    "discrepancy_flag": true, "discrepancy_type": "construction_obstacle", "discrepancy_score": 1.0,
    "num_objects_in_range": 0}
   {"segment_id": "seg_0001", "frame_index": 3, "camera": "CAM_FRONT", "timestamp": 1500000060.3,
    "num_points_raw": 14304, "num_points_in_frustum": 1059, "num_objects": 11, "num_objects_visible": 9,
    "discrepancy_flag": true, "discrepancy_type": "construction_obstacle", "discrepancy_score": 1.0,
    "num_objects_in_range": 0}
   ... 5396 more
```

Any query can also be run straight from DuckDB against the Parquet tree:

```sql
SELECT o.category, count(*) AS n, round(avg(o.num_lidar_points), 2) AS mean_points
FROM read_parquet('data/processed/**/*.parquet'), unnest(objects) AS t(o)
WHERE camera = 'CAM_FRONT' AND o.range_m < 20
GROUP BY 1 ORDER BY n DESC;
```

### Using real nuScenes data

The pipeline never talks to a dataset directly — it talks to the `LogReader`
protocol (`src/lcmf/readers/base.py`). `NuScenesLogReader` implements that
protocol on top of the official devkit, so swapping the data source is a
one-line change:

```bash
pip install nuscenes-devkit        # and accept the nuScenes terms of use
```

```python
from lcmf.readers.nuscenes_reader import NuScenesLogReader
from lcmf.pipeline import run_batch
from lcmf.config import FusionConfig

reader = NuScenesLogReader("/data/sets/nuscenes", version="v1.0-mini")
run_batch(reader, FusionConfig(), workers=8, backend="process", out_dir="data/processed")
```

The adapter maps `calibrated_sensor` → `sensor → ego`, `ego_pose` →
`ego → global`, `sample_annotation` → global `wlh` boxes and the map expansion →
lane/crosswalk polygons, and it raises a clear message when the devkit is not
installed. It is deliberately **not** exercised in CI (the archives need a
licence and are far larger than a runner). One caveat: the public nuScenes
release ships no per-point time offsets, so `ego_motion_compensate` becomes a
no-op on real data — which is exactly why the synthetic generator provides them.

---

## Visual QA

![Projection overlay: depth-coloured LiDAR returns, 3D box wireframes and 2D boxes](results/qa/overlay_CAM_FRONT_f010.png)

![Bird's-eye view: point cloud, lane centrelines, crosswalk, annotated boxes, ego chevron](results/qa/bev_f010.png)

![Contact sheet of projection overlays](results/qa/contact_sheet_overlays.png)

*(Rendered by `make qa` / `scripts/run_evaluation.py` from a real segment; more in
`results/qa/`.)*

---

## Results

Every number below was measured by this repository's own commands on data this
repository generated. The machine-readable source is `results/metrics.json` and
the ready-rendered tables are `results/REPORT.md`; each table cites the file it
came from.

<!-- RESULTS:BEGIN -->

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

<!-- RESULTS:END -->

---

## Limitations and next steps

* **The data is synthetic.** Scenes are analytic geometry — a ground plane,
  planar walls, cylinders and oriented boxes — with no textures, no lens effects,
  no rolling shutter and no realistic LiDAR reflectivity. The *schemas and frame
  conventions* are faithful to nuScenes, and the nuScenes adapter is real, but
  any number here describes this generator, not a production sensor suite.
* **The discrepancy detector is a heuristic.** Three hand-set thresholds over
  point counts and lane geometry, calibrated on this generator. There is no
  learned model, no temporal tracking of static obstacles, and rule (c) is a
  deterministic geometric test (its precision/recall is therefore close to
  perfect by construction — the interesting signal is in rules (a) and (b)).
* **Ray is wired but not demonstrated.** `--backend ray` lazily imports Ray and
  runs the same task graph, but the published numbers come from the in-process
  `ProcessPoolExecutor` on a single 8-core machine; no multi-node run is claimed.
* **No scenario captioning.** There is no VLM/LLM stage that turns a hard frame
  into a natural-language description, and no active-learning loop that feeds
  the flagged frames back into training.
* **On-disk budget shaped the configuration.** The full run uses a 32-beam ×
  512-azimuth LiDAR (~14 k points per sweep) so that `data/raw` fits the disk
  budget of the machine it was built on; the generator default is 1024 azimuth
  steps (~30 k points), and `make data AZIMUTH=1024` reproduces that.
* **Next steps.** Feed the flagged frames into a tracking layer to separate
  construction obstacles from parked vehicles; add a temporal (multi-frame)
  discrepancy score; replace the heuristic lane check with a learned road-graph
  consistency model; and add a captioning stage for the top-`k` hard frames.

## What this demonstrates

* **3D geometry and coordinate transforms** — a real transform graph with
  chaining, inversion, time interpolation and frame-convention discipline, tested
  against hand-computed values and `numpy.linalg`.
* **Camera/LiDAR sensor processing** — calibration-driven projection, frustum
  clipping, per-object point association, motion compensation with per-point
  timestamps, ground removal, voxel downsampling.
* **Large-scale multimodal data pipelines** — thousands of segments through a
  process pool with failure isolation, bounded-memory streaming into a
  hive-partitioned Parquet dataset, measured throughput and speedup.
* **SQL / columnar analytics** — DuckDB over nested Parquet columns, nested
  `unnest` aggregation, and a parameterised slicing query that emits training
  manifests.
* **Precision/recall evaluation** — a real PR curve against injected ground
  truth, a chosen operating point, a confusion matrix, and projection-IoU
  statistics with an explicit degenerate-hull caveat.
* **Python + C++** — a pybind11 kernel with an optional OpenMP path that is
  bit-identical to the NumPy reference and 2-3× faster, degrading gracefully when
  no toolchain is available.
