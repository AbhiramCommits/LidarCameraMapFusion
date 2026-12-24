# LidarCameraMapFusion

A sensor-fusion pipeline that turns LiDAR, camera and map logs into SQL-queryable training
records, and flags frames where the map disagrees with the sensors. It projects LiDAR into the
cameras through a full calibration chain, joins every frame with lane geometry, and writes
partitioned Parquet that DuckDB can slice. It reads generated logs and real nuScenes scenes.

Everything runs on a CPU; the timings below come from an 8-core laptop.

## Results

### Real driving: nuScenes v1.0-mini

All 10 scenes, 404 key frames, read through the official devkit. **The map-versus-sensor detector
does not work on real scenes: it flags every single frame.** On synthetic logs the same detector
scores 0.92 precision.

| Rule | Frames flagged | Correct in a manual check | Main reason for the false flags |
| --- | ---: | ---: | --- |
| `construction_obstacle` | 87% | 1 of 12 | road that rises away from the car, tree canopy above the lane |
| `missing_lane` | 100% | 0 of 12 | ordinary trees, kerbs, fences and buildings beside the road |
| `geometry_mismatch` | 11% | 0 of 12 | the car is off-centre inside a correctly mapped lane |
| **All** | **100%** | **1 of 36** | |

- The manual check covers 36 randomly drawn flags, 12 per rule. It was one model-assisted pass over
  camera images, a bird's-eye view and point heights, with no second annotator. Every verdict is
  in [`manual_check.json`](results/nuscenes/manual_check.json).
- nuScenes labels barriers, cones and debris, which gives an independent check of the obstacle
  rule. 71 frames have one standing in a mapped lane. The rule fires on 70 of them, but also on
  282 frames without one: recall 0.99, precision 0.20. Since it fires on 87% of all
  frames, that recall means little.
- For 95% of the `missing_lane` flags the strongest evidence stands off the mapped drivable area,
  so the map is right to show no lane there.

### Synthetic against real

| | Synthetic (24,000 frames) | nuScenes-mini (404 frames) |
| --- | ---: | ---: |
| Frames flagged | 23% | 100% |
| Precision | 0.918 | 0.028 (manual sample) |
| Recall, obstacle rule | 0.883 | 0.986 (annotated obstacles) |
| Recall, missing lane | 0.923 | no ground truth |
| Recall, geometry mismatch | 0.799 | no ground truth |

The generator has a flat road, no trees over the lane and a car that keeps to the lane centre.
The thresholds were set in that world, and each one breaks on the first thing it leaves out:
heights are measured from the car instead of the local road, nothing caps the height of an
obstacle, and roadside objects count as evidence of a missing lane.

Projection quality, as the median overlap between an annotated 3D box projected into the image and
the LiDAR returns that landed on the object:

| Camera | Synthetic, all | Synthetic, 10+ returns | nuScenes, all | nuScenes, 10+ returns |
| --- | ---: | ---: | ---: | ---: |
| CAM_FRONT | 0.41 | 0.73 | 0.09 | 0.43 |
| CAM_FRONT_LEFT | 0.76 | 0.77 | 0.23 | 0.43 |
| CAM_FRONT_RIGHT | 0.77 | 0.78 | 0.15 | 0.46 |

Real objects score lower because returns cover only the visible part of a car or a person.

### Synthetic benchmark

1,200 generated segments, 344.9 million LiDAR points, with injected map errors.

| Precision | Recall | F1 | True positives | False positives | Missed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9182 | 0.8753 | 0.8963 | 4,963 | 442 | 707 |

The threshold (0.51) was judged on the same frames it is reported on.

![Precision-recall curve on synthetic logs](results/pr_curve.png)

| Batch run | Workers | Frames | Time | Frames/s |
| --- | ---: | ---: | ---: | ---: |
| 40 segments, serial | 1 | 800 | 95 s | 8.4 |
| 40 segments, process pool | 8 | 800 | 24 s | 32.9 |
| All segments, process pool | 8 | 24,000 | 1,010 s | 23.8 |

The pool is 3.9× faster than serial on the same segments. 84 MB of Parquet come out of
7.09 GB of raw logs. The laptop was in light use during the full run.

C++ projection kernel against NumPy, single thread, identical output:

| Points | NumPy points/s | C++ points/s | Speedup |
| ---: | ---: | ---: | ---: |
| 100,000 | 44 M | 84 M | 1.9× |
| 1,000,000 | 36 M | 75 M | 2.1× |
| 10,000,000 | 34 M | 74 M | 2.2× |

All tables: [`results/REPORT.md`](results/REPORT.md) (synthetic) and
[`results/nuscenes/summary.json`](results/nuscenes/summary.json) (real).

### What is validated and what is not

- **Validated:** reading, projecting, map-joining and writing real nuScenes scenes through the
  devkit, and the detector's behaviour on synthetic logs.
- **Not validated:** the detector as a tool for real maps (it fails), recall for missing lanes and
  geometry errors on real data, the Ray backend, and anything beyond the mini split.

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
| `src/lcmf/readers/nuscenes_reader.py` | Wraps the real nuScenes devkit behind the same protocol (CI covers it with a small fake devkit) | `NuScenesLogReader` |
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
| `scripts/evaluate_nuscenes.py` | Scores the detector on real nuScenes scenes and draws the manual-check sample | `run`, `sample`, `summary` |
| `cpp/projection.cpp` | The pybind11 projection kernel (plain loops, optional OpenMP) | `lcmf_native.project` |

Frames, quaternions and the transform chain: [`docs/COORDINATE_FRAMES.md`](docs/COORDINATE_FRAMES.md).
Parquet fields: [`docs/SCHEMA.md`](docs/SCHEMA.md).

![Projection overlay of a synthetic frame](results/qa/overlay_CAM_FRONT_f010.png)

## How to run

```bash
python3.11 -m venv .venv
make install      # also builds the optional C++ kernel; NumPy is used without a compiler
make data         # generate the synthetic logs (7 GB; SEGMENTS=12 for a quick look)
make build        # batch-process into Parquet
make eval         # metrics, PR curve and report
make qa           # overlays and bird's-eye views
make test lint
```

Look at one frame, or query the records:

```bash
python -m lcmf.cli fuse-frame --segment data/raw/seg_0000 --frame 10 --camera CAM_FRONT --with-map
python -m lcmf.cli query --all --out results/queries.md
python -m lcmf.cli slice --camera CAM_FRONT --discrepant-only --min-objects 3 --out slice.csv
```

### Real nuScenes scenes

Accept the [nuScenes terms](https://www.nuscenes.org/terms-of-use), then unpack `v1.0-mini` and the
map expansion v1.3 into `data/nuscenes` (`maps/expansion/*.json`). The devkit asks for NumPy 1 but
works with NumPy 2, which pyarrow needs:

```bash
pip install nuscenes-devkit && pip install "numpy>=2" "pyarrow>=27"
python -m lcmf.cli build --in data/nuscenes --out data/processed_nuscenes
python scripts/evaluate_nuscenes.py run       # score every key frame
python scripts/evaluate_nuscenes.py sample    # render the manual-check cases
python scripts/evaluate_nuscenes.py summary
```

Every command that takes a dataset directory recognises a nuScenes folder by itself.

## Limitations

- The detector is three hand-set rules. On real scenes it needs heights measured from the local
  road surface, an upper height limit, and a comparison with the drivable area at the least.
- The nuScenes release has no per-point times, so motion compensation does nothing there.
- Real scenes were only run with the three front cameras.
- Synthetic scenes are planes, cylinders and boxes without texture.

## What I learned

- **A detector can be tuned to its own simulator.** Mine has 0.92 precision on synthetic logs. On real nuScenes scenes it flags
  every frame, and 1 of 36 sampled flags was right.
- **Each simplification became a failure.** My synthetic world had a flat road, no trees above the lane and a car that stays
  centred. Each rule broke on one of the things I had left out.
- **High recall can mean nothing.** The obstacle rule catches 99% of the labelled obstacles, but it also fires on 87% of all
  frames.
- **Code that has never run is not done.** The nuScenes map reader called a devkit function that doesn't exist.
- **Heights need a local reference.** Measuring them from the car turns a rising road into an obstacle. I would measure from the
  road surface and limit the height next.

## Licence

Code: MIT, see [LICENSE](LICENSE). nuScenes is licensed for non-commercial use; no nuScenes data or
images are in this repository.
