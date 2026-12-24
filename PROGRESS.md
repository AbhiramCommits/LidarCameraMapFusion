# Progress

## Done

- **nuScenes-mini.** All 10 scenes (404 key frames, three front cameras) run through the reader and are
  written to the same Parquet schema. The map code in the reader had never run and could not: it called
  a devkit function that does not exist. It now uses the surveyed lane outlines, connectors, junctions
  and drivable area. Cameras use their own timestamps, and returns from the car itself are removed.
- **Bugs found by real data, also present on synthetic logs.** Polygon distances were computed on
  scrambled points when the outline had three coordinates; the exact lane-distance step had no effect;
  barriers and cones were ignored as if they were moving objects. The synthetic scores are unchanged to
  the last digit, and the batch build is 2.2x faster on the same 1,200 segments.
- **Detector on real scenes.** It flags 404 of 404 frames. 1 of 36 randomly sampled flags is right. This
  was one model-assisted pass over the images without a second annotator.
- **Synthetic against real** comparison and **README**, both from the committed result files.

## Open, needs a decision

- The rules need a redesign before they can work on real roads: height above the local road surface with
  an upper limit, and evidence for a missing lane limited to the drivable area. That changes the
  algorithm, so it was not done here.

## Notes

- nuScenes is for non-commercial use. None of its data or images are committed.
- `nuscenes-devkit` asks for NumPy 1, while the pyarrow versions that can write this schema need NumPy 2.
  Installing NumPy 2 after the devkit works.
