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
- **Detector on real scenes, first rules.** They flagged 404 of 404 frames, and 1 of 36 randomly sampled
  flags was right. This was one model-assisted pass over the images without a second annotator.
- **Redesigned rules.** Height is now measured from the local road surface and stops at 2.5 m, and only the
  mapped drivable area counts. They flag 29% of the frames, and 5 of 36 sampled flags are right, so the
  detector is still not usable on real roads. Results: [`results/nuscenes/`](results/nuscenes) and the
  [README](README.md#real-driving-nuscenes-v10-mini); the first run is in
  [`first_rules/`](results/nuscenes/first_rules).
- **Synthetic against real** comparison and **README**, both from the committed result files.

## Notes

- nuScenes is for non-commercial use. None of its data or images are committed.
- `nuscenes-devkit` asks for NumPy 1, while the pyarrow versions that can write this schema need NumPy 2.
  Installing NumPy 2 after the devkit works.
