# NumPy vs C++ projection kernel

* Python 3.11.14 on macOS-27.0.1-arm64-arm-64bit (arm64)
* CPU cores: 8, NumPy 2.4.6
* Backend: lcmf_native (single-threaded, OpenMP not available)
* Best of 3 runs; parity tolerance 1e-09

| num_points | numpy_seconds | numpy_points_per_s | native_seconds | native_points_per_s | speedup | parity_ok | max_abs_uv_diff | max_abs_depth_diff | mask_identical |
|---|---|---|---|---|---|---|---|---|---|
| 100,000 | 0.0023 | 4.42e+07 | 0.0012 | 8.37e+07 | 1.892 | 1 | 0 | 0 | 1 |
| 1,000,000 | 0.0281 | 3.56e+07 | 0.0133 | 7.54e+07 | 2.116 | 1 | 0 | 0 | 1 |
| 10,000,000 | 0.2931 | 3.41e+07 | 0.136 | 7.35e+07 | 2.155 | 1 | 0 | 0 | 1 |
