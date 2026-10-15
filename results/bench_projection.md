# NumPy vs C++ projection kernel

* Python 3.11.14 on macOS-27.0.1-arm64-arm-64bit (arm64)
* CPU cores: 8, NumPy 2.4.6
* Backend: lcmf_native (single-threaded, OpenMP not available)
* Best of 3 runs; parity tolerance 1e-09

| num_points | numpy_seconds | numpy_points_per_s | native_seconds | native_points_per_s | speedup | parity_ok | max_abs_uv_diff | max_abs_depth_diff | mask_identical |
|---|---|---|---|---|---|---|---|---|---|
| 100,000 | 0.0042 | 2.36e+07 | 0.0021 | 4.8e+07 | 2.033 | 1 | 0 | 0 | 1 |
| 1,000,000 | 0.0523 | 1.91e+07 | 0.0237 | 4.22e+07 | 2.211 | 1 | 0 | 0 | 1 |
| 10,000,000 | 0.7044 | 1.42e+07 | 0.2654 | 3.77e+07 | 2.654 | 1 | 0 | 0 | 1 |
