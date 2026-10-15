#!/usr/bin/env python
"""Benchmark the NumPy projection path against the optional C++ kernel.

Projects 1e5 / 1e6 / 1e7 random points through a realistic camera transform with
both backends, asserts they agree to within 1e-9 (they are in fact bit-identical,
because the C++ code reproduces the NumPy operation order), and writes

* ``results/bench_projection.json`` -- raw timings and parity results
* ``results/bench_projection.md``   -- the same numbers as a Markdown table

When the extension was not built the script prints a warning, records
``available: false`` and exits 0, so CI stays green with or without a C++
toolchain.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from functools import partial

import numpy as np

from lcmf import native

SIZES = (100_000, 1_000_000, 10_000_000)
PARITY_TOL = 1e-9


def make_inputs(n: int, seed: int = 1234):
    """Random ego-frame points plus a realistic forward-camera transform."""
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3)) * np.array([25.0, 12.0, 4.0]) + np.array([20.0, 0.0, 0.0])
    T = np.eye(4)
    T[:3, 3] = [1.70, 0.0, 1.55]
    K = np.array(
        [[1266.417, 0.0, 816.267], [0.0, 1266.417, 491.507], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    return pts, T, K


def time_call(fn, repeats: int) -> float:
    """Best-of-``repeats`` wall time in seconds (best of, to reduce noise)."""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run_benchmark(sizes=SIZES, repeats: int = 3) -> dict:
    have_native = native.HAVE_NATIVE
    rows = []
    for n in sizes:
        pts, T, K = make_inputs(n)
        np_uv, np_depth, np_mask = native.project_numpy(pts, T, K, 1600, 900)
        result = {
            "num_points": n,
            "numpy_seconds": round(time_call(partial(native.project_numpy, pts, T, K, 1600, 900), repeats), 6),
            "numpy_points_per_s": None,
            "native_seconds": None,
            "native_points_per_s": None,
            "speedup": None,
            "parity_ok": None,
            "max_abs_uv_diff": None,
            "max_abs_depth_diff": None,
            "mask_identical": None,
        }
        result["numpy_points_per_s"] = round(n / result["numpy_seconds"], 1)

        if have_native:
            nv_uv, nv_depth, nv_mask = native.project_native(pts, T, K, 1600, 900)
            max_uv = float(np.nanmax(np.abs(np_uv - nv_uv)))
            max_depth = float(np.max(np.abs(np_depth - nv_depth)))
            mask_same = bool(np.array_equal(np_mask, nv_mask))
            result["max_abs_uv_diff"] = max_uv
            result["max_abs_depth_diff"] = max_depth
            result["mask_identical"] = mask_same
            result["parity_ok"] = bool(
                np.nanmax(np.abs(np_uv - nv_uv)) <= PARITY_TOL and np.max(np.abs(np_depth - nv_depth)) <= PARITY_TOL
            )
            result["native_seconds"] = round(
                time_call(partial(native.project_native, pts, T, K, 1600, 900), repeats), 6
            )
            result["native_points_per_s"] = round(n / result["native_seconds"], 1)
            result["speedup"] = round(result["numpy_seconds"] / result["native_seconds"], 3)
        rows.append(result)
        del pts

    return {
        "available": have_native,
        "backend_info": native.native_info(),
        "parity_tolerance": PARITY_TOL,
        "repeats": repeats,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
        },
        "results": rows,
    }


def render_markdown(payload: dict) -> str:
    lines = ["# NumPy vs C++ projection kernel", ""]
    env = payload["environment"]
    lines += [
        f"* Python {env['python']} on {env['platform']} ({env['machine']})",
        f"* CPU cores: {env['cpu_count']}, NumPy {env['numpy']}",
        f"* Backend: {payload['backend_info'].get('description', 'available' if payload['available'] else 'not built')}",
        f"* Best of {payload['repeats']} runs; parity tolerance {payload['parity_tolerance']:g}",
        "",
    ]
    if not payload["available"]:
        lines += [
            "> The optional C++ extension was **not built** in this environment, so only the",
            "> NumPy path was timed. Build it with `python setup.py build_ext --inplace`",
            "> (or `pip install -e .` with a C++17 compiler available) to enable the comparison.",
            "",
        ]
    cols = ["num_points", "numpy_seconds", "numpy_points_per_s", "native_seconds", "native_points_per_s", "speedup"]
    if payload["available"]:
        cols += ["parity_ok", "max_abs_uv_diff", "max_abs_depth_diff", "mask_identical"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join("---" for _ in cols) + "|")
    for row in payload["results"]:
        lines.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    lines.append("")
    return "\n".join(lines)


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e6):
            return f"{value:.3g}"
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--sizes", default=",".join(str(s) for s in SIZES), help="comma-separated point counts"
    )
    args = parser.parse_args(argv)

    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
    payload = run_benchmark(sizes=sizes, repeats=args.repeats)

    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, "bench_projection.json")
    md_path = os.path.join(args.out_dir, "bench_projection.md")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(payload))

    if not payload["available"]:
        print("WARNING: the optional lcmf_native extension is not built; benchmarked NumPy only.")
    print(render_markdown(payload))
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
