"""Setuptools shim whose only job is to build the *optional* C++ extension.

Everything about the package metadata lives in ``pyproject.toml``.  This file
exists because ``ext_modules`` cannot be expressed declaratively yet.

The extension is **strictly optional**: if pybind11, a C++17 compiler or OpenMP
are missing, the build prints a warning and the package installs anyway.
:mod:`lcmf.native` then transparently falls back to the NumPy projection path.
"""

from __future__ import annotations

import os

from setuptools import setup
from setuptools.command.build_ext import build_ext

CPP_SOURCE = os.path.join("cpp", "projection.cpp")


def _extension_modules():
    """Return the extension list, or ``[]`` when the source is not available."""
    if not os.path.exists(CPP_SOURCE):
        print(f"NOTE: {CPP_SOURCE} not found; skipping the optional native extension")
        return []
    try:
        import pybind11
    except ImportError:
        print("NOTE: pybind11 not installed; skipping the optional native extension")
        return []
    try:
        import numpy
        numpy_include = numpy.get_include()
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        numpy_include = None

    from setuptools import Extension

    include_dirs = [pybind11.get_include()]
    if numpy_include:
        include_dirs.append(numpy_include)

    return [
        Extension(
            "lcmf_native",
            sources=[CPP_SOURCE],
            include_dirs=include_dirs,
            language="c++",
            extra_compile_args=["-O3", "-std=c++17", "-fopenmp"],
            extra_link_args=["-fopenmp"],
        )
    ]


class OptionalBuildExt(build_ext):
    """Build the projection kernel, degrading gracefully on any failure."""

    def run(self) -> None:
        try:
            super().run()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"WARNING: optional native extension build failed: {exc}")

    def build_extension(self, ext) -> None:  # noqa: D102 - setuptools hook
        original_compile = list(ext.extra_compile_args)
        original_link = list(ext.extra_link_args)
        try:
            super().build_extension(ext)
            return
        except Exception as exc:
            print(f"WARNING: building {ext.name} with {original_compile} failed: {exc}")

        # Retry without OpenMP -- macOS clang needs libomp for -fopenmp.
        ext.extra_compile_args = [f for f in original_compile if "openmp" not in f]
        ext.extra_link_args = [f for f in original_link if "openmp" not in f]
        try:
            super().build_extension(ext)
            print("NOTE: built the native extension without OpenMP")
        except Exception as exc:
            print(
                f"WARNING: optional extension {ext.name} could not be built ({exc}); "
                "lcmf will use the NumPy projection backend"
            )


setup(ext_modules=_extension_modules(), cmdclass={"build_ext": OptionalBuildExt})
