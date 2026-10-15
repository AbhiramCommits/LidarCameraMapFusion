"""Optional native (C++) projection kernel with a transparent NumPy fallback.

The pipeline never imports the extension directly: it asks for a *backend* by
name and gets back a callable with the same signature and the same semantics as
:func:`lcmf.geometry.project_to_image` + :func:`lcmf.geometry.clip_to_frustum`.

Two backends are always declared:

``numpy``
    Pure NumPy, always available, the reference implementation.
``native``
    The pybind11 module built from ``cpp/projection.cpp``.  Only usable when the
    extension compiled; ``scripts/bench_projection.py`` asserts the two agree.

Nothing here fails loudly when the extension is missing -- a missing wheel must
never break ``pip install`` or CI.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .geometry import clip_to_frustum, project_to_image, transform_points

__all__ = [
    "HAVE_NATIVE",
    "NATIVE_IMPORT_ERROR",
    "available_backends",
    "project_backend",
    "project_numpy",
    "project_native",
    "project",
    "native_info",
]

try:  # pragma: no cover - depends on whether the extension was built
    import lcmf_native as _native

    HAVE_NATIVE = True
    NATIVE_IMPORT_ERROR: str | None = None
except Exception as exc:  # pragma: no cover - the common case in CI
    _native = None
    HAVE_NATIVE = False
    NATIVE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


NumpyProjector = Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]]


def project_numpy(
    pts: np.ndarray,
    transform: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference projection: rigid transform, pinhole division, frustum test."""
    pts = np.asarray(pts, dtype=np.float64)
    pts_cam = transform_points(transform, np.ascontiguousarray(pts[:, :3]))
    uv, depth = project_to_image(pts_cam, intrinsics)
    mask = clip_to_frustum(pts_cam, intrinsics, int(width), int(height), min_depth, max_depth)
    return uv, depth, mask


def project_native(
    pts: np.ndarray,
    transform: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Projection using the compiled kernel; raises if it was not built."""
    if not HAVE_NATIVE:  # pragma: no cover - exercised only without the extension
        raise RuntimeError(
            "the lcmf_native extension is not available "
            f"({NATIVE_IMPORT_ERROR}). Build it with `python setup.py build_ext --inplace` "
            "or use project_backend('numpy')."
        )
    pts = np.ascontiguousarray(np.asarray(pts, dtype=np.float64)[:, :3])
    uv, depth, mask = _native.project(  # pragma: no cover - requires the extension
        pts,
        np.ascontiguousarray(np.asarray(transform, dtype=np.float64).reshape(4, 4)),
        np.ascontiguousarray(np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)),
        int(width),
        int(height),
        float(min_depth),
        float(max_depth),
    )
    return uv, depth, mask


_BACKENDS: dict[str, NumpyProjector] = {
    "numpy": project_numpy,
    "native": project_native,
}


def available_backends() -> list[str]:
    """Names of the backends that can actually be used right now."""
    names = ["numpy"]
    if HAVE_NATIVE:
        names.append("native")
    return names


def project_backend(name: str) -> NumpyProjector:
    """Return the projection callable for ``name``.

    Raises ``KeyError`` for an unknown backend and ``RuntimeError`` when the
    native backend was requested but the extension is missing -- with a message
    that says exactly how to build it.
    """
    if name not in _BACKENDS:
        raise KeyError(f"unknown projection backend {name!r}; expected one of {sorted(_BACKENDS)}")
    if name == "native" and not HAVE_NATIVE:  # pragma: no cover
        raise RuntimeError(
            f"the native projection backend is unavailable ({NATIVE_IMPORT_ERROR}); "
            "build it with `python setup.py build_ext --inplace`"
        )
    return _BACKENDS[name]


def project(
    pts: np.ndarray,
    transform: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 1.0,
    max_depth: float = 80.0,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project using ``backend`` (``"auto"`` prefers the native kernel when built)."""
    if backend == "auto":
        backend = "native" if HAVE_NATIVE else "numpy"
    return project_backend(backend)(pts, transform, intrinsics, width, height, min_depth, max_depth)


def native_info() -> dict[str, object]:
    """Diagnostics about the extension, safe to call in any environment."""
    info: dict[str, object] = {
        "available": HAVE_NATIVE,
        "backends": available_backends(),
        "import_error": NATIVE_IMPORT_ERROR,
    }
    if HAVE_NATIVE:  # pragma: no cover - requires the extension
        info["version"] = getattr(_native, "__version__", "unknown")
        info["description"] = _native.backend_info()
    return info
