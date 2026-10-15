"""Parity tests between the NumPy and C++ projection backends.

The whole file is skipped when the optional extension was not built, so the suite
stays green on machines without a C++17 toolchain.
"""

from __future__ import annotations

import numpy as np
import pytest

from lcmf import native

pytestmark = pytest.mark.native

requires_native = pytest.mark.skipif(
    not native.HAVE_NATIVE,
    reason=f"lcmf_native is not built ({native.NATIVE_IMPORT_ERROR})",
)


K_CAM = np.array([[1266.417, 0.0, 816.267], [0.0, 1266.417, 491.507], [0.0, 0.0, 1.0]])


def camera_transform() -> np.ndarray:
    """``ego -> camera`` for a forward-looking camera at (1.70, 0, 1.55).

    The rotation maps the OpenCV optical frame onto the ego frame, so camera
    ``z`` (depth) is the ego ``x`` axis -- a physically meaningful transform
    rather than a bare translation.
    """
    base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T = np.eye(4)
    T[:3, :3] = base.T
    T[:3, 3] = -base.T @ np.array([1.70, 0.0, 1.55])
    return T


def _inputs(n: int = 5000, seed: int = 3):
    rng = np.random.default_rng(seed)
    pts = np.stack(
        [
            rng.uniform(2.0, 60.0, n),
            rng.uniform(-14.0, 14.0, n),
            rng.uniform(-3.0, 3.0, n),
        ],
        axis=1,
    )
    return pts, camera_transform(), K_CAM.copy()


def test_numpy_backend_is_always_available():
    assert "numpy" in native.available_backends()


def test_auto_backend_falls_back_to_numpy_without_the_extension():
    if native.HAVE_NATIVE:
        assert native.project(*_inputs(10), 1600, 900, backend="auto")[1].shape == (10,)
    else:
        assert native.available_backends() == ["numpy"]


def test_project_backend_rejects_unknown_names():
    with pytest.raises(KeyError):
        native.project_backend("cuda")


def test_requesting_native_without_the_extension_raises_a_helpful_error():
    if native.HAVE_NATIVE:
        assert native.project_backend("native") is native.project_native
    else:
        with pytest.raises(RuntimeError, match="setup.py build_ext"):
            native.project_backend("native")


@requires_native
@pytest.mark.parametrize("n", [1, 37, 5000])
def test_native_matches_numpy_exactly(n):
    pts, T, K = _inputs(n)
    uv_a, depth_a, mask_a = native.project_numpy(pts, T, K, 1600, 900)
    uv_b, depth_b, mask_b = native.project_native(pts, T, K, 1600, 900)
    np.testing.assert_allclose(uv_a, uv_b, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(depth_a, depth_b, atol=1e-12)
    np.testing.assert_array_equal(mask_a, mask_b)


@requires_native
def test_native_accepts_extra_columns_and_ignores_them():
    pts, T, K = _inputs(200)
    with_extra = np.concatenate([pts, np.ones((pts.shape[0], 2))], axis=1)
    uv_a, depth_a, mask_a = native.project_numpy(with_extra, T, K, 1600, 900)
    uv_b, depth_b, mask_b = native.project_native(with_extra, T, K, 1600, 900)
    np.testing.assert_allclose(uv_a, uv_b, atol=1e-9, equal_nan=True)
    np.testing.assert_array_equal(mask_a, mask_b)


@requires_native
def test_native_agrees_on_points_behind_the_camera():
    # Ego x is the depth axis for this camera: x < 1.7 means "behind the lens".
    pts = np.array([[30.0, 0.0, 0.0], [0.5, 0.0, 0.0], [-10.0, 0.0, 0.0]])
    T, K = camera_transform(), K_CAM.copy()
    _uv_a, _d_a, mask_a = native.project_numpy(pts, T, K, 1600, 900)
    _uv_b, _d_b, mask_b = native.project_native(pts, T, K, 1600, 900)
    assert mask_a.tolist() == mask_b.tolist()
    assert mask_a.tolist() == [True, False, False]


@requires_native
def test_native_respects_the_depth_band():
    # Depth is ego x - 1.70: 100 m -> 98.3 m, 50 m -> 48.3 m.
    pts = np.array([[100.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    T, K = camera_transform(), K_CAM.copy()
    _uv, _d, mask = native.project_native(pts, T, K, 1600, 900, 1.0, 60.0)
    assert mask.tolist() == [False, True]


@requires_native
def test_native_info_reports_the_build():
    info = native.native_info()
    assert info["available"] is True
    assert "native" in info["backends"]
    assert isinstance(info["description"], str)


def test_native_info_is_safe_without_the_extension():
    info = native.native_info()
    assert set(info) >= {"available", "backends", "import_error"}
    assert info["available"] == native.HAVE_NATIVE
