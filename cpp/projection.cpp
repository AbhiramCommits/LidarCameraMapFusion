// Fast LiDAR -> camera projection kernel.
//
// This is the optional C++ half of the projection stage.  It reproduces exactly
// the arithmetic of `lcmf.geometry.project_to_image` + `clip_to_frustum`:
//
//     p_cam = T @ [x, y, z, 1]                       (4x4 rigid transform)
//     u     = K00 * (x/z) + K01 * (y/z) + K02
//     v     = K10 * (x/z) + K11 * (y/z) + K12
//     keep  = z in [min_depth, max_depth] and 0 <= u < width and 0 <= v < height
//
// The operation order is deliberately identical to the NumPy version (including
// the guard that turns a near-zero depth into NaN) so that the two backends
// agree bit-for-bit to ~1e-12 and the benchmark can assert parity.
//
// Build: `python setup.py build_ext --inplace`, or just `pip install -e .`.
// OpenMP is used when the compiler supports it and is silently skipped otherwise.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

namespace {

constexpr double kDepthEpsilon = 1e-9;

py::tuple project(py::array_t<double, py::array::c_style | py::array::forcecast> pts,
                  py::array_t<double, py::array::c_style | py::array::forcecast> transform,
                  py::array_t<double, py::array::c_style | py::array::forcecast> intrinsics,
                  int width, int height, double min_depth, double max_depth) {
    auto pts_buf = pts.request();
    auto t_buf = transform.request();
    auto k_buf = intrinsics.request();

    if (pts_buf.ndim != 2 || pts_buf.shape[1] < 3) {
        throw std::invalid_argument("pts must be an (N, >=3) array");
    }
    if (t_buf.size != 16) {
        throw std::invalid_argument("transform must be a 4x4 matrix");
    }
    if (k_buf.size != 9) {
        throw std::invalid_argument("intrinsics must be a 3x3 matrix");
    }

    const auto n = static_cast<py::ssize_t>(pts_buf.shape[0]);
    // Inputs are force-cast to C-contiguous, so row i starts at i * row_stride
    // elements (row_stride is 3 for an (N, 3) array, 5 for an (N, 5) one, ...).
    const auto row_stride = static_cast<py::ssize_t>(pts_buf.strides[0] / static_cast<py::ssize_t>(sizeof(double)));
    const auto* p = static_cast<const double*>(pts_buf.ptr);
    const auto* T = static_cast<const double*>(t_buf.ptr);
    const auto* K = static_cast<const double*>(k_buf.ptr);

    auto uv = py::array_t<double>({n, static_cast<py::ssize_t>(2)});
    auto depth = py::array_t<double>(n);
    auto mask = py::array_t<bool>(n);

    auto uv_buf = uv.request();
    auto depth_buf = depth.request();
    auto mask_buf = mask.request();
    auto* uv_ptr = static_cast<double*>(uv_buf.ptr);
    auto* depth_ptr = static_cast<double*>(depth_buf.ptr);
    auto* mask_ptr = static_cast<bool*>(mask_buf.ptr);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double dwidth = static_cast<double>(width);
    const double dheight = static_cast<double>(height);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (py::ssize_t i = 0; i < n; ++i) {
        const double* row = p + i * row_stride;
        const double x = row[0];
        const double y = row[1];
        const double z = row[2];

        // p_cam = R @ p + t  (row-major 4x4)
        const double cx = T[0] * x + T[1] * y + T[2] * z + T[3];
        const double cy = T[4] * x + T[5] * y + T[6] * z + T[7];
        const double cz = T[8] * x + T[9] * y + T[10] * z + T[11];

        const double safe = (std::fabs(cz) < kDepthEpsilon) ? nan : cz;
        const double xr = cx / safe;
        const double yr = cy / safe;
        const double u = K[0] * xr + K[1] * yr + K[2];
        const double v = K[3] * xr + K[4] * yr + K[5];

        uv_ptr[i * 2] = u;
        uv_ptr[i * 2 + 1] = v;
        depth_ptr[i] = cz;

        const bool finite = std::isfinite(u) && std::isfinite(v);
        mask_ptr[i] = finite && cz >= min_depth && cz <= max_depth && u >= 0.0 && u < dwidth &&
                      v >= 0.0 && v < dheight;
    }

    return py::make_tuple(uv, depth, mask);
}

std::string backend_info() {
#ifdef _OPENMP
    return "lcmf_native (OpenMP enabled, max_threads=" + std::to_string(omp_get_max_threads()) + ")";
#else
    return "lcmf_native (single-threaded, OpenMP not available)";
#endif
}

}  // namespace

PYBIND11_MODULE(lcmf_native, m) {
    m.doc() = "Optional C++ projection kernel for LidarCameraMapFusion";
    m.def("project", &project, py::arg("pts"), py::arg("transform"), py::arg("intrinsics"),
          py::arg("width"), py::arg("height"), py::arg("min_depth") = 1.0,
          py::arg("max_depth") = 80.0,
          "Project (N, >=3) points with a 4x4 transform and 3x3 intrinsics; returns (uv, depth, mask)");
    m.def("backend_info", &backend_info, "Human-readable description of the compiled kernel");
    m.attr("__version__") = "0.1.0";
}
