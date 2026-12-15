// Optional CPU acceleration for ArmIK.solve in the pinned Arena runtime.
// Each matrix product and the LAPACK solve use NumPy's own OpenBLAS. Build
// with contraction disabled so scalar expressions match the Python ufuncs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
using Int = int64_t;
enum : int { rowMajor = 101, noTrans = 111, trans = 112, upper = 121 };
struct Blas {
    void (*gemm)(int, int, int, Int, Int, Int, double, const double*, Int, const double*, Int, double, double*, Int);
    void (*gemv)(int, int, Int, Int, double, const double*, Int, const double*, Int, double, double*, Int);
    void (*syrk)(int, int, int, Int, Int, double, const double*, Int, double, double*, Int);
    void (*gesv)(Int*, Int*, double*, Int*, Int*, double*, Int*, Int*);
    double (*dot)(Int, const double*, Int, const double*, Int);
};

using Matrix = double[9];
using Vec = double[3];
struct Link {
    Vec position;
    Matrix rotation;
    double axisZ;
};
static_assert(sizeof(Link) == 13 * sizeof(double));

void cross(const double* a, const double* b, double* r) {
    r[0] = a[1] * b[2] - a[2] * b[1];
    r[1] = a[2] * b[0] - a[0] * b[2];
    r[2] = a[0] * b[1] - a[1] * b[0];
}

// Match the rotation-vector -> quaternion -> matrix arithmetic for a local
// hinge around either Z direction. Use the small-angle series near zero.
void turn(double a, Matrix& r) {
    double t = std::sqrt(a * a);
    double scale = t <= 1e-3 ? 0.5 - t * t / 48 + t * t * t * t / 3840 : std::sin(0.5 * t) / t;
    double z = a * scale, w = std::cos(t * 0.5), d = w * w - z * z, v = 2 * w * z;
    r[0] = d; r[1] = -v; r[2] = 0;
    r[3] = v; r[4] = d; r[5] = 0;
    r[6] = 0; r[7] = 0; r[8] = z * z + w * w;
}
} // namespace

extern "C" bool ehsSolveIK(const Blas& blas, const Link* links, int size, const double* limits,
                           const double* target, const double* rotation, double* q, int iterations) {
    for (int k = 0; k < iterations; ++k) {
        Matrix r = {1, 0, 0, 0, 1, 0, 0, 0, 1}, base;
        Vec p = {}, anchor[6], axis[6];
        int i = 0;
        // The last, fixed link is the pinch site.
        for (int j = 0; j < size; ++j) {
            auto& link = links[j];
            Vec offset;
            blas.gemv(rowMajor, noTrans, 3, 3, 1, r, 3, link.position, 1, 0, offset, 1);
            for (int x = 0; x < 3; ++x) p[x] += offset[x];
            blas.gemm(rowMajor, noTrans, noTrans, 3, 3, 3, 1, r, 3, link.rotation, 3, 0, base, 3);
            if (link.axisZ == 0) {
                std::memcpy(r, base, sizeof(Matrix));
                continue;
            }
            if (i >= 6) return false;
            std::memcpy(anchor[i], p, sizeof(Vec));
            Vec z = {0, 0, link.axisZ};
            blas.gemv(rowMajor, noTrans, 3, 3, 1, base, 3, z, 1, 0, axis[i], 1);
            Matrix hinge;
            turn(link.axisZ * q[i], hinge);
            blas.gemm(rowMajor, noTrans, noTrans, 3, 3, 3, 1, base, 3, hinge, 3, 0, r, 3);
            ++i;
        }
        if (i != 6) return false;
        double err[6] = {target[0] - p[0], target[1] - p[1], target[2] - p[2], 0, 0, 0};
        for (int j = 0; j < 3; ++j) {
            Vec a = {r[j], r[j+3], r[j+6]}, b = {rotation[j], rotation[j+3], rotation[j+6]}, c;
            cross(a, b, c);
            for (int h = 0; h < 3; ++h) err[3+h] += 0.5 * c[h];
        }
        if (std::sqrt(blas.dot(6, err, 1, err, 1)) < 1e-6) break;
        double jt[36], h[36];
        for (int j = 0; j < 6; ++j) {
            Vec diff;
            for (int x = 0; x < 3; ++x) diff[x] = p[x] - anchor[j][x];
            cross(axis[j], diff, jt + j*6);
            std::memcpy(jt + j*6 + 3, axis[j], sizeof(Vec));
        }
        // NumPy recognizes the symmetric rank-k product J @ J.T.
        blas.syrk(rowMajor, upper, trans, 6, 6, 1, jt, 6, 0, h, 6);
        for (int j = 0; j < 6; ++j) {
            for (int x = 0; x < j; ++x) h[j*6+x] = h[x*6+j];
            h[j*6+j] += 1e-4;
        }
        Int n = 6, one = 1, pivot[6], info;
        blas.gesv(&n, &one, h, &n, pivot, err, &n, &info);
        if (info) return false;
        double step[6];
        blas.gemv(rowMajor, noTrans, 6, 6, 1, jt, 6, err, 1, 0, step, 1);
        for (int j = 0; j < 6; ++j)
            q[j] = std::clamp(q[j] + std::clamp(step[j], -0.2, 0.2), limits[j], limits[6+j]);
    }
    return true;
}
