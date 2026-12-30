// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Anton Maurer
//
// 3D vector, 3x3 rotation matrix, and unit quaternion linear algebra.

#pragma once

#include "osv/platform.hpp"

namespace osv {

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(double s) const noexcept { return {x * s, y * s, z * s}; }

    double dot(const Vec3& o) const noexcept { return x * o.x + y * o.y + z * o.z; }

    Vec3 cross(const Vec3& o) const noexcept {
        return {
            y * o.z - z * o.y,
            z * o.x - x * o.z,
            x * o.y - y * o.x,
        };
    }

    double norm_sq() const noexcept { return x * x + y * y + z * z; }
    double norm() const noexcept { return math::sqrt(norm_sq()); }

    Vec3 normalized() const noexcept {
        double n = norm();
        if (n < 1e-12) return {0.0, 0.0, 0.0};
        double inv = 1.0 / n;
        return {x * inv, y * inv, z * inv};
    }
};

// Row-major 3x3 matrix: element (row r, col c) = m[r * 3 + c]
struct Mat3 {
    double m[9] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
    };

    static constexpr Mat3 identity() noexcept { return Mat3{}; }

    Vec3 operator*(const Vec3& v) const noexcept {
        return {
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[3] * v.x + m[4] * v.y + m[5] * v.z,
            m[6] * v.x + m[7] * v.y + m[8] * v.z,
        };
    }

    Mat3 operator*(const Mat3& o) const noexcept {
        Mat3 r{};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                r.m[row * 3 + col] =
                    m[row * 3 + 0] * o.m[0 * 3 + col] +
                    m[row * 3 + 1] * o.m[1 * 3 + col] +
                    m[row * 3 + 2] * o.m[2 * 3 + col];
            }
        }
        return r;
    }

    Mat3 transposed() const noexcept {
        return Mat3{{
            m[0], m[3], m[6],
            m[1], m[4], m[7],
            m[2], m[5], m[8],
        }};
    }

    static Mat3 rot_x(double rad) noexcept {
        double c = math::cos(rad);
        double s = math::sin(rad);
        return Mat3{{
            1.0, 0.0, 0.0,
            0.0, c,  -s,
            0.0, s,   c,
        }};
    }

    static Mat3 rot_y(double rad) noexcept {
        double c = math::cos(rad);
        double s = math::sin(rad);
        return Mat3{{
             c,  0.0, s,
            0.0, 1.0, 0.0,
            -s,  0.0, c,
        }};
    }

    static Mat3 rot_z(double rad) noexcept {
        double c = math::cos(rad);
        double s = math::sin(rad);
        return Mat3{{
            c,  -s,  0.0,
            s,   c,  0.0,
            0.0, 0.0, 1.0,
        }};
    }
};

// Unit quaternion (w, x, y, z)
struct Quat {
    double w = 1.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    static constexpr Quat identity() noexcept { return {1.0, 0.0, 0.0, 0.0}; }

    double norm_sq() const noexcept { return w * w + x * x + y * y + z * z; }
    double norm() const noexcept { return math::sqrt(norm_sq()); }

    bool is_valid() const noexcept {
        double n2 = norm_sq();
        return math::isfinite_f64(n2) && n2 > 1e-8;
    }

    Quat normalized() const noexcept {
        double n = norm();
        if (n < 1e-12) return identity();
        double inv = 1.0 / n;
        return {w * inv, x * inv, y * inv, z * inv};
    }

    Quat conjugate() const noexcept { return {w, -x, -y, -z}; }

    Quat operator*(const Quat& b) const noexcept {
        return {
            w * b.w - x * b.x - y * b.y - z * b.z,
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w,
        };
    }

    static Quat from_axis_angle(const Vec3& axis, double rad) noexcept {
        Vec3 u = axis.normalized();
        double half = 0.5 * rad;
        double s = math::sin(half);
        return {math::cos(half), u.x * s, u.y * s, u.z * s};
    }

    // Standard Hamilton quaternion -> 3x3 rotation matrix
    Mat3 to_mat3() const noexcept {
        Quat q = normalized();
        double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
        double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
        double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
        return Mat3{{
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
        }};
    }

    // Convert orthonormal 3x3 rotation matrix to unit quaternion
    static Quat from_mat3(const Mat3& R) noexcept {
        double tr = R.m[0] + R.m[4] + R.m[8];
        Quat q;
        if (tr > 0.0) {
            double s = math::sqrt(tr + 1.0) * 2.0;
            q.w = 0.25 * s;
            q.x = (R.m[7] - R.m[5]) / s;
            q.y = (R.m[2] - R.m[6]) / s;
            q.z = (R.m[3] - R.m[1]) / s;
        } else if (R.m[0] > R.m[4] && R.m[0] > R.m[8]) {
            double s = math::sqrt(1.0 + R.m[0] - R.m[4] - R.m[8]) * 2.0;
            q.w = (R.m[7] - R.m[5]) / s;
            q.x = 0.25 * s;
            q.y = (R.m[1] + R.m[3]) / s;
            q.z = (R.m[2] + R.m[6]) / s;
        } else if (R.m[4] > R.m[8]) {
            double s = math::sqrt(1.0 + R.m[4] - R.m[0] - R.m[8]) * 2.0;
            q.w = (R.m[2] - R.m[6]) / s;
            q.x = (R.m[1] + R.m[3]) / s;
            q.y = 0.25 * s;
            q.z = (R.m[5] + R.m[7]) / s;
        } else {
            double s = math::sqrt(1.0 + R.m[8] - R.m[0] - R.m[4]) * 2.0;
            q.w = (R.m[3] - R.m[1]) / s;
            q.x = (R.m[2] + R.m[6]) / s;
            q.y = (R.m[5] + R.m[7]) / s;
            q.z = 0.25 * s;
        }
        return q.normalized();
    }

    static Quat slerp(const Quat& a_in, const Quat& b_in, double t) noexcept {
        Quat a = a_in.normalized();
        Quat b = b_in.normalized();
        double dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        if (dot < 0.0) {
            b   = {-b.w, -b.x, -b.y, -b.z};
            dot = -dot;
        }
        if (dot > 0.9995) {
            return Quat{
                a.w + t * (b.w - a.w),
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
            }.normalized();
        }
        double theta0    = math::acos(math::clamp(dot, -1.0, 1.0));
        double sin_th0   = math::sin(theta0);
        double s0        = math::sin((1.0 - t) * theta0) / sin_th0;
        double s1        = math::sin(t * theta0) / sin_th0;
        return Quat{
            s0 * a.w + s1 * b.w,
            s0 * a.x + s1 * b.x,
            s0 * a.y + s1 * b.y,
            s0 * a.z + s1 * b.z,
        }.normalized();
    }
};

} // namespace osv
