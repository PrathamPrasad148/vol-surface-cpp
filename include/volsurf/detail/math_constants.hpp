#pragma once

#include <cmath>
#include <numbers>

namespace volsurf::detail {

inline constexpr double kSqrt2 = std::numbers::sqrt2;
inline constexpr double kInvSqrt2 = 0.5 * std::numbers::sqrt2;
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * std::numbers::pi;
inline constexpr double kInvSqrtPi = std::numbers::inv_sqrtpi;
inline constexpr double kInvSqrt2Pi = std::numbers::inv_sqrtpi * kInvSqrt2;

[[nodiscard]] inline double normal_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

[[nodiscard]] inline double normal_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

} // namespace volsurf::detail
