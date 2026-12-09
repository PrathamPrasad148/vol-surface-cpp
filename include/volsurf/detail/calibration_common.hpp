#pragma once

#include "volsurf/calibration.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/svi.hpp"
#include "volsurf/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace volsurf::detail {

/// Reparameterized SVI value, k-derivatives, and parameter Jacobians wrt (v_min, b, rho, m, sigma).
struct SviVminJet {
    double w{0.0};
    double dw_dk{0.0};
    double d2w_dk2{0.0};
    std::array<double, 5> dw_dx{};
    std::array<double, 5> ddw_dx{};
    std::array<double, 5> dd2w_dx{};
};

[[nodiscard]] inline SviParams svi_from_vmin_vec(std::span<const double> x) noexcept {
    const double v_min = x[0];
    const double b = x[1];
    const double rho = x[2];
    const double m = x[3];
    const double sigma = x[4];
    const double s_rho = std::sqrt(std::max(1e-12, 1.0 - rho * rho));
    const double a = v_min - b * sigma * s_rho;
    return SviParams{a, b, rho, m, sigma};
}

inline void svi_to_vmin_vec(const SviParams& p, std::span<double> x) noexcept {
    const double s_rho = std::sqrt(std::max(1e-12, 1.0 - p.rho * p.rho));
    x[0] = std::max(1e-6, p.a + p.b * p.sigma * s_rho);
    x[1] = std::clamp(p.b, 1e-5, 1.995);
    x[2] = std::clamp(p.rho, -0.995, 0.995);
    x[3] = std::clamp(p.m, -2.0, 2.0);
    x[4] = std::clamp(p.sigma, 1e-4, 2.0);
}

[[nodiscard]] inline SviVminJet eval_svi_vmin_jet(double k, std::span<const double> x) noexcept {
    const double v_min = x[0];
    const double b = x[1];
    const double rho = x[2];
    const double m = x[3];
    const double sigma = x[4];

    const double dk = k - m;
    const double r = std::hypot(dk, sigma);
    const double inv_r = 1.0 / r;
    const double inv_r3 = inv_r * inv_r * inv_r;
    const double inv_r5 = inv_r3 * inv_r * inv_r;
    const double s_rho = std::sqrt(std::max(1e-12, 1.0 - rho * rho));
    const double a = v_min - b * sigma * s_rho;

    SviVminJet j;
    j.w = a + b * (rho * dk + r);
    j.dw_dk = b * (rho + dk * inv_r);
    j.d2w_dk2 = b * (sigma * sigma) * inv_r3;

    j.dw_dx[0] = 1.0;
    j.dw_dx[1] = rho * dk + r - sigma * s_rho;
    j.dw_dx[2] = b * dk + (b * sigma * rho) / s_rho;
    j.dw_dx[3] = -j.dw_dk;
    j.dw_dx[4] = b * sigma * inv_r - b * s_rho;

    j.ddw_dx[0] = 0.0;
    j.ddw_dx[1] = rho + dk * inv_r;
    j.ddw_dx[2] = b;
    j.ddw_dx[3] = -j.d2w_dk2;
    j.ddw_dx[4] = -b * sigma * dk * inv_r3;

    j.dd2w_dx[0] = 0.0;
    j.dd2w_dx[1] = (sigma * sigma) * inv_r3;
    j.dd2w_dx[2] = 0.0;
    j.dd2w_dx[3] = 3.0 * b * (sigma * sigma) * dk * inv_r5;
    j.dd2w_dx[4] = b * sigma * (2.0 * dk * dk - sigma * sigma) * inv_r5;

    return j;
}

/// Evaluate dg/dx wrt SVI (v_min, b, rho, m, sigma) coordinates into out_grad[0..4].
inline void butterfly_g_gradient_vmin(double k, const SviVminJet& jet,
                                      std::span<double> out_grad) noexcept {
    const double a_term = 1.0 - (k * jet.dw_dk) / (2.0 * jet.w);
    const double dg_dw = (jet.dw_dk * (k * a_term + 0.25 * jet.dw_dk)) / (jet.w * jet.w);
    const double dg_ddw = -(k * a_term) / jet.w - 0.5 * jet.dw_dk * (1.0 / jet.w + 0.25);
    constexpr double dg_dd2w = 0.5;
    for (std::size_t c = 0; c < 5; ++c) {
        out_grad[c] = dg_dw * jet.dw_dx[c] + dg_ddw * jet.ddw_dx[c] + dg_dd2w * jet.dd2w_dx[c];
    }
}

[[nodiscard]] double estimate_atm_vol(const SmileSlice& slice);

void compute_slice_metrics(const SmileSlice& slice, std::span<const double> fitted,
                           std::span<const double> weights, CalibrationResult& out);

void aggregate_surface_metrics(std::span<const SmileSlice> sorted,
                               std::span<const std::vector<double>> slice_weights,
                               MultiExpiryCalibrationResult& result);

[[nodiscard]] std::vector<double> make_k_grid(double k_min, double k_max, std::size_t n);

[[nodiscard]] std::vector<SmileSlice> validate_and_sort_slices(std::span<const SmileSlice> slices);

[[nodiscard]] OptimizationResult
run_lsq_with_optimizer(OptimizerType optimizer, const ResidualFunc& res_fn,
                       const JacobianFunc& jac_fn, const std::vector<double>& x0,
                       const std::vector<double>& lo, const std::vector<double>& hi,
                       std::size_t max_iterations, double tol);

} // namespace volsurf::detail
