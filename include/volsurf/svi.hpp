#pragma once

#include "volsurf/types.hpp"

#include <cstddef>
#include <vector>

namespace volsurf {

/// Value, log-moneyness derivatives (w', w''), and parameter sensitivities of raw SVI.
struct SviDerivatives {
    double w{0.0};
    double dw_dk{0.0};
    double d2w_dk2{0.0};
    double d_a{1.0};
    double d_b{0.0};
    double d_rho{0.0};
    double d_m{0.0};
    double d_sigma{0.0};
};

/// Raw SVI total implied variance w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2)).
[[nodiscard]] double svi_total_variance(double log_moneyness, const SviParams& params);

/// Raw SVI Black implied volatility sqrt(w(k) / T).
[[nodiscard]] double svi_implied_vol(double log_moneyness, double expiry, const SviParams& params);

/// Evaluate raw SVI total variance alongside analytic derivatives w'(k), w''(k),
/// and exact partial derivatives with respect to (a, b, rho, m, sigma).
[[nodiscard]] SviDerivatives svi_eval_with_derivatives(double log_moneyness,
                                                       const SviParams& params);

/// Gatheral-Durrleman butterfly density factor g(k) from total variance and its k-derivatives.
/// Static butterfly no-arbitrage requires g(k) >= 0 and w(k) > 0.
[[nodiscard]] double total_variance_butterfly_g(double log_moneyness, double total_variance,
                                                double dw_dk, double d2w_dk2) noexcept;

/// Evaluate Gatheral-Durrleman butterfly density factor g(k) directly from raw SVI parameters.
[[nodiscard]] double svi_butterfly_g(double log_moneyness, const SviParams& params);

/// Batch evaluation of raw SVI total variances over log-moneyness values.
[[nodiscard]] std::vector<double> svi_total_variances(const std::vector<double>& log_moneyness,
                                                      const SviParams& params);

/// Batch evaluation of raw SVI Black implied volatilities over strikes.
[[nodiscard]] std::vector<double> svi_implied_vols(const std::vector<double>& strikes,
                                                   double forward, double expiry,
                                                   const SviParams& params);

/// Validate a single SVI smile slice for positive variance, Lee wing bound, and butterfly g(k) >=
/// 0.
[[nodiscard]] ArbitrageReport check_butterfly_arbitrage(const SviParams& params,
                                                        double expiry = 1.0, double forward = 100.0,
                                                        double k_min = -2.5, double k_max = 2.5,
                                                        std::size_t n_points = 201,
                                                        double tol = -1e-9);

/// Validate forward-moneyness total variance monotonicity w(T_{i+1}, k) >= w(T_i, k).
[[nodiscard]] ArbitrageReport check_calendar_arbitrage(const std::vector<double>& expiries,
                                                       const std::vector<SviParams>& slices,
                                                       double k_min = -2.5, double k_max = 2.5,
                                                       std::size_t n_points = 201,
                                                       double tol = -1e-9);

/// Unified static arbitrage check (variance positivity, Lee wing bounds, butterfly, calendar)
/// across a multi-expiry SVI volatility surface.
[[nodiscard]] ArbitrageReport
check_surface_arbitrage(const std::vector<double>& expiries, const std::vector<double>& forwards,
                        const std::vector<SviParams>& slices, double k_min = -2.5,
                        double k_max = 2.5, std::size_t n_points = 201, double tol = -1e-9);

/// Static butterfly and calendar arbitrage validation on an arbitrary SurfaceGrid.
[[nodiscard]] ArbitrageReport check_grid_arbitrage(const SurfaceGrid& grid, double tol = -1e-9);

} // namespace volsurf
