#pragma once

#include "volsurf/dupire.hpp"
#include "volsurf/types.hpp"

#include <cstddef>
#include <vector>

namespace volsurf {

/// Value and exact analytic derivatives of power-law SSVI total variance w(k, theta).
struct SsviDerivatives {
    double w{0.0};
    double dw_dk{0.0};
    double d2w_dk2{0.0};
    double dw_dtheta{0.0};
    double d_rho{0.0};
    double d_eta{0.0};
    double d_gamma{0.0};
    double phi{0.0};
    double dphi_dtheta{0.0};
};

/// Power-law mixing function phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma)).
[[nodiscard]] double ssvi_phi(double theta, double eta, double gamma);

/// Power-law SSVI total implied variance w(k, theta).
[[nodiscard]] double ssvi_total_variance(double log_moneyness, double theta, double rho, double eta,
                                         double gamma);

/// SSVI Black implied volatility sqrt(w(k, theta) / expiry).
[[nodiscard]] double ssvi_implied_vol(double log_moneyness, double expiry, double theta, double rho,
                                      double eta, double gamma);

/// Evaluate SSVI total variance along with analytic k-, theta-, and parameter-derivatives.
[[nodiscard]] SsviDerivatives ssvi_eval_with_derivatives(double log_moneyness, double theta,
                                                         double rho, double eta, double gamma);

/// Exact algebraic conversion of SSVI at a single expiry into equivalent raw SviParams.
[[nodiscard]] SviParams ssvi_slice_to_svi(const SsviParams& ssvi, std::size_t expiry_idx);

/// Convert all SSVI expiry slices into equivalent raw SviParams slices.
[[nodiscard]] std::vector<SviParams> ssvi_to_svi_slices(const SsviParams& ssvi);

/// Batch evaluation of SSVI implied volatilities across strikes for a single expiry slice.
[[nodiscard]] std::vector<double> ssvi_implied_vols(const std::vector<double>& strikes,
                                                    double forward, double expiry, double theta,
                                                    double rho, double eta, double gamma);

/// Validate SSVI surface against Gatheral-Jacquier sufficient bounds and grid butterfly/calendar
/// checks.
[[nodiscard]] ArbitrageReport check_ssvi_arbitrage(const SsviParams& ssvi, double k_min = -2.5,
                                                   double k_max = 2.5, std::size_t n_points = 201,
                                                   double tol = -1e-9);

/// Extract Dupire local volatility and risk-neutral density from a calibrated SSVI surface.
[[nodiscard]] DupireSurfaceResult extract_dupire_from_ssvi(const SsviParams& ssvi,
                                                           const std::vector<double>& strikes,
                                                           double min_g = 1e-8,
                                                           double max_local_vol = 5.0);

} // namespace volsurf
