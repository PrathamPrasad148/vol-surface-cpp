#pragma once

#include "volsurf/types.hpp"

#include <vector>

namespace volsurf {

/// Value and exact partial derivatives of Hagan SABR implied volatility
/// with respect to (alpha, beta, rho, nu).
struct SabrJacobian {
    double vol{0.0};
    double d_alpha{0.0};
    double d_beta{0.0};
    double d_rho{0.0};
    double d_nu{0.0};
};

/// Hagan (2002) Black (lognormal) implied volatility for general beta in [0, 1],
/// including smooth near-ATM Legendre-Taylor asymptotics, optional forward shift,
/// and exact beta = 0 normal-backbone Black implied volatility limit.
[[nodiscard]] double sabr_implied_vol(double strike, double forward, double expiry,
                                      const SabrParams& params);

/// Exact ATM (strike == forward) Hagan Black implied volatility limit.
[[nodiscard]] double sabr_atm_vol(double forward, double expiry, const SabrParams& params);

/// Hagan Bachelier (normal) implied volatility.
/// For beta == 0, evaluates the exact normal SABR formula (supporting signed F, K).
/// For beta in (0, 1], evaluates the Obloj/Hagan normal implied vol expansion.
[[nodiscard]] double sabr_normal_vol(double strike, double forward, double expiry,
                                     const SabrParams& params);

/// Exact Hagan Black implied volatility together with machine-precision forward-mode
/// dual-number derivatives with respect to (alpha, beta, rho, nu).
[[nodiscard]] SabrJacobian sabr_implied_vol_with_jacobian(double strike, double forward,
                                                          double expiry, const SabrParams& params);

/// Vectorized evaluation of Hagan Black implied volatility across strikes.
[[nodiscard]] std::vector<double> sabr_implied_vols(const std::vector<double>& strikes,
                                                    double forward, double expiry,
                                                    const SabrParams& params);

/// Solve the Hagan ATM cubic equation for the smallest positive real root alpha > 0
/// matching a target ATM Black implied volatility.
[[nodiscard]] double sabr_solve_alpha_from_atm(double atm_vol, double forward, double expiry,
                                               double beta, double rho, double nu,
                                               double shift = 0.0);

} // namespace volsurf
