#pragma once

#include "volsurf/types.hpp"

#include <vector>

namespace volsurf {

/// Analytical Black (1976) option Greeks.
struct BlackGreeks {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double vanna{0.0};
    double volga{0.0};
};

/// Black-76 Greeks alongside Sticky-Strike, Sticky-Delta, Hagan SABR, and Bartlett SABR hedge
/// ratios.
struct SmileAdjustedGreeks {
    double strike{0.0};
    double implied_vol{0.0};
    BlackGreeks bs{};
    double dvol_dforward_sticky_delta{0.0};
    double dvol_dforward_model{0.0};
    double dvol_dalpha{0.0};
    double sticky_strike_delta{0.0};
    double sticky_delta{0.0};
    double sabr_hagan_delta{0.0};
    double bartlett_delta{0.0};
};

/// Compute analytical Black (1976) price, delta, gamma, vega, vanna, and volga.
[[nodiscard]] BlackGreeks compute_black_greeks(double forward, double strike, double expiry,
                                               double vol, OptionType type = OptionType::Call,
                                               double discount_factor = 1.0);

/// Compute Black and smile-adjusted Greeks (including Hagan SABR and Bartlett deltas)
/// for a calibrated SABR smile.
[[nodiscard]] SmileAdjustedGreeks compute_sabr_smile_greeks(double forward, double strike,
                                                            double expiry, const SabrParams& params,
                                                            OptionType type = OptionType::Call,
                                                            double discount_factor = 1.0);

/// Compute Black and sticky-delta smile-adjusted Greeks for a raw SVI slice.
[[nodiscard]] SmileAdjustedGreeks compute_svi_smile_greeks(double forward, double strike,
                                                           double expiry, const SviParams& params,
                                                           OptionType type = OptionType::Call,
                                                           double discount_factor = 1.0);

/// Compute Black and sticky-delta smile-adjusted Greeks for an SSVI slice.
[[nodiscard]] SmileAdjustedGreeks compute_ssvi_smile_greeks(double forward, double strike,
                                                            double expiry, double theta, double rho,
                                                            double eta, double gamma,
                                                            OptionType type = OptionType::Call,
                                                            double discount_factor = 1.0);

/// Vectorized smile-adjusted Greeks over a strike grid for SABR.
[[nodiscard]] std::vector<SmileAdjustedGreeks>
compute_sabr_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                                const SabrParams& params, OptionType type = OptionType::Call,
                                double discount_factor = 1.0);

/// Vectorized smile-adjusted Greeks over a strike grid for SVI.
[[nodiscard]] std::vector<SmileAdjustedGreeks>
compute_svi_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                               const SviParams& params, OptionType type = OptionType::Call,
                               double discount_factor = 1.0);

/// Vectorized smile-adjusted Greeks over a strike grid for SSVI.
[[nodiscard]] std::vector<SmileAdjustedGreeks>
compute_ssvi_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                                double theta, double rho, double eta, double gamma,
                                OptionType type = OptionType::Call, double discount_factor = 1.0);

} // namespace volsurf
