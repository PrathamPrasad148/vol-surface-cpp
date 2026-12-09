#pragma once

#include "volsurf/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace volsurf {

/// Output of Dupire local volatility and Breeden-Litzenberger density extraction.
struct DupireSurfaceResult {
    std::vector<double> expiries;
    std::vector<double> strikes;
    std::vector<double> local_vols; // row-major n_expiries x n_strikes (NaN on invalid points)
    std::vector<double> risk_neutral_density; // row-major n_expiries x n_strikes
    std::vector<double> butterfly_g;          // row-major n_expiries x n_strikes
    std::vector<double> dw_dt;                // row-major n_expiries x n_strikes
    std::vector<std::uint8_t> valid_mask;     // 1 if valid (dw_dt >= 0 and g > min_g), else 0
    std::size_t invalid_points{0};
    double min_local_vol{0.0};
    double max_local_vol{0.0};
    double min_density{0.0};

    [[nodiscard]] std::size_t n_expiries() const noexcept { return expiries.size(); }
    [[nodiscard]] std::size_t n_strikes() const noexcept { return strikes.size(); }
};

/// Single-expiry Breeden-Litzenberger risk-neutral probability density diagnostics.
struct DensityDiagnostics {
    double expiry{0.0};
    double forward{0.0};
    double integral{0.0};
    double mean_strike{0.0};
    double variance{0.0};
    double min_density{0.0};
    bool non_negative{true};
    std::vector<double> strikes;
    std::vector<double> densities;
};

/// Black (1976) call option price.
[[nodiscard]] double black_call_price(double forward, double strike, double expiry, double vol,
                                      double discount_factor = 1.0);

/// Black (1976) put option price.
[[nodiscard]] double black_put_price(double forward, double strike, double expiry, double vol,
                                     double discount_factor = 1.0);

/// Invert Black (1976) option price to implied volatility via safeguarded Newton-Brent.
[[nodiscard]] double black_implied_vol(double price, double forward, double strike, double expiry,
                                       OptionType type = OptionType::Call,
                                       double discount_factor = 1.0);

/// Extract Dupire local volatility and risk-neutral density from a discrete SurfaceGrid
/// using natural cubic splines in log-forward-moneyness and non-uniform finite differences in T.
[[nodiscard]] DupireSurfaceResult
extract_dupire_local_vol(const SurfaceGrid& grid, double min_g = 1e-8, double max_local_vol = 5.0);

/// Extract Dupire local volatility and risk-neutral density directly from calibrated SVI slices
/// using exact analytic SVI strike derivatives and non-uniform T differentiation at fixed k.
[[nodiscard]] DupireSurfaceResult
extract_dupire_from_svi(const std::vector<double>& expiries, const std::vector<double>& forwards,
                        const std::vector<SviParams>& slices, const std::vector<double>& strikes,
                        double min_g = 1e-8, double max_local_vol = 5.0);

/// Compute single-expiry risk-neutral density moments and positivity diagnostics
/// from discrete strike/implied-vol observations using natural cubic spline smoothing.
[[nodiscard]] DensityDiagnostics
compute_risk_neutral_density(const std::vector<double>& strikes,
                             const std::vector<double>& implied_vols, double forward,
                             double expiry);

/// Compute single-expiry risk-neutral density moments and positivity diagnostics
/// directly from analytic SVI derivatives.
[[nodiscard]] DensityDiagnostics compute_svi_density_diagnostics(const SviParams& params,
                                                                 double forward, double expiry,
                                                                 double k_min = -3.0,
                                                                 double k_max = 3.0,
                                                                 std::size_t n_points = 401);

/// Standard vol-desk smile summary statistics for a single expiry.
struct DeskSmileSummary {
    double expiry{0.0};
    double forward{0.0};
    double atm_vol{0.0};
    double vol_25d_call{0.0};
    double vol_25d_put{0.0};
    double strike_25d_call{0.0};
    double strike_25d_put{0.0};
    double rr_25d{0.0};
    double bf_25d{0.0};
};

/// Black (1976) delta for a given strike and volatility:
/// Call delta in (0, discount_factor), Put delta in (-discount_factor, 0).
[[nodiscard]] double delta_from_strike(double forward, double strike, double expiry, double vol,
                                       OptionType type = OptionType::Call,
                                       double discount_factor = 1.0);

/// Closed-form Black (1976) strike inversion for a target delta and volatility.
[[nodiscard]] double strike_from_delta(double delta, double forward, double expiry, double vol,
                                       OptionType type = OptionType::Call,
                                       double discount_factor = 1.0);

/// Solve for strike K along an arbitrary smile vol_fn(K) matching target Black delta.
[[nodiscard]] double smile_strike_from_delta(double delta, double forward, double expiry,
                                             const std::function<double(double)>& vol_fn,
                                             OptionType type = OptionType::Call,
                                             double discount_factor = 1.0);

/// Compute ATM vol, 25D Risk Reversal, and 25D Butterfly for a single smile callback.
[[nodiscard]] DeskSmileSummary
compute_desk_smile_summary(double forward, double expiry,
                           const std::function<double(double)>& vol_fn,
                           double discount_factor = 1.0);

} // namespace volsurf
