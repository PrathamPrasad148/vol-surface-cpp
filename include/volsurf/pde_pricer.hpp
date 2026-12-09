#pragma once

#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/types.hpp"

#include <cstddef>
#include <vector>

namespace volsurf {

/// Configuration for the Crank-Nicolson Dupire Forward PDE solver (with Rannacher startup).
struct PdePricerConfig {
    std::size_t n_space{401};              // Odd count keeps x = 0 exactly on a grid node
    std::size_t time_steps_per_year{160};  // Time resolution per year of maturity
    std::size_t min_steps_per_interval{8}; // Minimum steps between consecutive expiries
    std::size_t rannacher_steps{4};        // Fully-implicit half-steps at t = 0
    double x_min{-1.8};                    // Minimum log-forward-moneyness ln(K/F_t)
    double x_max{1.8};                     // Maximum log-forward-moneyness ln(K/F_t)
    double fallback_local_vol{0.20};       // Used only if isolated invalid nodes exist
    double max_local_vol{3.0};             // Upper safety clamp for PDE diffusion coefficient
};

/// Result of closed-loop Crank-Nicolson PDE validation against calibrated implied volatilities.
struct DupireRoundtripResult {
    bool passed{false};
    std::vector<double> expiries;
    std::vector<double> forwards;
    std::vector<double> strikes;
    std::vector<double> target_implied_vols; // row-major n_expiries x n_strikes
    std::vector<double> pde_implied_vols;    // row-major n_expiries x n_strikes
    std::vector<double> error_bps;           // row-major (pde_iv - target_iv) * 1e4
    std::vector<double> pde_prices;          // row-major undiscounted call prices
    double rmse_bps{0.0};
    double max_abs_error_bps{0.0};
    double elapsed_ms{0.0};
    std::size_t valid_nodes{0};
    std::size_t total_nodes{0};

    [[nodiscard]] std::size_t n_expiries() const noexcept { return expiries.size(); }
    [[nodiscard]] std::size_t n_strikes() const noexcept { return strikes.size(); }
};

/// Price European call options across all expiries and target_strikes in a single forward sweep
/// of the Crank-Nicolson Dupire PDE in log-forward-moneyness x = ln(K / F_t).
/// Returns row-major (n_expiries x n_target_strikes) undiscounted call prices.
[[nodiscard]] std::vector<double>
solve_dupire_forward_pde(const DupireSurfaceResult& dupire, const std::vector<double>& forwards,
                         const std::vector<double>& target_strikes,
                         const PdePricerConfig& config = {});

/// Closed-loop validation: solves the Crank-Nicolson Dupire Forward PDE using the extracted
/// local volatility surface, inverts PDE prices to implied volatilities via Newton-Brent,
/// and measures round-trip implied volatility error in basis points.
[[nodiscard]] DupireRoundtripResult validate_dupire_roundtrip(
    const MultiExpiryCalibrationResult& surface, const DupireSurfaceResult& dupire,
    const std::vector<double>& eval_strikes = {}, const PdePricerConfig& config = {});

/// Closed-loop validation directly against an arbitrary reference SurfaceGrid and its Dupire
/// surface.
[[nodiscard]] DupireRoundtripResult
validate_grid_dupire_roundtrip(const SurfaceGrid& reference_grid, const DupireSurfaceResult& dupire,
                               const PdePricerConfig& config = {});

} // namespace volsurf
