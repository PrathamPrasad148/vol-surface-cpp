#pragma once

#include "volsurf/dupire.hpp"
#include "volsurf/types.hpp"

#include <cstddef>
#include <vector>

namespace volsurf {

/// Configuration for single-slice and multi-expiry SABR calibration.
struct SabrCalibrationConfig {
    double beta{0.5};
    double shift{0.0};
    bool calibrate_beta{false};
    bool use_atm_alpha_solver{false};
    OptimizerType optimizer{OptimizerType::LevenbergMarquardt};
    WeightingScheme weighting{WeightingScheme::Uniform};
    std::size_t max_iterations{200};
    double tol{1e-10};
    bool multi_start{true};
};

/// Configuration for single-slice and multi-expiry SVI calibration.
struct SviCalibrationConfig {
    OptimizerType optimizer{OptimizerType::LevenbergMarquardt};
    WeightingScheme weighting{WeightingScheme::Uniform};
    std::size_t max_iterations{300};
    double tol{1e-10};
    bool multi_start{true};
    bool enforce_butterfly_arbitrage{true};
    double butterfly_penalty{25.0};
    bool enforce_calendar_arbitrage{true};
    double calendar_penalty{100.0};
    std::size_t arbitrage_grid_points{81};
    double k_min{-2.5};
    double k_max{2.5};
};

/// Configuration for global arbitrage-free SSVI surface calibration.
struct SsviCalibrationConfig {
    OptimizerType optimizer{OptimizerType::LevenbergMarquardt};
    WeightingScheme weighting{WeightingScheme::Uniform};
    std::size_t max_iterations{300};
    double tol{1e-10};
    bool multi_start{true};
    std::size_t arbitrage_grid_points{81};
    double k_min{-2.5};
    double k_max{2.5};
};

/// Result of multi-expiry surface calibration across all tenors.
struct MultiExpiryCalibrationResult {
    bool all_converged{false};
    bool arbitrage_free{false};
    bool has_bid_ask{false};
    std::size_t total_iterations{0};
    double total_rmse{0.0};
    double weighted_rmse{0.0};
    double max_abs_error{0.0};
    double bid_ask_hit_rate{0.0};
    double elapsed_ms{0.0};
    std::string model_name;
    std::vector<double> expiries;
    std::vector<double> forwards;
    std::vector<SabrParams> sabr_slices;
    std::vector<SviParams> svi_slices;
    SsviParams ssvi_params{};
    std::vector<CalibrationResult> slice_results;
    ArbitrageReport arbitrage_report;
};

/// Compute effective per-quote weights for a SmileSlice under the chosen weighting scheme.
[[nodiscard]] std::vector<double> compute_slice_weights(const SmileSlice& slice,
                                                        WeightingScheme scheme);

/// Calibrate SABR parameters to a single-expiry implied volatility smile.
[[nodiscard]] CalibrationResult calibrate_sabr_slice(const SmileSlice& slice,
                                                     const SabrCalibrationConfig& config = {},
                                                     const SabrParams* initial_guess = nullptr);

/// Calibrate raw SVI parameters to a single-expiry implied volatility smile.
[[nodiscard]] CalibrationResult calibrate_svi_slice(const SmileSlice& slice,
                                                    const SviCalibrationConfig& config = {},
                                                    const SviParams* initial_guess = nullptr);

/// Calibrate a multi-expiry SABR volatility surface with cross-tenor warm-starting
/// and grid-based static arbitrage diagnostics.
[[nodiscard]] MultiExpiryCalibrationResult
calibrate_sabr_surface(const std::vector<SmileSlice>& slices,
                       const SabrCalibrationConfig& config = {});

/// Calibrate a multi-expiry SVI volatility surface with optional joint penalty refinement
/// to eliminate static butterfly and calendar arbitrage violations.
[[nodiscard]] MultiExpiryCalibrationResult
calibrate_svi_surface(const std::vector<SmileSlice>& slices,
                      const SviCalibrationConfig& config = {});

/// Jointly calibrate a global arbitrage-free power-law SSVI surface across all expiries.
[[nodiscard]] MultiExpiryCalibrationResult
calibrate_ssvi_surface(const std::vector<SmileSlice>& slices,
                       const SsviCalibrationConfig& config = {});

/// Evaluate a calibrated SABR, SVI, or SSVI multi-expiry surface onto a rectangular strike/expiry
/// SurfaceGrid.
[[nodiscard]] SurfaceGrid evaluate_surface_grid(const MultiExpiryCalibrationResult& surface,
                                                const std::vector<double>& strikes,
                                                double risk_free_rate = 0.0,
                                                double dividend_yield = 0.0);

/// Compute vol-desk ATM, 25D Risk Reversal, and 25D Butterfly summaries across all calibrated
/// tenors.
[[nodiscard]] std::vector<DeskSmileSummary>
compute_surface_desk_summaries(const MultiExpiryCalibrationResult& surface,
                               double risk_free_rate = 0.0);

} // namespace volsurf
