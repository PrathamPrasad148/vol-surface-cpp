#pragma once

#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace volsurf {

/// Supported path-dependent and forward-skew exotic option payoffs.
enum class ExoticPayoffType : std::uint8_t {
    DownAndOutCall = 0,
    UpAndOutPut = 1,
    DownAndInPut = 2,
    UpAndInCall = 3,
    ArithmeticAsianCall = 4,
    ArithmeticAsianPut = 5,
    ForwardStartCall = 6,
    ForwardStartPut = 7
};

/// Contract specification for Monte Carlo exotic option pricing.
struct ExoticOptionSpec {
    ExoticPayoffType type{ExoticPayoffType::DownAndOutCall};
    double spot{100.0};
    double strike{100.0};
    double barrier{85.0};
    double expiry{1.0};
    double start_time{0.25};       // T1 for ForwardStart (0 < start_time < expiry)
    double forward_moneyness{1.0}; // kappa for ForwardStart: max(+/-(S_T2 - kappa * S_T1), 0)
    double risk_free_rate{0.04};
    double dividend_yield{0.01};
};

/// Configuration for the Dupire local-volatility Monte Carlo pricer.
struct McPricerConfig {
    std::size_t n_paths{50000};
    std::size_t steps_per_year{100};
    std::uint64_t seed{42};
    std::size_t num_threads{0}; // 0 = auto hardware_concurrency()
    bool use_antithetic{true};
    bool use_control_variate{true};
    bool use_brownian_bridge{true};
    double fallback_local_vol{0.20};
    double max_local_vol{3.0};
};

/// Exotic pricing output with Monte Carlo standard error and Flat-BS skew model risk comparison.
struct ExoticMcResult {
    double dupire_price{0.0};
    double dupire_std_error{0.0};
    double ci_95_low{0.0};
    double ci_95_high{0.0};
    double flat_bs_price{0.0};
    double flat_atm_vol{0.0};
    double skew_adjustment{0.0};
    double knockout_or_exercise_prob{0.0};
    double elapsed_ms{0.0};
    std::size_t paths_simulated{0};
    std::size_t time_steps{0};
};

/// Analytical continuous-monitoring Reiner-Rubinstein (1991) Black-Scholes barrier price.
[[nodiscard]] double analytical_barrier_bs(ExoticPayoffType type, double spot, double strike,
                                           double barrier, double expiry, double vol, double r,
                                           double q);

/// Analytical Rubinstein (1991) Black-Scholes Forward-Start option price.
[[nodiscard]] double analytical_forward_start_bs(bool is_call, double spot,
                                                 double forward_moneyness, double start_time,
                                                 double expiry, double vol, double r, double q);

/// Analytical discrete-monitoring Geometric Asian Black-Scholes option price.
[[nodiscard]] double analytical_discrete_geom_asian_bs(bool is_call, double spot, double strike,
                                                       double expiry, std::size_t n_fixings,
                                                       double vol, double r, double q);

/// Price a path-dependent or forward-start exotic option under a calibrated Dupire local-vol
/// surface with Antithetic Variates, Brownian-bridge barrier monitoring, and coupled Flat-BS
/// control variate.
[[nodiscard]] ExoticMcResult price_exotic_mc(const MultiExpiryCalibrationResult& surface,
                                             const DupireSurfaceResult& dupire,
                                             const ExoticOptionSpec& spec,
                                             const McPricerConfig& config = {});

/// Price an exotic option directly from a DupireSurfaceResult and forward curve (using supplied
/// flat_atm_vol as the Flat Black-Scholes benchmark and coupled control variate).
[[nodiscard]] ExoticMcResult price_exotic_mc_from_dupire(const DupireSurfaceResult& dupire,
                                                         const std::vector<double>& forwards,
                                                         double flat_atm_vol,
                                                         const ExoticOptionSpec& spec,
                                                         const McPricerConfig& config = {});

} // namespace volsurf
