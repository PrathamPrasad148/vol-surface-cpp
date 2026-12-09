#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace volsurf {

/// Option exercise payoff type.
enum class OptionType : std::uint8_t { Call = 0, Put = 1 };

/// Numerical optimization backend selection.
enum class OptimizerType : std::uint8_t { LevenbergMarquardt = 0, LbfgsB = 1 };

/// Observation weighting scheme during calibration.
enum class WeightingScheme : std::uint8_t {
    Uniform = 0,
    VegaWeighted = 1,
    InverseSpreadWeighted = 2,
    BidAskCorridor = 3
};

/// Single quoted vanilla option observation.
struct OptionQuote {
    double strike{0.0};
    double expiry{0.0};
    double forward{0.0};
    double market_vol{0.0};
    double bid_vol{0.0};
    double ask_vol{0.0};
    double weight{1.0};
    OptionType type{OptionType::Call};

    [[nodiscard]] bool is_valid() const noexcept {
        return std::isfinite(strike) && strike > 0.0 && std::isfinite(expiry) && expiry > 0.0 &&
               std::isfinite(forward) && forward > 0.0 && std::isfinite(market_vol) &&
               market_vol > 0.0 && std::isfinite(weight) && weight >= 0.0;
    }
};

/// Single-expiry implied volatility smile across strikes.
struct SmileSlice {
    double expiry{0.0};
    double forward{0.0};
    double discount_factor{1.0};
    std::vector<double> strikes;
    std::vector<double> market_vols;
    std::vector<double> weights;
    std::vector<double> bid_vols;
    std::vector<double> ask_vols;

    [[nodiscard]] std::size_t size() const noexcept { return strikes.size(); }

    [[nodiscard]] bool empty() const noexcept { return strikes.empty(); }

    [[nodiscard]] bool has_bid_ask() const noexcept {
        return !strikes.empty() && bid_vols.size() == strikes.size() &&
               ask_vols.size() == strikes.size();
    }

    [[nodiscard]] double effective_weight(std::size_t idx) const noexcept {
        if (weights.size() == strikes.size()) {
            return weights[idx];
        }
        return 1.0;
    }

    [[nodiscard]] bool is_valid() const noexcept {
        if (!std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(forward) || forward <= 0.0 ||
            !std::isfinite(discount_factor) || discount_factor <= 0.0) {
            return false;
        }
        if (strikes.empty() || strikes.size() != market_vols.size()) {
            return false;
        }
        if (!weights.empty() && weights.size() != strikes.size()) {
            return false;
        }
        if (!bid_vols.empty() && bid_vols.size() != strikes.size()) {
            return false;
        }
        if (!ask_vols.empty() && ask_vols.size() != strikes.size()) {
            return false;
        }
        for (std::size_t i = 0; i < strikes.size(); ++i) {
            if (!std::isfinite(strikes[i]) || strikes[i] <= 0.0 || !std::isfinite(market_vols[i]) ||
                market_vols[i] <= 0.0) {
                return false;
            }
            if (!weights.empty() && (!std::isfinite(weights[i]) || weights[i] < 0.0)) {
                return false;
            }
            if (!bid_vols.empty() && (!std::isfinite(bid_vols[i]) || bid_vols[i] <= 0.0)) {
                return false;
            }
            if (!ask_vols.empty() && (!std::isfinite(ask_vols[i]) || ask_vols[i] <= 0.0)) {
                return false;
            }
            if (!bid_vols.empty() && !ask_vols.empty() && bid_vols[i] > ask_vols[i]) {
                return false;
            }
        }
        return true;
    }

    /// Build a strike-sorted SmileSlice from quotes sharing an expiry and forward.
    [[nodiscard]] static SmileSlice from_quotes(const std::vector<OptionQuote>& quotes,
                                                double discount_factor_val = 1.0) {
        if (quotes.empty()) {
            throw std::invalid_argument("SmileSlice::from_quotes: quotes cannot be empty");
        }
        std::vector<OptionQuote> sorted = quotes;
        std::sort(sorted.begin(), sorted.end(),
                  [](const OptionQuote& a, const OptionQuote& b) { return a.strike < b.strike; });

        SmileSlice slice;
        slice.expiry = sorted.front().expiry;
        slice.forward = sorted.front().forward;
        slice.discount_factor = discount_factor_val;
        slice.strikes.reserve(sorted.size());
        slice.market_vols.reserve(sorted.size());
        slice.weights.reserve(sorted.size());

        bool all_bid_ask = true;
        for (const auto& q : sorted) {
            if (!(q.bid_vol > 0.0 && q.ask_vol >= q.bid_vol)) {
                all_bid_ask = false;
                break;
            }
        }
        if (all_bid_ask) {
            slice.bid_vols.reserve(sorted.size());
            slice.ask_vols.reserve(sorted.size());
        }

        for (const auto& q : sorted) {
            if (!q.is_valid()) {
                throw std::invalid_argument("SmileSlice::from_quotes: invalid quote encountered");
            }
            slice.strikes.push_back(q.strike);
            slice.market_vols.push_back(q.market_vol);
            slice.weights.push_back(q.weight);
            if (all_bid_ask) {
                slice.bid_vols.push_back(q.bid_vol);
                slice.ask_vols.push_back(q.ask_vol);
            }
        }
        return slice;
    }
};

/// Hagan SABR model parameters (with optional forward shift for low/negative rates).
struct SabrParams {
    double alpha{0.2};
    double beta{0.5};
    double rho{-0.3};
    double nu{0.4};
    double shift{0.0};

    [[nodiscard]] bool is_valid() const noexcept {
        return std::isfinite(alpha) && alpha > 0.0 && std::isfinite(beta) && beta >= 0.0 &&
               beta <= 1.0 && std::isfinite(rho) && rho > -1.0 && rho < 1.0 && std::isfinite(nu) &&
               nu >= 0.0 && std::isfinite(shift) && shift >= 0.0;
    }
};

/// Raw SVI total implied variance parameters:
/// w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))
struct SviParams {
    double a{0.04};
    double b{0.1};
    double rho{-0.4};
    double m{0.0};
    double sigma{0.1};

    [[nodiscard]] double min_total_variance() const noexcept {
        const double disc = std::max(0.0, 1.0 - rho * rho);
        return a + b * sigma * std::sqrt(disc);
    }

    [[nodiscard]] double wing_slope_bound() const noexcept { return b * (1.0 + std::abs(rho)); }

    [[nodiscard]] bool is_valid() const noexcept {
        return std::isfinite(a) && std::isfinite(b) && b >= 0.0 && std::isfinite(rho) &&
               std::abs(rho) < 1.0 && std::isfinite(m) && std::isfinite(sigma) && sigma > 0.0 &&
               min_total_variance() >= 0.0;
    }
};

/// Global arbitrage-free power-law SSVI surface parameterization (Gatheral & Jacquier 2014):
/// w(k, theta_t) = (theta_t / 2) * (1 + rho * phi(theta_t) * k + sqrt((phi(theta_t) * k + rho)^2 +
/// (1 - rho^2))) with phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma)).
struct SsviParams {
    double rho{-0.4};
    double eta{0.8};
    double gamma{0.4};
    std::vector<double> expiries;
    std::vector<double> forwards;
    std::vector<double> theta; // ATM total variance per expiry

    [[nodiscard]] double butterfly_bound_lhs() const noexcept {
        return eta * (1.0 + std::abs(rho));
    }

    [[nodiscard]] bool satisfies_sufficient_no_arbitrage() const noexcept {
        if (!is_valid()) {
            return false;
        }
        if (gamma <= 0.0 || gamma > 0.5 || butterfly_bound_lhs() > 2.0 + 1e-12) {
            return false;
        }
        for (std::size_t i = 1; i < theta.size(); ++i) {
            if (theta[i] < theta[i - 1] - 1e-12) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool is_valid() const noexcept {
        if (!std::isfinite(rho) || std::abs(rho) >= 1.0 || !std::isfinite(eta) || eta <= 0.0 ||
            !std::isfinite(gamma) || gamma <= 0.0 || gamma >= 1.0) {
            return false;
        }
        if (expiries.empty() || expiries.size() != theta.size() ||
            (!forwards.empty() && forwards.size() != expiries.size())) {
            return false;
        }
        for (std::size_t i = 0; i < expiries.size(); ++i) {
            if (!std::isfinite(expiries[i]) || expiries[i] <= 0.0 || !std::isfinite(theta[i]) ||
                theta[i] <= 0.0) {
                return false;
            }
            if (i > 0 && expiries[i] <= expiries[i - 1]) {
                return false;
            }
            if (!forwards.empty() && (!std::isfinite(forwards[i]) || forwards[i] <= 0.0)) {
                return false;
            }
        }
        return true;
    }
};

/// Rectangular implied volatility and total variance surface grid (row-major: n_expiries x
/// n_strikes).
struct SurfaceGrid {
    std::vector<double> expiries;
    std::vector<double> forwards;
    std::vector<double> strikes;
    std::vector<double> implied_vols;
    std::vector<double> total_variances;
    double risk_free_rate{0.0};
    double dividend_yield{0.0};

    [[nodiscard]] std::size_t n_expiries() const noexcept { return expiries.size(); }

    [[nodiscard]] std::size_t n_strikes() const noexcept { return strikes.size(); }

    [[nodiscard]] double implied_vol(std::size_t t_idx, std::size_t k_idx) const {
        if (t_idx >= expiries.size() || k_idx >= strikes.size()) {
            throw std::out_of_range("SurfaceGrid::implied_vol index out of range");
        }
        return implied_vols[t_idx * strikes.size() + k_idx];
    }

    [[nodiscard]] double total_variance(std::size_t t_idx, std::size_t k_idx) const {
        if (t_idx >= expiries.size() || k_idx >= strikes.size()) {
            throw std::out_of_range("SurfaceGrid::total_variance index out of range");
        }
        return total_variances[t_idx * strikes.size() + k_idx];
    }

    void sync_variances_from_vols() {
        const std::size_t nt = expiries.size();
        const std::size_t nk = strikes.size();
        if (implied_vols.size() != nt * nk) {
            throw std::invalid_argument(
                "SurfaceGrid::sync_variances_from_vols: implied_vols size mismatch");
        }
        total_variances.resize(nt * nk);
        for (std::size_t i = 0; i < nt; ++i) {
            const double t = expiries[i];
            for (std::size_t j = 0; j < nk; ++j) {
                const double v = implied_vols[i * nk + j];
                total_variances[i * nk + j] = v * v * t;
            }
        }
    }

    [[nodiscard]] bool is_valid() const noexcept {
        const std::size_t nt = expiries.size();
        const std::size_t nk = strikes.size();
        if (nt == 0 || nk == 0 || forwards.size() != nt || implied_vols.size() != nt * nk) {
            return false;
        }
        if (!total_variances.empty() && total_variances.size() != nt * nk) {
            return false;
        }
        for (std::size_t i = 0; i < nt; ++i) {
            if (!std::isfinite(expiries[i]) || expiries[i] <= 0.0 || !std::isfinite(forwards[i]) ||
                forwards[i] <= 0.0) {
                return false;
            }
            if (i > 0 && expiries[i] <= expiries[i - 1]) {
                return false;
            }
        }
        for (std::size_t j = 0; j < nk; ++j) {
            if (!std::isfinite(strikes[j]) || strikes[j] <= 0.0) {
                return false;
            }
            if (j > 0 && strikes[j] <= strikes[j - 1]) {
                return false;
            }
        }
        for (double v : implied_vols) {
            if (!std::isfinite(v) || v <= 0.0) {
                return false;
            }
        }
        return true;
    }
};

/// Single detected static arbitrage violation on an implied variance surface.
struct ArbitrageViolation {
    std::string kind;
    std::size_t expiry_index{0};
    std::size_t strike_index{0};
    double expiry{0.0};
    double log_moneyness{0.0};
    double strike{0.0};
    double severity{0.0};
};

/// Comprehensive butterfly, calendar, variance, and Lee-wing arbitrage diagnostic report.
struct ArbitrageReport {
    bool is_arbitrage_free{true};
    bool butterfly_arbitrage_free{true};
    bool calendar_arbitrage_free{true};
    bool positive_variance{true};
    bool lee_wing_satisfied{true};
    double min_g_value{0.0};
    double min_calendar_diff{0.0};
    double min_total_variance{0.0};
    double max_wing_slope{0.0};
    std::vector<double> expiries;
    std::vector<double> log_moneyness_grid;
    std::vector<double> butterfly_g_grid;
    std::vector<double> calendar_diff_grid;
    std::vector<ArbitrageViolation> violations;
    std::size_t butterfly_violation_count{0};
    std::size_t calendar_violation_count{0};
};

/// Single-slice calibration diagnostic result.
struct CalibrationResult {
    bool converged{false};
    bool has_bid_ask{false};
    std::size_t iterations{0};
    std::size_t function_evals{0};
    double rmse{0.0};
    double weighted_rmse{0.0};
    double max_abs_error{0.0};
    double bid_ask_hit_rate{0.0};
    double objective_value{0.0};
    double grad_norm{0.0};
    double elapsed_ms{0.0};
    std::string model_name;
    std::string status_message;
    SabrParams sabr_params{};
    SviParams svi_params{};
    std::vector<double> parameters;
    std::vector<double> fitted_vols;
    std::vector<double> residuals;
};

} // namespace volsurf
