#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/market_data.hpp"
#include "volsurf/ssvi.hpp"

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("TEST FAILED: " + msg);
    }
}

void require_near(double actual, double expected, double tol, const std::string& label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        std::ostringstream oss;
        oss << label << ": actual=" << actual << ", expected=" << expected
            << ", diff=" << std::abs(actual - expected) << ", tol=" << tol;
        throw std::runtime_error(oss.str());
    }
}

void test_put_call_parity_exact_and_noisy_recovery() {
    const double spot = 4500.0;
    const double r = 0.045;
    const double q = 0.015;
    const double t = 0.75;
    const double df = std::exp(-r * t);
    const double fwd = spot * std::exp((r - q) * t);

    volsurf::RawOptionSlice raw;
    raw.expiry = t;
    raw.spot = spot;

    for (int i = 0; i < 15; ++i) {
        const double k = 3600.0 + static_cast<double>(i) * 140.0;
        const double log_k = std::log(k / fwd);
        const double iv = 0.19 - 0.22 * log_k + 0.15 * log_k * log_k;
        const double c_mid = volsurf::black_call_price(fwd, k, t, iv, df);
        const double p_mid = volsurf::black_put_price(fwd, k, t, iv, df);
        const double half_sp = 0.25 + 1.5 * std::abs(log_k);
        raw.quotes.push_back(volsurf::RawOptionQuote{
            k,
            std::max(0.05, c_mid - half_sp),
            c_mid + half_sp,
            std::max(0.05, p_mid - half_sp),
            p_mid + half_sp,
        });
    }

    const auto bootstrapped = volsurf::bootstrap_slice_from_raw_quotes(raw);
    require_near(bootstrapped.inferred_forward, fwd, 0.25, "Put-Call Parity inferred forward");
    require_near(bootstrapped.discount_factor, df, 1e-4, "Put-Call Parity discount factor");
    require_near(bootstrapped.implied_carry_rate, r - q, 1e-4,
                 "Put-Call Parity carry rate (r - q)");
    require(bootstrapped.parity_r_squared > 0.99999, "Put-Call Parity R^2 near 1.0");
    require(bootstrapped.smile.is_valid(), "Bootstrapped SmileSlice must be valid");
    require(bootstrapped.smile.has_bid_ask(), "Bootstrapped SmileSlice must preserve bid/ask IVs");
    require(bootstrapped.smile.size() == 15, "All 15 OTM strikes must invert cleanly");

    // Verify OTM inverted implied vols match true smile tightly
    for (std::size_t i = 0; i < bootstrapped.smile.size(); ++i) {
        const double k = bootstrapped.smile.strikes[i];
        const double log_k = std::log(k / fwd);
        const double true_iv = 0.19 - 0.22 * log_k + 0.15 * log_k * log_k;
        require_near(bootstrapped.smile.market_vols[i], true_iv, 1e-3, "Bootstrapped OTM mid IV");
        require(bootstrapped.smile.bid_vols[i] <= bootstrapped.smile.market_vols[i] &&
                    bootstrapped.smile.market_vols[i] <= bootstrapped.smile.ask_vols[i],
                "Bid <= Mid <= Ask ordering");
    }
}

void test_degenerate_raw_chain_rejection() {
    // 1. Fewer than 3 valid two-sided quotes must throw
    volsurf::RawOptionSlice too_few{
        0.5, 100.0, {{95.0, 7.0, 7.5, 2.0, 2.5}, {105.0, 2.0, 2.5, 6.5, 7.0}}};
    bool threw = false;
    try {
        (void)volsurf::bootstrap_slice_from_raw_quotes(too_few);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "Fewer than 3 two-sided parity pairs must throw std::invalid_argument");

    // 2. Inverted discount factor (beta >= 0 -> D(T) <= 0) must throw
    volsurf::RawOptionSlice bad_df;
    bad_df.expiry = 1.0;
    bad_df.spot = 100.0;
    // C - P increasing with K (violates no-arbitrage D(T) > 0)
    bad_df.quotes = {
        {90.0, 2.0, 2.5, 10.0, 10.5},
        {100.0, 5.0, 5.5, 5.0, 5.5},
        {110.0, 10.0, 10.5, 2.0, 2.5},
    };
    threw = false;
    try {
        (void)volsurf::bootstrap_slice_from_raw_quotes(bad_df);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "Negative inferred discount factor must throw std::invalid_argument");
}

void test_sample_spx_csv_ingestion_and_calibration() {
    const std::string csv_path = std::string(VOLSURF_SOURCE_DIR) + "/data/spx_sample_chain.csv";
    const auto raw_slices = volsurf::load_raw_chain_csv(csv_path);
    require(raw_slices.size() == 6, "Sample SPX CSV must contain 6 expiries");

    const auto parity_slices = volsurf::bootstrap_surface_from_raw_chain(raw_slices);
    require(parity_slices.size() == 6, "Bootstrapped 6 expiries");

    std::vector<volsurf::SmileSlice> smiles;
    for (const auto& p : parity_slices) {
        require(p.parity_r_squared > 0.9999, "Sample SPX parity R^2 > 0.9999");
        require_near(p.implied_carry_rate, 0.030, 0.002, "Sample SPX implied carry rate");
        smiles.push_back(p.smile);
    }

    volsurf::SsviCalibrationConfig cfg;
    cfg.weighting = volsurf::WeightingScheme::InverseSpreadWeighted;
    const auto cal = volsurf::calibrate_ssvi_surface(smiles, cfg);
    require(cal.arbitrage_free, "Calibrated SPX CSV SSVI surface must be arbitrage-free");
    if (cal.total_rmse >= 2e-3) {
        std::ostringstream oss;
        oss << "Calibrated SPX CSV RMSE too high: total_rmse_bps=" << (cal.total_rmse * 1e4)
            << ", weighted_rmse_bps=" << (cal.weighted_rmse * 1e4)
            << ", ba_hit=" << cal.bid_ask_hit_rate << ", slice_rmses=[";
        for (const auto& sr : cal.slice_results) {
            oss << (sr.rmse * 1e4) << " ";
        }
        oss << "]";
        throw std::runtime_error(oss.str());
    }
    require(cal.bid_ask_hit_rate > 0.75, "Calibrated SPX CSV bid-ask hit rate > 75%");
}

} // namespace

int main() {
    try {
        test_put_call_parity_exact_and_noisy_recovery();
        test_degenerate_raw_chain_rejection();
        test_sample_spx_csv_ingestion_and_calibration();
        std::cout << "All raw option chain Put-Call Parity tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
