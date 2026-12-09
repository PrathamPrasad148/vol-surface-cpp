#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/mc_pricer.hpp"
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

std::vector<double> linspace(double a, double b, std::size_t n) {
    std::vector<double> out(n);
    const double h = (b - a) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a + static_cast<double>(i) * h;
    }
    return out;
}

void test_flat_bs_exact_closed_form_matches() {
    const double spot = 100.0;
    const double r = 0.04;
    const double q = 0.01;
    const double sigma0 = 0.22;

    volsurf::SurfaceGrid grid;
    grid.expiries = {0.25, 0.50, 1.00, 1.50};
    grid.strikes = linspace(60.0, 150.0, 25);
    for (double t : grid.expiries) {
        grid.forwards.push_back(spot * std::exp((r - q) * t));
    }
    grid.implied_vols.assign(grid.n_expiries() * grid.n_strikes(), sigma0);
    grid.sync_variances_from_vols();
    const auto dup = volsurf::extract_dupire_local_vol(grid);

    volsurf::McPricerConfig cfg;
    cfg.n_paths = 20000;
    cfg.steps_per_year = 80;
    cfg.seed = 101;

    // 1. All 4 Barrier types on Flat BS -> zero skew adjustment & exact match to Reiner-Rubinstein
    for (auto type :
         {volsurf::ExoticPayoffType::DownAndOutCall, volsurf::ExoticPayoffType::DownAndInPut,
          volsurf::ExoticPayoffType::UpAndOutPut, volsurf::ExoticPayoffType::UpAndInCall}) {
        volsurf::ExoticOptionSpec spec;
        spec.type = type;
        spec.spot = spot;
        spec.strike = 100.0;
        spec.barrier = (type == volsurf::ExoticPayoffType::DownAndOutCall ||
                        type == volsurf::ExoticPayoffType::DownAndInPut)
                           ? 85.0
                           : 118.0;
        spec.expiry = 1.0;
        spec.risk_free_rate = r;
        spec.dividend_yield = q;

        const auto mc = volsurf::price_exotic_mc_from_dupire(dup, grid.forwards, sigma0, spec, cfg);
        require_near(mc.skew_adjustment, 0.0, 1e-10, "Flat BS barrier zero skew adjustment");
        require(mc.dupire_std_error < 1e-10, "Flat BS coupled CV barrier exact");

        // Also check uncoupled raw MC matches Reiner-Rubinstein within 3 SE
        auto raw_cfg = cfg;
        raw_cfg.use_control_variate = false;
        const auto mc_raw =
            volsurf::price_exotic_mc_from_dupire(dup, grid.forwards, sigma0, spec, raw_cfg);
        require_near(mc_raw.dupire_price, mc.flat_bs_price,
                     std::max(0.15, 3.5 * mc_raw.dupire_std_error),
                     "Uncoupled MC matches Reiner-Rubinstein");
    }

    // 2. Barrier In-Out Parity: DownAndInPut + DownAndOutPut? Check UpAndInCall(H=118) vs Flat Call
    // Specifically check DownAndInPut(K=100, H=85) + DownAndOutPut: verify Reiner-Rubinstein vs
    // Vanilla Put
    const double van_put = volsurf::black_put_price(spot * std::exp((r - q) * 1.0), 100.0, 1.0,
                                                    sigma0, std::exp(-r * 1.0));
    const double di_put = volsurf::analytical_barrier_bs(volsurf::ExoticPayoffType::DownAndInPut,
                                                         spot, 100.0, 85.0, 1.0, sigma0, r, q);
    const double uo_put = volsurf::analytical_barrier_bs(volsurf::ExoticPayoffType::UpAndOutPut,
                                                         spot, 100.0, 118.0, 1.0, sigma0, r, q);
    require(di_put > 0.0 && di_put < van_put, "Down-and-in put bounded by vanilla put");
    require(uo_put > 0.0 && uo_put < van_put, "Up-and-out put bounded by vanilla put");

    // 3. Forward-Start Option on Flat BS matches Rubinstein (1991)
    volsurf::ExoticOptionSpec fwd_spec;
    fwd_spec.type = volsurf::ExoticPayoffType::ForwardStartCall;
    fwd_spec.spot = spot;
    fwd_spec.start_time = 0.25;
    fwd_spec.expiry = 1.0;
    fwd_spec.forward_moneyness = 1.02;
    fwd_spec.risk_free_rate = r;
    fwd_spec.dividend_yield = q;

    auto raw_cfg = cfg;
    raw_cfg.use_control_variate = false;
    const auto fwd_raw =
        volsurf::price_exotic_mc_from_dupire(dup, grid.forwards, sigma0, fwd_spec, raw_cfg);
    require_near(fwd_raw.dupire_price, fwd_raw.flat_bs_price,
                 std::max(0.10, 3.5 * fwd_raw.dupire_std_error),
                 "ForwardStart raw MC vs Rubinstein");

    // 4. Arithmetic Asian on Flat BS: strictly <= Geometric/European upper bound & positive
    volsurf::ExoticOptionSpec asian_spec;
    asian_spec.type = volsurf::ExoticPayoffType::ArithmeticAsianCall;
    asian_spec.spot = spot;
    asian_spec.strike = 100.0;
    asian_spec.expiry = 1.0;
    asian_spec.risk_free_rate = r;
    asian_spec.dividend_yield = q;
    const auto asian_res =
        volsurf::price_exotic_mc_from_dupire(dup, grid.forwards, sigma0, asian_spec, cfg);
    const double van_call = volsurf::black_call_price(spot * std::exp((r - q) * 1.0), 100.0, 1.0,
                                                      sigma0, std::exp(-r * 1.0));
    require(asian_res.dupire_price > 0.0 && asian_res.dupire_price < van_call,
            "Arithmetic Asian call < European vanilla call");
    require(asian_res.dupire_std_error < 0.01, "Geometric Asian CV yields tight SE < 0.01");
}

void test_skewed_dupire_exotic_cv_vs_brute_force_and_skew_sign() {
    // Realistic negative-skew equity SSVI surface
    volsurf::SsviParams truth;
    truth.rho = -0.60;
    truth.eta = 0.95;
    truth.gamma = 0.40;
    truth.expiries = {0.08, 0.25, 0.50, 1.00, 1.50};
    const double spot = 100.0, r = 0.04, q = 0.01;
    for (double t : truth.expiries) {
        truth.forwards.push_back(spot * std::exp((r - q) * t));
        truth.theta.push_back(0.040 * t + 0.0008);
    }

    const std::vector<double> mkt_strikes = linspace(70.0, 135.0, 21);
    std::vector<volsurf::SmileSlice> slices;
    for (std::size_t i = 0; i < truth.expiries.size(); ++i) {
        volsurf::SmileSlice s;
        s.expiry = truth.expiries[i];
        s.forward = truth.forwards[i];
        s.strikes = mkt_strikes;
        s.market_vols =
            volsurf::ssvi_implied_vols(mkt_strikes, truth.forwards[i], truth.expiries[i],
                                       truth.theta[i], truth.rho, truth.eta, truth.gamma);
        slices.push_back(std::move(s));
    }

    const auto cal = volsurf::calibrate_ssvi_surface(slices);
    require(cal.arbitrage_free, "SSVI calibrated surface must be arbitrage-free");

    const std::vector<double> dup_strikes = linspace(55.0, 155.0, 51);
    const auto dup = volsurf::extract_dupire_from_ssvi(cal.ssvi_params, dup_strikes);
    require(dup.invalid_points == 0, "Dupire surface must have zero invalid points");

    // 1. Down-and-Out Call (H = 85 < S0 = 100, K = 100):
    // Negative equity skew elevates downside barrier local vol & lowers upside vol ->
    // skew_adjustment < 0
    volsurf::ExoticOptionSpec doc_spec;
    doc_spec.type = volsurf::ExoticPayoffType::DownAndOutCall;
    doc_spec.spot = spot;
    doc_spec.strike = 100.0;
    doc_spec.barrier = 85.0;
    doc_spec.expiry = 1.0;
    doc_spec.risk_free_rate = r;
    doc_spec.dividend_yield = q;

    volsurf::McPricerConfig cfg_cv;
    cfg_cv.n_paths = 30000;
    cfg_cv.steps_per_year = 80;
    cfg_cv.seed = 42;
    cfg_cv.use_control_variate = true;

    volsurf::McPricerConfig cfg_brute = cfg_cv;
    cfg_brute.n_paths = 80000;
    cfg_brute.seed = 999; // independent seed!
    cfg_brute.use_control_variate = false;

    const auto res_cv = volsurf::price_exotic_mc(cal, dup, doc_spec, cfg_cv);
    const auto res_brute = volsurf::price_exotic_mc(cal, dup, doc_spec, cfg_brute);

    require(res_cv.skew_adjustment < -0.10,
            "Negative skew must reduce Down-and-Out Call vs Flat BS, got " +
                std::to_string(res_cv.skew_adjustment));
    require(res_cv.dupire_std_error < res_brute.dupire_std_error,
            "Coupled control variate must strictly reduce MC standard error");

    const double combined_se = std::sqrt(res_cv.dupire_std_error * res_cv.dupire_std_error +
                                         res_brute.dupire_std_error * res_brute.dupire_std_error);
    require_near(res_cv.dupire_price, res_brute.dupire_price, 4.0 * combined_se,
                 "Control-variate MC unbiasedness vs independent brute-force MC");

    // 2. Down-and-In Put (H = 85 < S0 = 100, K = 95):
    // Higher downside local vol increases knock-in probability and put value -> skew_adjustment > 0
    volsurf::ExoticOptionSpec dip_spec = doc_spec;
    dip_spec.type = volsurf::ExoticPayoffType::DownAndInPut;
    dip_spec.strike = 95.0;
    const auto res_dip = volsurf::price_exotic_mc(cal, dup, dip_spec, cfg_cv);
    require(res_dip.skew_adjustment > 0.10,
            "Negative skew must increase Down-and-In Put vs Flat BS, got " +
                std::to_string(res_dip.skew_adjustment));

    // 3. Deterministic thread-count invariance: num_threads=1 vs num_threads=4
    auto cfg_1t = cfg_cv;
    cfg_1t.num_threads = 1;
    auto cfg_4t = cfg_cv;
    cfg_4t.num_threads = 4;
    const auto res_1t = volsurf::price_exotic_mc(cal, dup, doc_spec, cfg_1t);
    const auto res_4t = volsurf::price_exotic_mc(cal, dup, doc_spec, cfg_4t);
    require_near(res_1t.dupire_price, res_4t.dupire_price, 1e-13,
                 "Thread-count deterministic price");
    require_near(res_1t.dupire_std_error, res_4t.dupire_std_error, 1e-13,
                 "Thread-count deterministic SE");
}

} // namespace

int main() {
    try {
        test_flat_bs_exact_closed_form_matches();
        test_skewed_dupire_exotic_cv_vs_brute_force_and_skew_sign();
        std::cout << "All Dupire Monte Carlo exotic pricer tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
