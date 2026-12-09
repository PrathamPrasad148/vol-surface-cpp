#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/greeks.hpp"
#include "volsurf/market_data.hpp"
#include "volsurf/mc_pricer.hpp"
#include "volsurf/pde_pricer.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<double> linspace(double a, double b, std::size_t n) {
    std::vector<double> out(n);
    const double h = (b - a) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a + static_cast<double>(i) * h;
    }
    return out;
}

double percentile_ms(std::vector<double> samples_ms, double pct) {
    if (samples_ms.empty()) {
        return 0.0;
    }
    std::sort(samples_ms.begin(), samples_ms.end());
    const std::size_t idx =
        std::min(samples_ms.size() - 1,
                 static_cast<std::size_t>(pct * static_cast<double>(samples_ms.size() - 1)));
    return samples_ms[idx];
}

void bench_analytic_kernels(std::size_t iters) {
    const volsurf::SabrParams sabr{1.85, 0.5, -0.42, 0.50, 0.0};
    const volsurf::SviParams svi{0.035, 0.12, -0.45, 0.01, 0.14};
    const std::vector<double> strikes = linspace(75.0, 130.0, 21);
    std::vector<double> ks(strikes.size());
    for (std::size_t i = 0; i < strikes.size(); ++i) {
        ks[i] = std::log(strikes[i] / 100.0);
    }

    volatile double sink = 0.0;

    // 1. SABR Hagan implied vol
    {
        const auto t0 = Clock::now();
        double acc = 0.0;
        for (std::size_t r = 0; r < iters; ++r) {
            for (double k : strikes) {
                acc += volsurf::sabr_implied_vol(k, 100.0, 1.0, sabr);
            }
        }
        const auto t1 = Clock::now();
        sink = acc;
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double evals = static_cast<double>(iters * strikes.size());
        std::cout << std::left << std::setw(42) << "SABR Hagan implied vol" << std::right
                  << std::setw(12) << std::fixed << std::setprecision(2) << (evals / sec / 1e6)
                  << " M evals/s  (" << std::setprecision(1) << (sec * 1e9 / evals)
                  << " ns/eval)\n";
    }

    // 2. SABR Hagan implied vol + Dual<4> Jacobian
    {
        const auto t0 = Clock::now();
        double acc = 0.0;
        for (std::size_t r = 0; r < iters; ++r) {
            for (double k : strikes) {
                const auto j = volsurf::sabr_implied_vol_with_jacobian(k, 100.0, 1.0, sabr);
                acc += j.vol + j.d_alpha + j.d_rho + j.d_nu;
            }
        }
        const auto t1 = Clock::now();
        sink = acc;
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double evals = static_cast<double>(iters * strikes.size());
        std::cout << std::left << std::setw(42) << "SABR Dual<4> vol + Jacobian" << std::right
                  << std::setw(12) << std::fixed << std::setprecision(2) << (evals / sec / 1e6)
                  << " M evals/s  (" << std::setprecision(1) << (sec * 1e9 / evals)
                  << " ns/eval)\n";
    }

    // 3. SVI eval + analytic derivatives + butterfly g(k)
    {
        const auto t0 = Clock::now();
        double acc = 0.0;
        for (std::size_t r = 0; r < iters; ++r) {
            for (double k : ks) {
                const auto d = volsurf::svi_eval_with_derivatives(k, svi);
                acc += d.w + volsurf::total_variance_butterfly_g(k, d.w, d.dw_dk, d.d2w_dk2);
            }
        }
        const auto t1 = Clock::now();
        sink = acc;
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double evals = static_cast<double>(iters * ks.size());
        std::cout << std::left << std::setw(42) << "SVI derivs + butterfly g(k)" << std::right
                  << std::setw(12) << std::fixed << std::setprecision(2) << (evals / sec / 1e6)
                  << " M evals/s  (" << std::setprecision(1) << (sec * 1e9 / evals)
                  << " ns/eval)\n";
    }
    (void)sink;
}

void bench_slice_and_surface_calibration(std::size_t slice_reps, std::size_t surf_reps) {
    const std::vector<double> strikes = linspace(75.0, 130.0, 21);
    const double forward = 100.0;
    const double expiry = 1.0;

    // Build SABR single slice
    const volsurf::SabrParams true_sabr{1.90, 0.5, -0.45, 0.52, 0.0};
    volsurf::SmileSlice sabr_slice;
    sabr_slice.expiry = expiry;
    sabr_slice.forward = forward;
    sabr_slice.strikes = strikes;
    sabr_slice.market_vols = volsurf::sabr_implied_vols(strikes, forward, expiry, true_sabr);

    // Build SVI single slice
    const volsurf::SviParams true_svi{0.036, 0.11, -0.45, 0.01, 0.14};
    volsurf::SmileSlice svi_slice;
    svi_slice.expiry = expiry;
    svi_slice.forward = forward;
    svi_slice.strikes = strikes;
    svi_slice.market_vols = volsurf::svi_implied_vols(strikes, forward, expiry, true_svi);

    auto run_bench = [&](const std::string& name, std::size_t reps, auto&& fn) {
        std::vector<double> times_ms;
        times_ms.reserve(reps);
        double rmse_acc = 0.0;
        for (std::size_t i = 0; i < reps; ++i) {
            const auto t0 = Clock::now();
            rmse_acc += fn();
            const auto t1 = Clock::now();
            times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double mean_ms =
            std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / static_cast<double>(reps);
        const double p95 = percentile_ms(times_ms, 0.95);
        std::cout << std::left << std::setw(42) << name << std::right << std::setw(9) << std::fixed
                  << std::setprecision(3) << mean_ms << " ms mean, " << std::setw(8) << p95
                  << " ms p95  (avg rmse=" << std::setprecision(6)
                  << (rmse_acc / static_cast<double>(reps)) << ")\n";
    };

    volsurf::SabrCalibrationConfig sabr_lm;
    sabr_lm.optimizer = volsurf::OptimizerType::LevenbergMarquardt;
    run_bench("SABR slice (21 strikes, LM)", slice_reps,
              [&]() { return volsurf::calibrate_sabr_slice(sabr_slice, sabr_lm).rmse; });

    volsurf::SabrCalibrationConfig sabr_lbfgs;
    sabr_lbfgs.optimizer = volsurf::OptimizerType::LbfgsB;
    run_bench("SABR slice (21 strikes, L-BFGS-B)", slice_reps,
              [&]() { return volsurf::calibrate_sabr_slice(sabr_slice, sabr_lbfgs).rmse; });

    volsurf::SviCalibrationConfig svi_lm;
    svi_lm.optimizer = volsurf::OptimizerType::LevenbergMarquardt;
    run_bench("SVI slice (21 strikes, LM)", slice_reps,
              [&]() { return volsurf::calibrate_svi_slice(svi_slice, svi_lm).rmse; });

    volsurf::SviCalibrationConfig svi_lbfgs;
    svi_lbfgs.optimizer = volsurf::OptimizerType::LbfgsB;
    run_bench("SVI slice (21 strikes, L-BFGS-B)", slice_reps,
              [&]() { return volsurf::calibrate_svi_slice(svi_slice, svi_lbfgs).rmse; });

    // 8-tenor x 21-strike SVI surface + Dupire extraction (clean & calendar stress)
    const std::vector<double> expiries{0.08, 0.17, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00};
    std::vector<volsurf::SmileSlice> clean_surface;
    std::vector<volsurf::SmileSlice> stress_surface;
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        const double t = expiries[i];
        const double fwd = 100.0 * std::exp(0.03 * t);
        const volsurf::SviParams sp{0.032 * t + 0.002, 0.06 + 0.05 * std::sqrt(t), -0.45, 0.01,
                                    0.12 + 0.02 * t};
        volsurf::SmileSlice s;
        s.expiry = t;
        s.forward = fwd;
        s.strikes = strikes;
        s.market_vols = volsurf::svi_implied_vols(strikes, fwd, t, sp);
        clean_surface.push_back(s);
        if (i == 0) {
            for (double& v : s.market_vols) {
                v *= 1.85; // Inject severe calendar crossing on short end
            }
        }
        stress_surface.push_back(std::move(s));
    }

    const std::vector<double> eval_strikes = linspace(75.0, 130.0, 41);

    run_bench("8x21 Clean SVI + Arb + Dupire", surf_reps, [&]() {
        const auto res = volsurf::calibrate_svi_surface(clean_surface);
        const auto dup = volsurf::extract_dupire_from_svi(res.expiries, res.forwards,
                                                          res.svi_slices, eval_strikes);
        return res.total_rmse + static_cast<double>(dup.invalid_points);
    });

    run_bench("8x21 Stress SVI Repair + Dupire", surf_reps, [&]() {
        const auto res = volsurf::calibrate_svi_surface(stress_surface);
        const auto dup = volsurf::extract_dupire_from_svi(res.expiries, res.forwards,
                                                          res.svi_slices, eval_strikes);
        return res.total_rmse + static_cast<double>(dup.invalid_points);
    });

    // Global SSVI surface calibration + arbitrage check + Dupire extraction
    volsurf::SsviParams true_ssvi;
    true_ssvi.rho = -0.50;
    true_ssvi.eta = 0.88;
    true_ssvi.gamma = 0.40;
    true_ssvi.expiries = expiries;
    std::vector<volsurf::SmileSlice> ssvi_surface;
    for (double t : expiries) {
        const double fwd = 100.0 * std::exp(0.03 * t);
        const double th = 0.036 * t + 0.001;
        true_ssvi.forwards.push_back(fwd);
        true_ssvi.theta.push_back(th);
        volsurf::SmileSlice s;
        s.expiry = t;
        s.forward = fwd;
        s.strikes = strikes;
        s.market_vols = volsurf::ssvi_implied_vols(strikes, fwd, t, th, true_ssvi.rho,
                                                   true_ssvi.eta, true_ssvi.gamma);
        ssvi_surface.push_back(std::move(s));
    }

    run_bench("8x21 Global SSVI + Arb + Dupire", surf_reps, [&]() {
        const auto res = volsurf::calibrate_ssvi_surface(ssvi_surface);
        const auto dup = volsurf::extract_dupire_from_ssvi(res.ssvi_params, eval_strikes);
        return res.total_rmse + static_cast<double>(dup.invalid_points);
    });

    // Smile-adjusted Bartlett SABR Greeks strip (21 strikes)
    run_bench("SABR Bartlett Greeks strip (21 strikes)", slice_reps, [&]() {
        const auto strip = volsurf::compute_sabr_smile_greeks_strip(
            forward, strikes, expiry, true_sabr, volsurf::OptionType::Call, 0.97);
        return strip.front().bartlett_delta;
    });

    // Closed-loop Crank-Nicolson Dupire Forward PDE round-trip (8 expiries x 15 strikes)
    const auto ssvi_cal = volsurf::calibrate_ssvi_surface(ssvi_surface);
    const auto ssvi_dup = volsurf::extract_dupire_from_ssvi(ssvi_cal.ssvi_params, eval_strikes);
    const std::vector<double> pde_eval_strikes = linspace(80.0, 125.0, 15);
    volsurf::PdePricerConfig pde_cfg;
    pde_cfg.n_space = 301;
    pde_cfg.time_steps_per_year = 120;
    run_bench("Crank-Nicolson Dupire PDE (8x15 RT)", surf_reps, [&]() {
        const auto rt =
            volsurf::validate_dupire_roundtrip(ssvi_cal, ssvi_dup, pde_eval_strikes, pde_cfg);
        return rt.rmse_bps;
    });

    // Put-Call Parity bootstrapping on a 6x21 raw Call/Put bid-ask option chain
    std::vector<volsurf::RawOptionSlice> raw_chain;
    const std::vector<double> parity_expiries{0.08, 0.25, 0.50, 1.00, 1.50, 2.00};
    for (double t : parity_expiries) {
        volsurf::RawOptionSlice rs;
        rs.expiry = t;
        rs.spot = 100.0;
        const double df_t = std::exp(-0.045 * t);
        const double f_t = 100.0 * std::exp((0.045 - 0.015) * t);
        for (double k : strikes) {
            const double vol =
                volsurf::ssvi_implied_vol(std::log(k / f_t), 0.036 * t + 0.001, t, true_ssvi.rho,
                                          true_ssvi.eta, true_ssvi.gamma);
            const double c_mid = volsurf::black_call_price(f_t, k, t, vol, df_t);
            const double p_mid = volsurf::black_put_price(f_t, k, t, vol, df_t);
            const double hs = 0.05 + 0.002 * std::abs(k - f_t);
            rs.quotes.push_back(volsurf::RawOptionQuote{k, std::max(0.0, c_mid - hs), c_mid + hs,
                                                        std::max(0.0, p_mid - hs), p_mid + hs});
        }
        raw_chain.push_back(std::move(rs));
    }
    run_bench("Put-Call Parity bootstrap (6x21 chain)", slice_reps, [&]() {
        const auto boot = volsurf::bootstrap_surface_from_raw_chain(raw_chain);
        return boot.back().parity_rmse;
    });

    // Dupire Local-Vol Monte Carlo exotic pricing (50,000 antithetic paths x 100 steps)
    volsurf::ExoticOptionSpec mc_spec;
    mc_spec.type = volsurf::ExoticPayoffType::DownAndOutCall;
    mc_spec.spot = 100.0;
    mc_spec.strike = 100.0;
    mc_spec.barrier = 85.0;
    mc_spec.expiry = 1.0;
    mc_spec.risk_free_rate = 0.045;
    mc_spec.dividend_yield = 0.015;
    volsurf::McPricerConfig mc_cfg;
    mc_cfg.n_paths = 50000;
    mc_cfg.steps_per_year = 100;
    mc_cfg.seed = 42;
    run_bench("Dupire MC Exotic (50k paths x 100 steps)", surf_reps, [&]() {
        const auto mc_res = volsurf::price_exotic_mc(ssvi_cal, ssvi_dup, mc_spec, mc_cfg);
        return mc_res.dupire_price;
    });
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = (argc > 1 && std::string(argv[1]) == "--quick");
    const std::size_t kernel_iters = quick ? 20000 : 200000;
    const std::size_t slice_reps = quick ? 10 : 50;
    const std::size_t surf_reps = quick ? 3 : 15;

    std::cout << "=== vol-surface-cpp Benchmark Suite (" << (quick ? "quick" : "full")
              << ") ===\n\n";
    std::cout << "[1] Analytic Kernel Throughput\n";
    bench_analytic_kernels(kernel_iters);
    std::cout << "\n[2] Optimization, Calibration & Dupire Pipelines\n";
    bench_slice_and_surface_calibration(slice_reps, surf_reps);
    return 0;
}
