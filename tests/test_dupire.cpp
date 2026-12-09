#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/svi.hpp"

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

void test_black_pricing_and_implied_vol_roundtrip() {
    const double f = 105.0, k = 95.0, t = 1.25, sigma = 0.273, df = 0.96;
    const double c = volsurf::black_call_price(f, k, t, sigma, df);
    const double p = volsurf::black_put_price(f, k, t, sigma, df);
    // Put-call parity: C - P = df * (F - K)
    require_near(c - p, df * (f - k), 1e-12, "Black put-call parity");

    const double iv_c = volsurf::black_implied_vol(c, f, k, t, volsurf::OptionType::Call, df);
    const double iv_p = volsurf::black_implied_vol(p, f, k, t, volsurf::OptionType::Put, df);
    require_near(iv_c, sigma, 1e-11, "Black call implied vol round-trip");
    require_near(iv_p, sigma, 1e-11, "Black put implied vol round-trip");
}

void test_dupire_flat_black_scholes_exact() {
    // Under constant volatility sigma_0 and non-zero carry r - q,
    // Dupire local volatility must equal sigma_0 identically across all (T, K).
    const double s0 = 100.0;
    const double r = 0.04;
    const double q = 0.015;
    const double sigma0 = 0.24;

    volsurf::SurfaceGrid grid;
    grid.expiries = {0.25, 0.50, 1.00, 1.50, 2.00};
    grid.strikes = linspace(65.0, 145.0, 25);
    grid.risk_free_rate = r;
    grid.dividend_yield = q;
    for (double t : grid.expiries) {
        grid.forwards.push_back(s0 * std::exp((r - q) * t));
    }
    grid.implied_vols.assign(grid.n_expiries() * grid.n_strikes(), sigma0);
    grid.sync_variances_from_vols();

    const auto dupire = volsurf::extract_dupire_local_vol(grid);
    require(dupire.invalid_points == 0,
            "Flat Black-Scholes surface must have zero invalid Dupire points");
    for (std::size_t i = 0; i < dupire.n_expiries(); ++i) {
        for (std::size_t j = 0; j < dupire.n_strikes(); ++j) {
            const std::size_t idx = i * dupire.n_strikes() + j;
            require(dupire.valid_mask[idx] == 1, "Flat BS valid mask");
            require_near(dupire.local_vols[idx], sigma0, 1e-10, "Flat BS Dupire == sigma0");
            require(dupire.risk_neutral_density[idx] > 0.0, "Flat BS density positive");
        }
    }
}

void test_svi_density_moments_and_dupire_consistency() {
    const std::vector<double> expiries{0.25, 0.50, 1.00, 1.50};
    const std::vector<double> forwards{100.5, 101.0, 102.0, 103.0};
    const std::vector<volsurf::SviParams> slices{
        {0.008, 0.06, -0.45, 0.00, 0.12},
        {0.018, 0.09, -0.42, 0.01, 0.14},
        {0.042, 0.12, -0.40, 0.02, 0.16},
        {0.068, 0.14, -0.38, 0.02, 0.18},
    };

    for (std::size_t i = 0; i < expiries.size(); ++i) {
        const auto diag = volsurf::compute_svi_density_diagnostics(slices[i], forwards[i],
                                                                   expiries[i], -3.0, 3.0, 601);
        require(diag.non_negative, "SVI risk-neutral density must be non-negative");
        require_near(diag.integral, 1.0, 1e-3, "Risk-neutral density integrates to 1");
        require_near(diag.mean_strike, forwards[i], 0.25,
                     "Risk-neutral density expectation matches forward");
    }

    // Compare analytic SVI Dupire vs discrete grid cubic-spline Dupire
    const std::vector<double> strikes = linspace(70.0, 140.0, 31);
    const auto dup_svi = volsurf::extract_dupire_from_svi(expiries, forwards, slices, strikes);
    require(dup_svi.invalid_points == 0, "Arbitrage-free SVI Dupire must have zero invalid points");

    volsurf::SurfaceGrid grid;
    grid.expiries = expiries;
    grid.forwards = forwards;
    grid.strikes = strikes;
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        const auto vols = volsurf::svi_implied_vols(strikes, forwards[i], expiries[i], slices[i]);
        grid.implied_vols.insert(grid.implied_vols.end(), vols.begin(), vols.end());
    }
    grid.sync_variances_from_vols();

    const auto dup_grid = volsurf::extract_dupire_local_vol(grid);
    require(dup_grid.invalid_points == 0,
            "Smooth SVI SurfaceGrid Dupire must have zero invalid points");

    // Interior points (away from cubic spline natural boundary conditions) should agree closely
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        for (std::size_t j = 3; j + 3 < strikes.size(); ++j) {
            const std::size_t idx = i * strikes.size() + j;
            require_near(dup_grid.local_vols[idx], dup_svi.local_vols[idx], 3e-3,
                         "Grid vs analytic SVI Dupire");
        }
    }
}

void test_sabr_and_svi_calibration_roundtrip_and_calendar_repair() {
    // 1. SABR slice round-trip (both LM and L-BFGS-B)
    const double forward = 100.0;
    const double expiry = 1.0;
    const volsurf::SabrParams true_sabr{1.90, 0.5, -0.45, 0.52, 0.0};
    const std::vector<double> strikes = linspace(75.0, 130.0, 17);

    volsurf::SmileSlice sabr_slice;
    sabr_slice.expiry = expiry;
    sabr_slice.forward = forward;
    sabr_slice.strikes = strikes;
    sabr_slice.market_vols = volsurf::sabr_implied_vols(strikes, forward, expiry, true_sabr);

    volsurf::SabrCalibrationConfig sabr_cfg_lm;
    sabr_cfg_lm.beta = 0.5;
    sabr_cfg_lm.optimizer = volsurf::OptimizerType::LevenbergMarquardt;
    const auto res_sabr_lm = volsurf::calibrate_sabr_slice(sabr_slice, sabr_cfg_lm);
    require(res_sabr_lm.converged, "SABR LM calibration must converge");
    require(res_sabr_lm.rmse < 1e-6, "SABR LM round-trip RMSE < 1e-6");
    require_near(res_sabr_lm.sabr_params.alpha, true_sabr.alpha, 1e-4, "SABR alpha");
    require_near(res_sabr_lm.sabr_params.rho, true_sabr.rho, 1e-4, "SABR rho");
    require_near(res_sabr_lm.sabr_params.nu, true_sabr.nu, 1e-4, "SABR nu");

    volsurf::SabrCalibrationConfig sabr_cfg_lbfgs = sabr_cfg_lm;
    sabr_cfg_lbfgs.optimizer = volsurf::OptimizerType::LbfgsB;
    const auto res_sabr_lbfgs = volsurf::calibrate_sabr_slice(sabr_slice, sabr_cfg_lbfgs);
    require(res_sabr_lbfgs.rmse < 1e-5, "SABR L-BFGS-B round-trip RMSE < 1e-5");

    // 2. Multi-expiry SVI calibration with injected calendar inversion -> automatic arbitrage
    // repair
    const std::vector<double> expiries{0.25, 0.50, 1.00, 2.00};
    const std::vector<double> forwards{100.0, 100.5, 101.0, 102.0};
    const std::vector<volsurf::SviParams> raw_stress{
        {0.025, 0.08, -0.45, 0.0, 0.12}, // artificially higher variance than T=0.50!
        {0.018, 0.07, -0.42, 0.0, 0.14},
        {0.044, 0.12, -0.40, 0.0, 0.16},
        {0.088, 0.16, -0.35, 0.0, 0.18},
    };

    std::vector<volsurf::SmileSlice> market_slices;
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        volsurf::SmileSlice s;
        s.expiry = expiries[i];
        s.forward = forwards[i];
        s.strikes = linspace(75.0, 130.0, 19);
        s.market_vols =
            volsurf::svi_implied_vols(s.strikes, forwards[i], expiries[i], raw_stress[i]);
        market_slices.push_back(std::move(s));
    }

    volsurf::SviCalibrationConfig cfg_raw;
    cfg_raw.enforce_calendar_arbitrage = false;
    cfg_raw.enforce_butterfly_arbitrage = false;
    const auto surf_raw = volsurf::calibrate_svi_surface(market_slices, cfg_raw);
    require(!surf_raw.arbitrage_free, "Unrepaired crossed surface must report arbitrage");
    require(!surf_raw.arbitrage_report.calendar_arbitrage_free,
            "Unrepaired crossed surface must fail calendar check");

    volsurf::SviCalibrationConfig cfg_repaired;
    cfg_repaired.enforce_calendar_arbitrage = true;
    cfg_repaired.enforce_butterfly_arbitrage = true;
    const auto surf_repaired = volsurf::calibrate_svi_surface(market_slices, cfg_repaired);
    require(surf_repaired.arbitrage_free, "Repaired SVI surface must be static arbitrage-free");
    require(surf_repaired.arbitrage_report.calendar_arbitrage_free,
            "Repaired calendar check must pass");
    require(surf_repaired.arbitrage_report.butterfly_arbitrage_free,
            "Repaired butterfly check must pass");

    // Extract Dupire local vol from the repaired SVI surface -> must have zero invalid points
    const auto repaired_dupire =
        volsurf::extract_dupire_from_svi(surf_repaired.expiries, surf_repaired.forwards,
                                         surf_repaired.svi_slices, linspace(75.0, 130.0, 25));
    require(repaired_dupire.invalid_points == 0,
            "Repaired surface must yield everywhere-valid Dupire local vol");
}

} // namespace

int main() {
    try {
        test_black_pricing_and_implied_vol_roundtrip();
        test_dupire_flat_black_scholes_exact();
        test_svi_density_moments_and_dupire_consistency();
        test_sabr_and_svi_calibration_roundtrip_and_calendar_repair();
        std::cout << "All Dupire local vol, density, and calibration pipeline tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
