#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/pde_pricer.hpp"
#include "volsurf/ssvi.hpp"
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

std::vector<double> linspace(double a, double b, std::size_t n) {
    std::vector<double> out(n);
    const double h = (b - a) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a + static_cast<double>(i) * h;
    }
    return out;
}

void test_flat_black_scholes_pde_accuracy_and_convergence() {
    const double s0 = 100.0;
    const double r = 0.04;
    const double q = 0.01;
    const double sigma0 = 0.22;

    volsurf::SurfaceGrid grid;
    grid.expiries = {0.25, 0.50, 1.00, 1.50};
    grid.strikes = linspace(75.0, 130.0, 19);
    grid.risk_free_rate = r;
    grid.dividend_yield = q;
    for (double t : grid.expiries) {
        grid.forwards.push_back(s0 * std::exp((r - q) * t));
    }
    grid.implied_vols.assign(grid.n_expiries() * grid.n_strikes(), sigma0);
    grid.sync_variances_from_vols();

    const auto dupire = volsurf::extract_dupire_local_vol(grid);

    // Coarse grid vs fine grid -> verify convergence and < 0.5 bps on fine grid
    volsurf::PdePricerConfig coarse_cfg;
    coarse_cfg.n_space = 151;
    coarse_cfg.x_min = -1.6;
    coarse_cfg.x_max = 1.6;
    coarse_cfg.time_steps_per_year = 60;
    const auto res_coarse = volsurf::validate_grid_dupire_roundtrip(grid, dupire, coarse_cfg);

    volsurf::PdePricerConfig fine_cfg;
    fine_cfg.n_space = 601;
    fine_cfg.x_min = -1.6;
    fine_cfg.x_max = 1.6;
    fine_cfg.time_steps_per_year = 240;
    const auto res_fine = volsurf::validate_grid_dupire_roundtrip(grid, dupire, fine_cfg);

    require(res_fine.passed, "Flat Black-Scholes PDE round-trip must succeed at all nodes");
    require(res_fine.rmse_bps < 0.5,
            "Flat BS fine PDE RMSE must be < 0.5 bps, got " + std::to_string(res_fine.rmse_bps));
    require(res_fine.max_abs_error_bps < 1.5, "Flat BS fine PDE max error must be < 1.5 bps, got " +
                                                  std::to_string(res_fine.max_abs_error_bps));
    require(res_fine.rmse_bps < res_coarse.rmse_bps,
            "Fine PDE grid must strictly reduce error compared to coarse grid");
}

void test_ssvi_and_svi_calibrated_dupire_pde_roundtrip() {
    // 1. Clean calibrated SVI surface (smooth term structure)
    const std::vector<double> expiries{0.08, 0.25, 0.50, 1.00, 1.50};
    const std::vector<double> forwards{100.2, 100.7, 101.5, 103.0, 104.5};
    const std::vector<double> mkt_strikes = linspace(75.0, 130.0, 21);

    std::vector<volsurf::SmileSlice> svi_market;
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        const double t = expiries[i];
        const volsurf::SviParams sp{0.038 * t, 0.10 * t + 0.01, -0.45, 0.01, 0.14};
        volsurf::SmileSlice s;
        s.expiry = t;
        s.forward = forwards[i];
        s.strikes = mkt_strikes;
        s.market_vols = volsurf::svi_implied_vols(mkt_strikes, forwards[i], t, sp);
        svi_market.push_back(std::move(s));
    }
    const auto cal_svi = volsurf::calibrate_svi_surface(svi_market);
    require(cal_svi.arbitrage_free, "SVI surface must be arbitrage-free");

    const std::vector<double> dup_strikes = linspace(60.0, 150.0, 61);
    const auto dup_svi = volsurf::extract_dupire_from_svi(cal_svi.expiries, cal_svi.forwards,
                                                          cal_svi.svi_slices, dup_strikes);
    require(dup_svi.invalid_points == 0, "SVI Dupire surface must have zero invalid points");

    const std::vector<double> eval_strikes = linspace(80.0, 125.0, 15);
    const auto rt_svi = volsurf::validate_dupire_roundtrip(cal_svi, dup_svi, eval_strikes);
    require(rt_svi.passed, "SVI Dupire PDE round-trip must succeed cleanly at all liquid nodes");
    require(rt_svi.rmse_bps < 6.0, "SVI Dupire PDE round-trip RMSE must be < 6 bps, got " +
                                       std::to_string(rt_svi.rmse_bps));
    require(rt_svi.max_abs_error_bps < 15.0,
            "SVI Dupire PDE round-trip max error must be < 15 bps, got " +
                std::to_string(rt_svi.max_abs_error_bps));

    // 2. Clean calibrated SSVI surface (equity skew, moderate short-end T0 >= 0.25)
    volsurf::SsviParams truth;
    truth.rho = -0.50;
    truth.eta = 0.85;
    truth.gamma = 0.35;
    truth.expiries = {0.25, 0.50, 1.00, 1.50};
    truth.forwards = {100.7, 101.5, 103.0, 104.5};
    truth.theta = {0.0100, 0.0205, 0.0420, 0.0640};

    std::vector<volsurf::SmileSlice> ssvi_market;
    for (std::size_t i = 0; i < truth.expiries.size(); ++i) {
        volsurf::SmileSlice s;
        s.expiry = truth.expiries[i];
        s.forward = truth.forwards[i];
        s.strikes = mkt_strikes;
        s.market_vols =
            volsurf::ssvi_implied_vols(mkt_strikes, truth.forwards[i], truth.expiries[i],
                                       truth.theta[i], truth.rho, truth.eta, truth.gamma);
        ssvi_market.push_back(std::move(s));
    }

    const auto cal_ssvi = volsurf::calibrate_ssvi_surface(ssvi_market);
    require(cal_ssvi.arbitrage_free, "SSVI surface must be arbitrage-free");

    const auto dup_ssvi = volsurf::extract_dupire_from_ssvi(cal_ssvi.ssvi_params, dup_strikes);
    require(dup_ssvi.invalid_points == 0, "SSVI Dupire surface must have zero invalid points");

    const auto rt_ssvi = volsurf::validate_dupire_roundtrip(cal_ssvi, dup_ssvi, eval_strikes);
    require(rt_ssvi.passed, "SSVI Dupire PDE round-trip must succeed cleanly at all liquid nodes");
    require(rt_ssvi.rmse_bps < 15.0, "SSVI Dupire PDE round-trip RMSE must be < 15 bps, got " +
                                         std::to_string(rt_ssvi.rmse_bps));
}

} // namespace

int main() {
    try {
        test_flat_black_scholes_pde_accuracy_and_convergence();
        test_ssvi_and_svi_calibrated_dupire_pde_roundtrip();
        std::cout << "All Crank-Nicolson Dupire PDE round-trip tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
