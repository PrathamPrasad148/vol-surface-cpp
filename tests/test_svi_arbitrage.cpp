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

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

double normal_pdf(double x) {
    constexpr double inv_sqrt_2pi = 0.39894228040143267794;
    return inv_sqrt_2pi * std::exp(-0.5 * x * x);
}

double black_call_from_total_var(double forward, double strike, double w) {
    const double std_dev = std::sqrt(w);
    const double d1 = (std::log(forward / strike) + 0.5 * w) / std_dev;
    const double d2 = d1 - std_dev;
    return forward * normal_cdf(d1) - strike * normal_cdf(d2);
}

void test_analytic_derivatives_and_breeden_litzenberger() {
    const volsurf::SviParams params{0.035, 0.14, -0.45, 0.02, 0.12};
    constexpr double h = 1e-6;
    constexpr double h2 = 1e-4;

    for (double k : {-0.8, -0.35, -0.05, 0.0, 0.05, 0.4, 0.9}) {
        const auto d = volsurf::svi_eval_with_derivatives(k, params);

        const double w_p = volsurf::svi_total_variance(k + h, params);
        const double w_m = volsurf::svi_total_variance(k - h, params);
        const double fd_w1 = (w_p - w_m) / (2.0 * h);

        const double w_p2 = volsurf::svi_total_variance(k + h2, params);
        const double w_m2 = volsurf::svi_total_variance(k - h2, params);
        const double fd_w2 = (w_p2 - 2.0 * d.w + w_m2) / (h2 * h2);
        const double dw_p = volsurf::svi_eval_with_derivatives(k + h, params).dw_dk;
        const double dw_m = volsurf::svi_eval_with_derivatives(k - h, params).dw_dk;
        require_near(d.dw_dk, fd_w1, 1e-9, "SVI dw_dk");
        require_near(d.d2w_dk2, (dw_p - dw_m) / (2.0 * h), 1e-8, "SVI d2w_dk2 vs dw_dk FD");
        require_near(d.d2w_dk2, fd_w2, 5e-7, "SVI d2w_dk2 vs w 2nd FD");

        // Parameter gradients
        auto fd_param = [&](auto mutator) {
            auto pp = params;
            auto pm = params;
            mutator(pp, +h);
            mutator(pm, -h);
            return (volsurf::svi_total_variance(k, pp) - volsurf::svi_total_variance(k, pm)) /
                   (2.0 * h);
        };
        require_near(d.d_a, fd_param([](auto& q, double eps) { q.a += eps; }), 1e-9, "SVI d_a");
        require_near(d.d_b, fd_param([](auto& q, double eps) { q.b += eps; }), 1e-9, "SVI d_b");
        require_near(d.d_rho, fd_param([](auto& q, double eps) { q.rho += eps; }), 1e-9,
                     "SVI d_rho");
        require_near(d.d_m, fd_param([](auto& q, double eps) { q.m += eps; }), 1e-9, "SVI d_m");
        require_near(d.d_sigma, fd_param([](auto& q, double eps) { q.sigma += eps; }), 1e-9,
                     "SVI d_sigma");

        // Verify Breeden-Litzenberger identity:
        // d^2 C / dK^2 == phi(d2) / (K * sqrt(w)) * g(k)
        const double forward = 100.0;
        const double strike = forward * std::exp(k);
        const double dK = strike * 1e-4;
        const double k_plus = std::log((strike + dK) / forward);
        const double k_minus = std::log((strike - dK) / forward);
        const double c_0 = black_call_from_total_var(forward, strike, d.w);
        const double c_p = black_call_from_total_var(forward, strike + dK,
                                                     volsurf::svi_total_variance(k_plus, params));
        const double c_m = black_call_from_total_var(forward, strike - dK,
                                                     volsurf::svi_total_variance(k_minus, params));
        const double fd_d2c_dk2 = (c_p - 2.0 * c_0 + c_m) / (dK * dK);

        const double g = volsurf::svi_butterfly_g(k, params);
        const double d2 = (-k / std::sqrt(d.w)) - 0.5 * std::sqrt(d.w);
        const double analytic_density = normal_pdf(d2) / (strike * std::sqrt(d.w)) * g;
        require_near(analytic_density, fd_d2c_dk2, 1e-6, "Breeden-Litzenberger g(k) identity");
    }
}

void test_butterfly_arbitrage_detection() {
    // 1. Clean arbitrage-free equity SVI slice
    const volsurf::SviParams clean{0.04, 0.12, -0.5, 0.0, 0.15};
    const auto rep_clean = volsurf::check_butterfly_arbitrage(clean, 1.0, 100.0, -2.0, 2.0, 201);
    require(rep_clean.is_arbitrage_free, "Clean SVI slice must be arbitrage-free");
    require(rep_clean.butterfly_arbitrage_free, "Clean SVI butterfly check must pass");
    require(rep_clean.min_g_value > 0.0, "Clean SVI min g(k) must be positive");

    // 2. Classic Gatheral-Jacquier butterfly arbitrage counterexample:
    // Very steep slope b with high |rho| and tight sigma triggers g(k) < 0.
    const volsurf::SviParams bad_butterfly{0.01, 0.65, -0.7, 0.1, 0.04};
    const auto rep_bad =
        volsurf::check_butterfly_arbitrage(bad_butterfly, 1.0, 100.0, -2.0, 2.0, 301);
    require(!rep_bad.butterfly_arbitrage_free, "Bad butterfly SVI must fail butterfly check");
    require(!rep_bad.is_arbitrage_free, "Bad butterfly SVI must not be marked arbitrage-free");
    require(rep_bad.min_g_value < 0.0, "Bad butterfly SVI must report negative min g(k)");
    require(rep_bad.butterfly_violation_count > 0, "Bad butterfly SVI must count violations");

    // 3. Lee wing bound violation: b * (1 + |rho|) > 2
    const volsurf::SviParams bad_lee{0.05, 1.4, -0.6, 0.0, 0.2}; // 1.4 * 1.6 = 2.24 > 2
    const auto rep_lee = volsurf::check_butterfly_arbitrage(bad_lee, 1.0, 100.0, -2.5, 2.5, 201);
    require(!rep_lee.lee_wing_satisfied, "Lee wing bound violation must be flagged");
    require(!rep_lee.is_arbitrage_free, "Lee wing bound violation must fail arbitrage check");
}

void test_calendar_arbitrage_detection() {
    const std::vector<double> expiries{0.25, 0.50, 1.00};
    const std::vector<double> forwards{100.0, 100.5, 101.0};

    // Monotonic arbitrage-free surface
    const std::vector<volsurf::SviParams> clean_slices{
        {0.010, 0.06, -0.45, 0.0, 0.12},
        {0.022, 0.09, -0.42, 0.0, 0.14},
        {0.048, 0.12, -0.40, 0.0, 0.16},
    };
    const auto rep_clean = volsurf::check_surface_arbitrage(expiries, forwards, clean_slices);
    require(rep_clean.is_arbitrage_free, "Clean multi-expiry SVI surface must be arbitrage-free");
    require(rep_clean.calendar_arbitrage_free, "Clean surface calendar check must pass");
    require(rep_clean.min_calendar_diff > 0.0, "Clean surface min calendar diff must be positive");

    // Calendar crossing: T=0.50 slice has lower variance than T=0.25 on wings / ATM
    const std::vector<volsurf::SviParams> crossed_slices{
        {0.028, 0.08, -0.45, 0.0, 0.12},
        {0.020, 0.07, -0.42, 0.0, 0.14}, // crosses below T=0.25!
        {0.050, 0.12, -0.40, 0.0, 0.16},
    };
    const auto rep_cross = volsurf::check_surface_arbitrage(expiries, forwards, crossed_slices);
    require(!rep_cross.calendar_arbitrage_free, "Calendar crossing must be detected");
    require(!rep_cross.is_arbitrage_free, "Surface with calendar crossing must fail check");
    require(rep_cross.min_calendar_diff < 0.0, "Negative min calendar diff expected");
    require(rep_cross.calendar_violation_count > 0, "Calendar violations must be counted");

    // Grid-based arbitrage check on clean vs bumped SurfaceGrid
    volsurf::SurfaceGrid grid;
    grid.expiries = expiries;
    grid.forwards = forwards;
    grid.strikes = {70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0};
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        const auto vols =
            volsurf::svi_implied_vols(grid.strikes, forwards[i], expiries[i], clean_slices[i]);
        grid.implied_vols.insert(grid.implied_vols.end(), vols.begin(), vols.end());
    }
    grid.sync_variances_from_vols();
    const auto rep_grid_clean = volsurf::check_grid_arbitrage(grid);
    require(rep_grid_clean.is_arbitrage_free, "Clean SurfaceGrid must pass grid arbitrage check");

    // Inject local butterfly dip at middle expiry ATM strike
    grid.implied_vols[1 * grid.n_strikes() + 3] *= 0.65;
    grid.sync_variances_from_vols();
    const auto rep_grid_bad = volsurf::check_grid_arbitrage(grid);
    require(!rep_grid_bad.butterfly_arbitrage_free,
            "Injected dip must trigger grid butterfly violation");
}

} // namespace

int main() {
    try {
        test_analytic_derivatives_and_breeden_litzenberger();
        test_butterfly_arbitrage_detection();
        test_calendar_arbitrage_detection();
        std::cout << "All SVI derivative and static arbitrage tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
