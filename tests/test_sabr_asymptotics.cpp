#include "volsurf/sabr.hpp"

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

double black_call(double f, double k, double t, double sigma) {
    const double sqrt_t = std::sqrt(t);
    const double std_dev = sigma * sqrt_t;
    const double d1 = (std::log(f / k) + 0.5 * std_dev * std_dev) / std_dev;
    const double d2 = d1 - std_dev;
    return f * normal_cdf(d1) - k * normal_cdf(d2);
}

double bachelier_call(double f, double k, double t, double sigma_n) {
    const double std_dev = sigma_n * std::sqrt(t);
    const double d = (f - k) / std_dev;
    return (f - k) * normal_cdf(d) + std_dev * normal_pdf(d);
}

void test_atm_and_near_atm_taylor_limit() {
    const std::vector<double> betas{0.0, 0.25, 0.5, 0.75, 1.0};
    const std::vector<double> rhos{-0.85, -0.3, 0.0, 0.4, 0.92};
    const double forward = 100.0;
    const double expiry = 1.5;

    for (double beta : betas) {
        for (double rho : rhos) {
            volsurf::SabrParams params;
            params.alpha = 0.22 * std::pow(forward, 1.0 - beta);
            params.beta = beta;
            params.rho = rho;
            params.nu = 0.45;

            const double atm = volsurf::sabr_atm_vol(forward, expiry, params);
            const double exact_k_eq_f = volsurf::sabr_implied_vol(forward, forward, expiry, params);
            require_near(exact_k_eq_f, atm, 1e-15, "Exact K == F vs ATM formula");

            // Probe across the Taylor switch boundary |z| ~ 1e-4 and ultra-close offsets.
            for (double eps : {1e-12, 1e-9, 1e-7, 1e-5, 1e-4, 5e-4, -1e-12, -1e-7, -1e-4}) {
                const double k = forward * (1.0 + eps);
                const double v = volsurf::sabr_implied_vol(k, forward, expiry, params);
                require(std::isfinite(v) && v > 0.0, "Near-ATM vol must be finite and positive");
                // Smooth continuity around ATM
                require_near(v, atm, 5e-3, "Near-ATM smoothness");
            }

            // Check continuity across the |z| = 1e-4 threshold explicitly.
            const double df = forward * 1e-4;
            const double v_left = volsurf::sabr_implied_vol(forward - df, forward, expiry, params);
            const double v_right = volsurf::sabr_implied_vol(forward + df, forward, expiry, params);
            require_near(0.5 * (v_left + v_right), atm, 1e-7,
                         "Symmetric near-ATM midpoint matches ATM");
        }
    }
}

void test_normal_beta_zero_limit() {
    // 1. Beta -> 0+ continuity for Black implied volatility
    const double forward = 0.035;
    const double expiry = 2.0;
    const volsurf::SabrParams p_zero{0.0085, 0.0, -0.25, 0.35, 0.0};
    const volsurf::SabrParams p_tiny{0.0085, 1e-8, -0.25, 0.35, 0.0};

    for (double k : {0.015, 0.025, 0.035, 0.045, 0.060}) {
        const double v0 = volsurf::sabr_implied_vol(k, forward, expiry, p_zero);
        const double vt = volsurf::sabr_implied_vol(k, forward, expiry, p_tiny);
        require_near(v0, vt, 1e-6, "Beta -> 0+ Black vol continuity");

        // Compare Black price using Hagan Black beta=0 vol against Bachelier price using Normal
        // beta=0 vol
        const double vn = volsurf::sabr_normal_vol(k, forward, expiry, p_zero);
        const double c_black = black_call(forward, k, expiry, v0);
        const double c_bach = bachelier_call(forward, k, expiry, vn);
        require_near(c_black, c_bach, 5e-5,
                     "Beta=0 Black vs Bachelier asymptotic price consistency");
    }

    // Tight check on moderate expiry / near-ATM strikes
    for (double k : {0.030, 0.035, 0.040}) {
        const double v0 = volsurf::sabr_implied_vol(k, forward, 0.5, p_zero);
        const double vn = volsurf::sabr_normal_vol(k, forward, 0.5, p_zero);
        require_near(black_call(forward, k, 0.5, v0), bachelier_call(forward, k, 0.5, vn), 2e-6,
                     "Beta=0 short-expiry Black vs Bachelier price consistency");
    }

    // 2. Signed/negative forwards and strikes work directly in normal beta == 0 mode
    const volsurf::SabrParams p_neg{0.0075, 0.0, 0.15, 0.30, 0.0};
    const double v_neg_atm = volsurf::sabr_normal_vol(-0.005, -0.005, 1.0, p_neg);
    const double expected_neg_atm =
        p_neg.alpha *
        (1.0 + ((2.0 - 3.0 * p_neg.rho * p_neg.rho) / 24.0) * p_neg.nu * p_neg.nu * 1.0);
    require_near(v_neg_atm, expected_neg_atm, 1e-15, "Negative rate exact beta=0 normal ATM");

    // 3. Shifted SABR translation invariance: (F + s, K + s, shift=0) == (F, K, shift=s)
    const volsurf::SabrParams p_shifted{0.02, 0.5, -0.2, 0.4, 0.03};
    const volsurf::SabrParams p_unshifted{0.02, 0.5, -0.2, 0.4, 0.0};
    require_near(volsurf::sabr_implied_vol(0.01, 0.02, 1.0, p_shifted),
                 volsurf::sabr_implied_vol(0.04, 0.05, 1.0, p_unshifted), 1e-15,
                 "Shifted SABR exact invariance");
}

void test_nu_zero_cev_limit_and_lognormal_beta_one() {
    const double forward = 100.0;
    const double expiry = 1.0;

    // nu = 0 limit (no division by zero, matches CEV)
    const volsurf::SabrParams p_cev{0.20, 1.0, -0.5, 0.0, 0.0};
    for (double k : {75.0, 100.0, 130.0}) {
        require_near(volsurf::sabr_implied_vol(k, forward, expiry, p_cev), 0.20, 1e-15,
                     "Beta=1 Nu=0 flat vol");
    }

    // Beta = 1 lognormal SABR ATM formula check
    const volsurf::SabrParams p_ln{0.25, 1.0, -0.4, 0.6, 0.0};
    const double atm = volsurf::sabr_atm_vol(forward, expiry, p_ln);
    const double expected =
        0.25 * (1.0 + (0.25 * (-0.4) * 0.6 * 0.25 + ((2.0 - 3.0 * 0.16) / 24.0) * 0.36) * expiry);
    require_near(atm, expected, 1e-15, "Beta=1 exact ATM formula");
}

void test_dual_jacobian_and_atm_alpha_solver() {
    const double forward = 100.0;
    const double expiry = 0.75;
    const std::vector<volsurf::SabrParams> cases{
        {0.22, 1.0, -0.45, 0.50, 0.0},
        {1.80, 0.5, -0.35, 0.40, 0.0},
        {0.25, 0.7, 0.85, 0.55, 0.0}, // rho near +1, checks z < rho rationalization branch
        {0.20, 0.5, -0.40, 0.0, 0.0}, // nu == 0 boundary
    };

    constexpr double h = 1e-6;
    for (const auto& p : cases) {
        for (double k : {80.0, 99.9999, 100.0, 125.0}) {
            const auto jac = volsurf::sabr_implied_vol_with_jacobian(k, forward, expiry, p);
            require_near(jac.vol, volsurf::sabr_implied_vol(k, forward, expiry, p), 1e-15,
                         "Jacobian value");

            auto fd = [&](auto mutator) {
                auto p_plus = p;
                auto p_minus = p;
                mutator(p_plus, +h);
                mutator(p_minus, -h);
                return (volsurf::sabr_implied_vol(k, forward, expiry, p_plus) -
                        volsurf::sabr_implied_vol(k, forward, expiry, p_minus)) /
                       (2.0 * h);
            };

            require_near(jac.d_alpha, fd([](auto& q, double d) { q.alpha += d; }), 1e-8, "d_alpha");
            if (p.beta > 0.0 && p.beta < 1.0) {
                require_near(jac.d_beta, fd([](auto& q, double d) { q.beta += d; }), 1e-7,
                             "d_beta");
            }
            require_near(jac.d_rho, fd([](auto& q, double d) { q.rho += d; }), 1e-8, "d_rho");
            if (p.nu > h) {
                require_near(jac.d_nu, fd([](auto& q, double d) { q.nu += d; }), 1e-8, "d_nu");
            }
        }
    }

    // Solve alpha from ATM vol and round-trip
    const volsurf::SabrParams target{1.95, 0.5, -0.4, 0.55, 0.0};
    const double target_atm = volsurf::sabr_atm_vol(forward, expiry, target);
    const double recovered_alpha = volsurf::sabr_solve_alpha_from_atm(
        target_atm, forward, expiry, target.beta, target.rho, target.nu);
    require_near(recovered_alpha, target.alpha, 1e-12, "ATM cubic alpha solver");
}

} // namespace

int main() {
    try {
        test_atm_and_near_atm_taylor_limit();
        test_normal_beta_zero_limit();
        test_nu_zero_cev_limit_and_lognormal_beta_one();
        test_dual_jacobian_and_atm_alpha_solver();
        std::cout << "All SABR asymptotic and sensitivity tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
