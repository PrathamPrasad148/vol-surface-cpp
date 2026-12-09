#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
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

void require_near(double actual, double expected, double tol, const std::string& label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        std::ostringstream oss;
        oss << label << ": actual=" << actual << ", expected=" << expected
            << ", diff=" << std::abs(actual - expected) << ", tol=" << tol;
        throw std::runtime_error(oss.str());
    }
}

void test_ssvi_analytic_derivatives_and_svi_equivalence() {
    const double rho = -0.52;
    const double eta = 1.15;
    const double gamma = 0.42;
    const double theta = 0.045;
    constexpr double h = 1e-6;
    constexpr double h2 = 1e-4;

    volsurf::SsviParams surf;
    surf.rho = rho;
    surf.eta = eta;
    surf.gamma = gamma;
    surf.expiries = {0.25, 1.00};
    surf.forwards = {100.0, 102.0};
    surf.theta = {0.015, theta};
    const auto raw_svi = volsurf::ssvi_slice_to_svi(surf, 1);

    for (double k : {-0.9, -0.4, -0.05, 0.0, 0.08, 0.45, 1.0}) {
        const auto d = volsurf::ssvi_eval_with_derivatives(k, theta, rho, eta, gamma);

        // Exact equivalence with converted raw SVI slice
        require_near(d.w, volsurf::svi_total_variance(k, raw_svi), 1e-13,
                     "SSVI == SVI slice equivalence");

        // Analytic w'(k), w''(k) vs central finite differences
        const double wp = volsurf::ssvi_total_variance(k + h, theta, rho, eta, gamma);
        const double wm = volsurf::ssvi_total_variance(k - h, theta, rho, eta, gamma);
        require_near(d.dw_dk, (wp - wm) / (2.0 * h), 1e-9, "SSVI dw_dk");

        const double wp2 = volsurf::ssvi_total_variance(k + h2, theta, rho, eta, gamma);
        const double wm2 = volsurf::ssvi_total_variance(k - h2, theta, rho, eta, gamma);
        require_near(d.d2w_dk2, (wp2 - 2.0 * d.w + wm2) / (h2 * h2), 1e-7, "SSVI d2w_dk2");

        // Analytic theta and parameter derivatives vs central finite differences
        const double w_th_p = volsurf::ssvi_total_variance(k, theta + h, rho, eta, gamma);
        const double w_th_m = volsurf::ssvi_total_variance(k, theta - h, rho, eta, gamma);
        require_near(d.dw_dtheta, (w_th_p - w_th_m) / (2.0 * h), 1e-9, "SSVI dw_dtheta");

        const double w_rho_p = volsurf::ssvi_total_variance(k, theta, rho + h, eta, gamma);
        const double w_rho_m = volsurf::ssvi_total_variance(k, theta, rho - h, eta, gamma);
        require_near(d.d_rho, (w_rho_p - w_rho_m) / (2.0 * h), 1e-9, "SSVI d_rho");

        const double w_eta_p = volsurf::ssvi_total_variance(k, theta, rho, eta + h, gamma);
        const double w_eta_m = volsurf::ssvi_total_variance(k, theta, rho, eta - h, gamma);
        require_near(d.d_eta, (w_eta_p - w_eta_m) / (2.0 * h), 1e-9, "SSVI d_eta");

        const double w_gam_p = volsurf::ssvi_total_variance(k, theta, rho, eta, gamma + h);
        const double w_gam_m = volsurf::ssvi_total_variance(k, theta, rho, eta, gamma - h);
        require_near(d.d_gamma, (w_gam_p - w_gam_m) / (2.0 * h), 1e-9, "SSVI d_gamma");
    }
}

void test_ssvi_gatheral_jacquier_arbitrage_bounds() {
    // Tight boundary case: gamma = 0.5, rho = -0.6, eta = 2.0 / (1 + 0.6) = 1.25
    volsurf::SsviParams boundary;
    boundary.rho = -0.60;
    boundary.eta = 1.249;
    boundary.gamma = 0.50;
    boundary.expiries = {0.05, 0.25, 0.50, 1.00, 2.00, 5.00};
    boundary.forwards = {100.0, 100.5, 101.0, 102.0, 104.0, 110.0};
    boundary.theta = {0.004, 0.015, 0.028, 0.052, 0.095, 0.220};

    require(boundary.satisfies_sufficient_no_arbitrage(),
            "Boundary SSVI satisfies sufficient condition");
    const auto rep = volsurf::check_ssvi_arbitrage(boundary, -3.0, 3.0, 301);
    require(rep.is_arbitrage_free, "Boundary SSVI must be globally arbitrage-free");
    require(rep.min_g_value >= 0.0, "Boundary SSVI butterfly g(k) >= 0 everywhere");
    require(rep.min_calendar_diff >= 0.0, "Boundary SSVI calendar monotonicity >= 0");
}

void test_ssvi_calibration_and_stress_arbitrage_guarantee() {
    volsurf::SsviParams truth;
    truth.rho = -0.55;
    truth.eta = 1.05;
    truth.gamma = 0.42;
    truth.expiries = {0.10, 0.25, 0.50, 1.00, 2.00};
    truth.forwards = {100.2, 100.6, 101.2, 102.5, 105.0};
    truth.theta = {0.004, 0.011, 0.023, 0.048, 0.095};

    std::vector<double> strikes(19);
    for (std::size_t j = 0; j < strikes.size(); ++j) {
        strikes[j] = 75.0 + static_cast<double>(j) * 3.0;
    }

    std::vector<volsurf::SmileSlice> clean_slices;
    std::vector<volsurf::SmileSlice> stressed_slices;
    for (std::size_t i = 0; i < truth.expiries.size(); ++i) {
        volsurf::SmileSlice s;
        s.expiry = truth.expiries[i];
        s.forward = truth.forwards[i];
        s.strikes = strikes;
        s.market_vols =
            volsurf::ssvi_implied_vols(strikes, truth.forwards[i], truth.expiries[i],
                                       truth.theta[i], truth.rho, truth.eta, truth.gamma);
        clean_slices.push_back(s);

        if (i == 0) {
            for (double& v : s.market_vols) {
                v *= 1.9; // severe calendar crossing on short end
            }
        }
        if (i == 2) {
            s.market_vols[9] *= 0.65; // sharp butterfly dip
        }
        stressed_slices.push_back(std::move(s));
    }

    // 1. Clean recovery (LM)
    volsurf::SsviCalibrationConfig cfg_lm;
    cfg_lm.optimizer = volsurf::OptimizerType::LevenbergMarquardt;
    const auto res_lm = volsurf::calibrate_ssvi_surface(clean_slices, cfg_lm);
    require(res_lm.all_converged, "SSVI LM calibration must converge");
    require(res_lm.arbitrage_free, "SSVI LM result must be arbitrage-free");
    require(res_lm.total_rmse < 1e-6, "SSVI LM round-trip RMSE < 1e-6");
    require_near(res_lm.ssvi_params.rho, truth.rho, 1e-4, "SSVI rho recovery");
    require_near(res_lm.ssvi_params.eta, truth.eta, 1e-4, "SSVI eta recovery");
    require_near(res_lm.ssvi_params.gamma, truth.gamma, 1e-4, "SSVI gamma recovery");
    for (std::size_t i = 0; i < truth.theta.size(); ++i) {
        require_near(res_lm.ssvi_params.theta[i], truth.theta[i], 1e-5, "SSVI theta recovery");
    }

    // 2. Clean recovery (L-BFGS-B)
    volsurf::SsviCalibrationConfig cfg_lbfgs;
    cfg_lbfgs.optimizer = volsurf::OptimizerType::LbfgsB;
    const auto res_lbfgs = volsurf::calibrate_ssvi_surface(clean_slices, cfg_lbfgs);
    require(res_lbfgs.arbitrage_free, "SSVI L-BFGS-B result must be arbitrage-free");
    require(res_lbfgs.total_rmse < 1e-4, "SSVI L-BFGS-B round-trip RMSE < 1e-4");

    // 3. Stressed noisy/crossed surface MUST still remain strictly arbitrage-free
    const auto res_stress = volsurf::calibrate_ssvi_surface(stressed_slices, cfg_lm);
    require(res_stress.arbitrage_free, "SSVI must remain arbitrage-free under stressed inputs");
    require(res_stress.arbitrage_report.butterfly_arbitrage_free, "SSVI stressed butterfly >= 0");
    require(res_stress.arbitrage_report.calendar_arbitrage_free, "SSVI stressed calendar >= 0");
    require(res_stress.ssvi_params.satisfies_sufficient_no_arbitrage(),
            "SSVI sufficient bounds enforced");
}

void test_delta_conventions_and_weighted_calibration() {
    // 1. strike_from_delta <-> delta_from_strike round-trip < 1e-12
    const double f = 105.0, t = 0.75, sigma = 0.24, df = 0.97;
    for (double d_call : {0.05, 0.25, 0.50, 0.75, 0.92}) {
        const double k =
            volsurf::strike_from_delta(d_call, f, t, sigma, volsurf::OptionType::Call, df);
        const double d_back =
            volsurf::delta_from_strike(f, k, t, sigma, volsurf::OptionType::Call, df);
        require_near(d_back, d_call, 1e-12, "Call strike_from_delta round-trip");
    }
    for (double d_put : {-0.90, -0.50, -0.25, -0.10}) {
        const double k =
            volsurf::strike_from_delta(d_put, f, t, sigma, volsurf::OptionType::Put, df);
        const double d_back =
            volsurf::delta_from_strike(f, k, t, sigma, volsurf::OptionType::Put, df);
        require_near(d_back, d_put, 1e-12, "Put strike_from_delta round-trip");
    }

    // 2. Desk summary on negative-skew SVI surface -> negative 25D RR
    const volsurf::SviParams neg_skew{0.035, 0.12, -0.55, 0.0, 0.14};
    auto vol_fn = [&](double k) {
        return volsurf::svi_implied_vol(std::log(k / 100.0), 1.0, neg_skew);
    };
    const auto summary = volsurf::compute_desk_smile_summary(100.0, 1.0, vol_fn, 1.0);
    require(summary.rr_25d < 0.0, "Negative equity skew must yield negative 25D risk reversal");
    require(summary.bf_25d > 0.0, "Convex smile must yield positive 25D butterfly");
    require(summary.strike_25d_put < summary.forward && summary.strike_25d_call > summary.forward,
            "25D put strike < forward < 25D call strike");

    // 3. InverseSpreadWeighted down-weights noisy deep wings compared to Uniform
    const volsurf::SviParams true_svi{0.035, 0.11, -0.45, 0.0, 0.14};
    volsurf::SmileSlice slice;
    slice.expiry = 1.0;
    slice.forward = 100.0;
    for (std::size_t j = 0; j < 15; ++j) {
        const double k = 70.0 + static_cast<double>(j) * 4.5;
        const double log_k = std::log(k / 100.0);
        const double clean_v = volsurf::svi_implied_vol(log_k, 1.0, true_svi);
        // Deep wings have huge noise and wide bid-ask spreads; ATM region is tight and accurate
        const bool is_wing = (j <= 2 || j >= 12);
        const double perturbed = is_wing ? (clean_v + 0.035) : clean_v;
        const double half_sp = is_wing ? 0.040 : 0.0005;
        slice.strikes.push_back(k);
        slice.market_vols.push_back(perturbed);
        slice.bid_vols.push_back(std::max(0.01, perturbed - half_sp));
        slice.ask_vols.push_back(perturbed + half_sp);
    }

    volsurf::SviCalibrationConfig cfg_unif;
    cfg_unif.weighting = volsurf::WeightingScheme::Uniform;
    const auto res_unif = volsurf::calibrate_svi_slice(slice, cfg_unif);

    volsurf::SviCalibrationConfig cfg_inv;
    cfg_inv.weighting = volsurf::WeightingScheme::InverseSpreadWeighted;
    const auto res_inv = volsurf::calibrate_svi_slice(slice, cfg_inv);

    // Check liquid ATM error (index 7 = strike 101.5)
    const double atm_err_unif = std::abs(res_unif.fitted_vols[7] - slice.market_vols[7]);
    const double atm_err_inv = std::abs(res_inv.fitted_vols[7] - slice.market_vols[7]);
    require(atm_err_inv < atm_err_unif,
            "InverseSpreadWeighted must fit tight liquid ATM better than Uniform");
    require(res_inv.bid_ask_hit_rate >= res_unif.bid_ask_hit_rate,
            "InverseSpreadWeighted must achieve >= bid-ask hit rate than Uniform");
}

} // namespace

int main() {
    try {
        test_ssvi_analytic_derivatives_and_svi_equivalence();
        test_ssvi_gatheral_jacquier_arbitrage_bounds();
        test_ssvi_calibration_and_stress_arbitrage_guarantee();
        test_delta_conventions_and_weighted_calibration();
        std::cout << "All SSVI, weighting, and delta convention unit tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
