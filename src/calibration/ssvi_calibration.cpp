#include "volsurf/calibration.hpp"
#include "volsurf/detail/calibration_common.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/ssvi.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace volsurf {

MultiExpiryCalibrationResult calibrate_ssvi_surface(const std::vector<SmileSlice>& slices,
                                                    const SsviCalibrationConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    const std::vector<SmileSlice> sorted = detail::validate_and_sort_slices(slices);
    const std::size_t nt = sorted.size();

    std::vector<std::vector<double>> obs_k(nt);
    std::vector<std::vector<double>> all_weights(nt);
    std::vector<std::vector<double>> sqrt_w(nt);
    std::size_t total_obs = 0;
    for (std::size_t i = 0; i < nt; ++i) {
        const std::size_t m = sorted[i].size();
        obs_k[i].resize(m);
        all_weights[i] = compute_slice_weights(sorted[i], config.weighting);
        sqrt_w[i].resize(m);
        for (std::size_t j = 0; j < m; ++j) {
            obs_k[i][j] = std::log(sorted[i].strikes[j] / sorted[i].forward);
            sqrt_w[i][j] = std::sqrt(std::max(1e-12, all_weights[i][j]));
        }
        total_obs += m;
    }

    std::vector<double> theta_init(nt, 0.0);
    for (std::size_t i = 0; i < nt; ++i) {
        const double atm_v = detail::estimate_atm_vol(sorted[i]);
        const double w_atm = std::max(1e-5, atm_v * atm_v * sorted[i].expiry);
        theta_init[i] = (i == 0) ? w_atm : std::max(theta_init[i - 1], w_atm);
    }

    const std::size_t n_dim = 3 + nt;
    std::vector<double> lo(n_dim, 0.0);
    std::vector<double> hi(n_dim, 0.0);
    lo[0] = -0.995;
    hi[0] = 0.995; // rho
    lo[1] = 1e-3;
    hi[1] = 1.999; // eta * (1 + sqrt(rho^2 + eps)) <= 1.999 < 2
    lo[2] = 1e-4;
    hi[2] = 0.500; // gamma in (0, 0.5]
    lo[3] = 1e-6;
    hi[3] = 5.0; // theta_0
    for (std::size_t i = 1; i < nt; ++i) {
        lo[3 + i] = 0.0;
        hi[3 + i] = 5.0;
    }

    struct SsviStart {
        double rho;
        double eta_scaled;
        double gamma;
    };
    std::vector<SsviStart> starts{{-0.45, 0.90, 0.40}};
    if (config.multi_start) {
        starts.push_back({-0.70, 1.35, 0.45});
        starts.push_back({-0.20, 0.65, 0.25});
        starts.push_back({0.25, 0.70, 0.35});
    }

    auto unpack_ssvi = [nt](std::span<const double> x, double& rho_out, double& eta_out,
                            double& gamma_out, double& d_eta_d_rho, double& d_eta_d_x1,
                            std::span<double> theta_out) noexcept {
        rho_out = x[0];
        const double s = std::sqrt(rho_out * rho_out + 1e-10);
        const double denom = 1.0 + s;
        eta_out = x[1] / denom;
        gamma_out = x[2];
        d_eta_d_rho = -eta_out * rho_out / (denom * s);
        d_eta_d_x1 = 1.0 / denom;
        theta_out[0] = x[3];
        for (std::size_t i = 1; i < nt; ++i) {
            theta_out[i] = theta_out[i - 1] + x[3 + i];
        }
    };

    const bool use_corridor = (config.weighting == WeightingScheme::BidAskCorridor);
    std::size_t n_corridor_obs = 0;
    if (use_corridor) {
        for (const auto& s : sorted) {
            if (s.has_bid_ask()) {
                n_corridor_obs += s.size();
            }
        }
    }
    const std::size_t n_res = total_obs + n_corridor_obs;

    double best_weighted_rmse = std::numeric_limits<double>::infinity();
    SsviParams best_ssvi;
    OptimizationResult best_opt;
    std::size_t total_iters = 0;

    std::vector<double> x0(n_dim, 0.0);
    std::vector<double> theta_scratch(nt, 0.0);

    for (const auto& st : starts) {
        x0[0] = st.rho;
        x0[1] = st.eta_scaled;
        x0[2] = st.gamma;
        x0[3] = theta_init[0];
        for (std::size_t i = 1; i < nt; ++i) {
            x0[3 + i] = std::max(0.0, theta_init[i] - theta_init[i - 1]);
        }

        auto res_fn = [&](const std::vector<double>& x, std::vector<double>& r) {
            double rho = 0.0, eta = 0.0, gamma = 0.0, d_er = 0.0, d_ex = 0.0;
            unpack_ssvi(x, rho, eta, gamma, d_er, d_ex, theta_scratch);
            r.assign(n_res, 0.0);

            std::size_t row = 0;
            std::size_t c_row = total_obs;
            for (std::size_t i = 0; i < nt; ++i) {
                const double t_exp = sorted[i].expiry;
                const bool has_ba = use_corridor && sorted[i].has_bid_ask();
                const double mid_scale = has_ba ? 0.25 : 1.0;
                for (std::size_t j = 0; j < sorted[i].size(); ++j) {
                    const double w =
                        ssvi_total_variance(obs_k[i][j], theta_scratch[i], rho, eta, gamma);
                    const double vol = std::sqrt(std::max(1e-12, w) / t_exp);
                    r[row++] = mid_scale * sqrt_w[i][j] * (vol - sorted[i].market_vols[j]);
                    if (has_ba) {
                        if (vol < sorted[i].bid_vols[j]) {
                            r[c_row] = 2.0 * sqrt_w[i][j] * (vol - sorted[i].bid_vols[j]);
                        } else if (vol > sorted[i].ask_vols[j]) {
                            r[c_row] = 2.0 * sqrt_w[i][j] * (vol - sorted[i].ask_vols[j]);
                        }
                        ++c_row;
                    }
                }
            }
        };

        auto jac_fn = [&](const std::vector<double>& x, std::vector<double>& jac) {
            double rho = 0.0, eta = 0.0, gamma = 0.0, d_er = 0.0, d_ex = 0.0;
            unpack_ssvi(x, rho, eta, gamma, d_er, d_ex, theta_scratch);
            jac.assign(n_res * n_dim, 0.0);

            std::size_t row = 0;
            std::size_t c_row = total_obs;
            for (std::size_t i = 0; i < nt; ++i) {
                const double t_exp = sorted[i].expiry;
                const bool has_ba = use_corridor && sorted[i].has_bid_ask();
                const double mid_scale = has_ba ? 0.25 : 1.0;
                for (std::size_t j = 0; j < sorted[i].size(); ++j) {
                    const SsviDerivatives d =
                        ssvi_eval_with_derivatives(obs_k[i][j], theta_scratch[i], rho, eta, gamma);
                    const double vol = std::sqrt(std::max(1e-12, d.w) / t_exp);
                    const double dvol_dw = 0.5 / (t_exp * vol);

                    auto write_row = [&](std::size_t r_idx, double scale) {
                        jac[r_idx * n_dim + 0] = scale * (d.d_rho + d.d_eta * d_er);
                        jac[r_idx * n_dim + 1] = scale * (d.d_eta * d_ex);
                        jac[r_idx * n_dim + 2] = scale * d.d_gamma;
                        for (std::size_t p = 0; p <= i; ++p) {
                            jac[r_idx * n_dim + 3 + p] = scale * d.dw_dtheta;
                        }
                    };

                    write_row(row++, mid_scale * sqrt_w[i][j] * dvol_dw);
                    if (has_ba) {
                        if (vol < sorted[i].bid_vols[j] || vol > sorted[i].ask_vols[j]) {
                            write_row(c_row, 2.0 * sqrt_w[i][j] * dvol_dw);
                        }
                        ++c_row;
                    }
                }
            }
        };

        const OptimizationResult opt = detail::run_lsq_with_optimizer(
            config.optimizer, res_fn, jac_fn, x0, lo, hi, config.max_iterations, config.tol);
        total_iters += opt.iterations;

        double rho = 0.0, eta = 0.0, gamma = 0.0, d_er = 0.0, d_ex = 0.0;
        unpack_ssvi(opt.x, rho, eta, gamma, d_er, d_ex, theta_scratch);

        double w_sq = 0.0;
        double w_sum = 0.0;
        for (std::size_t i = 0; i < nt; ++i) {
            for (std::size_t j = 0; j < sorted[i].size(); ++j) {
                const double v = ssvi_implied_vol(obs_k[i][j], sorted[i].expiry, theta_scratch[i],
                                                  rho, eta, gamma);
                const double diff = v - sorted[i].market_vols[j];
                w_sq += all_weights[i][j] * diff * diff;
                w_sum += all_weights[i][j];
            }
        }
        const double cand_w_rmse = std::sqrt(w_sq / std::max(1e-15, w_sum));
        if (cand_w_rmse < best_weighted_rmse) {
            best_weighted_rmse = cand_w_rmse;
            best_opt = opt;
            best_ssvi.rho = rho;
            best_ssvi.eta = eta;
            best_ssvi.gamma = gamma;
            best_ssvi.theta = theta_scratch;
            best_ssvi.expiries.clear();
            best_ssvi.forwards.clear();
            for (const auto& s : sorted) {
                best_ssvi.expiries.push_back(s.expiry);
                best_ssvi.forwards.push_back(s.forward);
            }
        }
    }

    MultiExpiryCalibrationResult result;
    result.model_name = "SSVI";
    result.all_converged = best_opt.converged;
    result.total_iterations = total_iters;
    result.expiries = best_ssvi.expiries;
    result.forwards = best_ssvi.forwards;
    result.ssvi_params = best_ssvi;
    result.svi_slices = ssvi_to_svi_slices(best_ssvi);
    result.slice_results.resize(nt);

    for (std::size_t i = 0; i < nt; ++i) {
        auto& sr = result.slice_results[i];
        sr.converged = best_opt.converged;
        sr.iterations = best_opt.iterations;
        sr.function_evals = best_opt.function_evals;
        sr.model_name = "SSVI";
        sr.status_message = best_opt.status_message;
        sr.svi_params = result.svi_slices[i];
        sr.parameters = {best_ssvi.rho, best_ssvi.eta, best_ssvi.gamma, best_ssvi.theta[i]};
        sr.fitted_vols =
            ssvi_implied_vols(sorted[i].strikes, sorted[i].forward, sorted[i].expiry,
                              best_ssvi.theta[i], best_ssvi.rho, best_ssvi.eta, best_ssvi.gamma);
        detail::compute_slice_metrics(sorted[i], sr.fitted_vols, all_weights[i], sr);
    }

    detail::aggregate_surface_metrics(sorted, all_weights, result);
    result.arbitrage_report =
        check_ssvi_arbitrage(best_ssvi, config.k_min, config.k_max, config.arbitrage_grid_points);
    result.arbitrage_free = result.arbitrage_report.is_arbitrage_free;

    const auto t_end = std::chrono::steady_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

} // namespace volsurf
