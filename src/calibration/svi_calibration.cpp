#include "volsurf/calibration.hpp"
#include "volsurf/detail/calibration_common.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace volsurf {

CalibrationResult calibrate_svi_slice(const SmileSlice& slice, const SviCalibrationConfig& config,
                                      const SviParams* initial_guess) {
    if (!slice.is_valid()) {
        throw std::invalid_argument("calibrate_svi_slice: invalid SmileSlice");
    }

    const auto t_start = std::chrono::steady_clock::now();
    const std::size_t m = slice.size();
    const double t_exp = slice.expiry;
    const double atm_vol = detail::estimate_atm_vol(slice);
    const double w_atm = std::max(1e-5, atm_vol * atm_vol * t_exp);

    const std::vector<double> raw_weights = compute_slice_weights(slice, config.weighting);
    std::vector<double> k_obs(m);
    std::vector<double> sqrt_w(m);
    for (std::size_t i = 0; i < m; ++i) {
        k_obs[i] = std::log(slice.strikes[i] / slice.forward);
        sqrt_w[i] = std::sqrt(std::max(1e-12, raw_weights[i]));
    }
    const bool use_corridor =
        (config.weighting == WeightingScheme::BidAskCorridor && slice.has_bid_ask());
    const std::vector<double> k_arb_grid =
        detail::make_k_grid(config.k_min, config.k_max, config.arbitrage_grid_points);

    std::vector<SviParams> starts;
    if (initial_guess != nullptr && initial_guess->is_valid()) {
        starts.push_back(*initial_guess);
    }
    auto make_svi_start = [&](double b_val, double rho_val, double m_val, double sigma_val) {
        const double s_rho = std::sqrt(1.0 - rho_val * rho_val);
        const double v_min = std::max(1e-5, w_atm * 0.7);
        const double a_val = v_min - b_val * sigma_val * s_rho;
        return SviParams{a_val, b_val, rho_val, m_val, sigma_val};
    };

    if (starts.empty() || config.multi_start) {
        const double b_init = std::clamp(w_atm * 2.5, 0.02, 0.45);
        starts.push_back(make_svi_start(b_init, -0.45, 0.0, 0.12));
        if (config.multi_start) {
            starts.push_back(make_svi_start(b_init * 1.4, -0.70, 0.05, 0.10));
            starts.push_back(make_svi_start(b_init * 0.8, 0.00, 0.0, 0.18));
            starts.push_back(make_svi_start(b_init, 0.25, -0.05, 0.15));
        }
    }

    const std::vector<double> lo{1e-6, 1e-5, -0.995, -2.0, 1e-3};
    const std::vector<double> hi{5.0, 1.995, 0.995, 2.0, 2.5};
    std::array<double, 5> g_grad_scratch{};

    auto run_svi_opt = [&](const std::vector<double>& x0,
                           double bfly_pen) -> std::pair<OptimizationResult, SviParams> {
        const bool with_pen = config.enforce_butterfly_arbitrage && bfly_pen > 0.0;
        const std::size_t n_fit = use_corridor ? (2 * m) : m;
        const std::size_t n_arb = with_pen ? k_arb_grid.size() : 0;
        const std::size_t n_res = n_fit + (with_pen ? (1 + n_arb) : 0);
        const double sqrt_pen = std::sqrt(std::max(0.0, bfly_pen));
        const double mid_scale = use_corridor ? 0.25 : 1.0;

        auto res_fn = [&](const std::vector<double>& x, std::vector<double>& r) {
            r.assign(n_res, 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                const detail::SviVminJet jet = detail::eval_svi_vmin_jet(k_obs[i], x);
                const double vol = std::sqrt(std::max(1e-12, jet.w) / t_exp);
                r[i] = mid_scale * sqrt_w[i] * (vol - slice.market_vols[i]);
                if (use_corridor) {
                    if (vol < slice.bid_vols[i]) {
                        r[m + i] = 2.0 * sqrt_w[i] * (vol - slice.bid_vols[i]);
                    } else if (vol > slice.ask_vols[i]) {
                        r[m + i] = 2.0 * sqrt_w[i] * (vol - slice.ask_vols[i]);
                    }
                }
            }
            if (with_pen) {
                const double wing = x[1] * (1.0 + std::abs(x[2]));
                if (wing > 1.98) {
                    r[n_fit] = sqrt_pen * (wing - 1.98);
                }
                for (std::size_t q = 0; q < n_arb; ++q) {
                    const detail::SviVminJet jet = detail::eval_svi_vmin_jet(k_arb_grid[q], x);
                    const double g =
                        total_variance_butterfly_g(k_arb_grid[q], jet.w, jet.dw_dk, jet.d2w_dk2);
                    if (g < 1e-4) {
                        r[n_fit + 1 + q] = sqrt_pen * (1e-4 - g);
                    }
                }
            }
        };

        auto jac_fn = [&](const std::vector<double>& x, std::vector<double>& jac) {
            jac.assign(n_res * 5, 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                const detail::SviVminJet jet = detail::eval_svi_vmin_jet(k_obs[i], x);
                const double vol = std::sqrt(std::max(1e-12, jet.w) / t_exp);
                const double dvol_dw = 0.5 / (t_exp * vol);
                const double scale = mid_scale * sqrt_w[i] * dvol_dw;
                for (std::size_t c = 0; c < 5; ++c) {
                    jac[i * 5 + c] = scale * jet.dw_dx[c];
                }
                if (use_corridor && (vol < slice.bid_vols[i] || vol > slice.ask_vols[i])) {
                    const double c_scale = 2.0 * sqrt_w[i] * dvol_dw;
                    for (std::size_t c = 0; c < 5; ++c) {
                        jac[(m + i) * 5 + c] = c_scale * jet.dw_dx[c];
                    }
                }
            }
            if (with_pen) {
                const double wing = x[1] * (1.0 + std::abs(x[2]));
                if (wing > 1.98) {
                    jac[n_fit * 5 + 1] = sqrt_pen * (1.0 + std::abs(x[2]));
                    jac[n_fit * 5 + 2] = sqrt_pen * x[1] * (x[2] >= 0.0 ? 1.0 : -1.0);
                }
                for (std::size_t q = 0; q < n_arb; ++q) {
                    const double k = k_arb_grid[q];
                    const detail::SviVminJet jet = detail::eval_svi_vmin_jet(k, x);
                    const double g = total_variance_butterfly_g(k, jet.w, jet.dw_dk, jet.d2w_dk2);
                    if (g < 1e-4 && jet.w > 1e-12) {
                        detail::butterfly_g_gradient_vmin(k, jet, g_grad_scratch);
                        const std::size_t row = n_fit + 1 + q;
                        for (std::size_t c = 0; c < 5; ++c) {
                            jac[row * 5 + c] = -sqrt_pen * g_grad_scratch[c];
                        }
                    }
                }
            }
        };

        const OptimizationResult opt = detail::run_lsq_with_optimizer(
            config.optimizer, res_fn, jac_fn, x0, lo, hi, config.max_iterations, config.tol);
        return {opt, detail::svi_from_vmin_vec(opt.x)};
    };

    CalibrationResult best;
    best.weighted_rmse = std::numeric_limits<double>::infinity();
    best.rmse = std::numeric_limits<double>::infinity();
    best.model_name = "SVI";
    std::size_t total_evals = 0;
    std::size_t total_iters = 0;
    std::vector<double> x0(5, 0.0);

    for (const auto& start : starts) {
        detail::svi_to_vmin_vec(start, x0);

        auto [opt, p_opt] = run_svi_opt(x0, 0.0);
        total_evals += opt.function_evals;
        total_iters += opt.iterations;

        if (config.enforce_butterfly_arbitrage && config.butterfly_penalty > 0.0) {
            auto rep = check_butterfly_arbitrage(p_opt, t_exp, slice.forward, config.k_min,
                                                 config.k_max, config.arbitrage_grid_points);
            if (!rep.is_arbitrage_free) {
                double pen = config.butterfly_penalty;
                for (int stage = 0; stage < 3; ++stage) {
                    auto [opt_p, p_repaired] = run_svi_opt(opt.x, pen);
                    total_evals += opt_p.function_evals;
                    total_iters += opt_p.iterations;
                    opt = opt_p;
                    p_opt = p_repaired;
                    auto rep_after =
                        check_butterfly_arbitrage(p_opt, t_exp, slice.forward, config.k_min,
                                                  config.k_max, config.arbitrage_grid_points);
                    if (rep_after.is_arbitrage_free) {
                        break;
                    }
                    pen *= 10.0;
                }
            }
        }

        const std::vector<double> fitted =
            svi_implied_vols(slice.strikes, slice.forward, t_exp, p_opt);
        CalibrationResult cand;
        cand.converged = opt.converged;
        cand.objective_value = opt.final_cost;
        cand.grad_norm = opt.grad_norm;
        cand.model_name = "SVI";
        cand.status_message = opt.status_message;
        cand.svi_params = p_opt;
        cand.parameters = {p_opt.a, p_opt.b, p_opt.rho, p_opt.m, p_opt.sigma};
        cand.fitted_vols = fitted;
        detail::compute_slice_metrics(slice, fitted, raw_weights, cand);

        const bool p_arb_free =
            !config.enforce_butterfly_arbitrage ||
            check_butterfly_arbitrage(p_opt, t_exp, slice.forward, config.k_min, config.k_max,
                                      config.arbitrage_grid_points)
                .is_arbitrage_free;
        const bool best_arb_free =
            !config.enforce_butterfly_arbitrage ||
            (best.weighted_rmse < std::numeric_limits<double>::infinity() &&
             check_butterfly_arbitrage(best.svi_params, t_exp, slice.forward, config.k_min,
                                       config.k_max, config.arbitrage_grid_points)
                 .is_arbitrage_free);

        const bool better =
            (p_arb_free && !best_arb_free) ||
            (p_arb_free == best_arb_free && cand.weighted_rmse < best.weighted_rmse);
        if (better) {
            best = std::move(cand);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    best.iterations = total_iters;
    best.function_evals = total_evals;
    best.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return best;
}

MultiExpiryCalibrationResult calibrate_svi_surface(const std::vector<SmileSlice>& slices,
                                                   const SviCalibrationConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    const std::vector<SmileSlice> sorted = detail::validate_and_sort_slices(slices);
    const std::size_t nt = sorted.size();

    MultiExpiryCalibrationResult result;
    result.model_name = "SVI";
    result.all_converged = true;
    result.expiries.reserve(nt);
    result.forwards.reserve(nt);
    result.svi_slices.reserve(nt);
    result.slice_results.reserve(nt);

    std::vector<std::vector<double>> all_weights(nt);
    for (std::size_t i = 0; i < nt; ++i) {
        all_weights[i] = compute_slice_weights(sorted[i], config.weighting);
        const SviParams* warm = nullptr;
        SviParams warm_buf;
        if (i > 0) {
            const double t_ratio = sorted[i].expiry / sorted[i - 1].expiry;
            warm_buf = result.svi_slices.back();
            warm_buf.a *= t_ratio;
            warm_buf.b *= std::sqrt(t_ratio);
            warm = &warm_buf;
        }
        CalibrationResult slice_res = calibrate_svi_slice(sorted[i], config, warm);
        result.all_converged = result.all_converged && slice_res.converged;
        result.total_iterations += slice_res.iterations;

        result.expiries.push_back(sorted[i].expiry);
        result.forwards.push_back(sorted[i].forward);
        result.svi_slices.push_back(slice_res.svi_params);
        result.slice_results.push_back(std::move(slice_res));
    }

    result.arbitrage_report =
        check_surface_arbitrage(result.expiries, result.forwards, result.svi_slices, config.k_min,
                                config.k_max, config.arbitrage_grid_points);

    if (nt > 1 && config.enforce_calendar_arbitrage && !result.arbitrage_report.is_arbitrage_free) {
        const std::size_t n_dim = 5 * nt;
        std::vector<double> x_joint(n_dim, 0.0);
        std::vector<double> lo(n_dim, 0.0);
        std::vector<double> hi(n_dim, 0.0);
        for (std::size_t i = 0; i < nt; ++i) {
            detail::svi_to_vmin_vec(result.svi_slices[i], std::span<double>{&x_joint[5 * i], 5});
            lo[5 * i + 0] = 1e-6;
            hi[5 * i + 0] = 5.0;
            lo[5 * i + 1] = 1e-5;
            hi[5 * i + 1] = 1.995;
            lo[5 * i + 2] = -0.995;
            hi[5 * i + 2] = 0.995;
            lo[5 * i + 3] = -2.0;
            hi[5 * i + 3] = 2.0;
            lo[5 * i + 4] = 1e-3;
            hi[5 * i + 4] = 2.5;
        }

        std::vector<std::vector<double>> obs_k(nt);
        for (std::size_t i = 0; i < nt; ++i) {
            obs_k[i].resize(sorted[i].size());
            for (std::size_t j = 0; j < sorted[i].size(); ++j) {
                obs_k[i][j] = std::log(sorted[i].strikes[j] / sorted[i].forward);
            }
        }

        const std::vector<double> k_arb = detail::make_k_grid(
            config.k_min, config.k_max, std::max<std::size_t>(81, config.arbitrage_grid_points));

        double cal_pen = std::max(1.0, config.calendar_penalty);
        double bfly_pen =
            config.enforce_butterfly_arbitrage ? std::max(1.0, config.butterfly_penalty) : 0.0;
        std::array<double, 5> g_grad_scratch{};

        for (int stage = 0; stage < 4; ++stage) {
            auto obj_grad = [&](const std::vector<double>& x, std::vector<double>& g) -> double {
                g.assign(n_dim, 0.0);
                double loss = 0.0;

                for (std::size_t i = 0; i < nt; ++i) {
                    const std::span<const double> xi(&x[5 * i], 5);
                    double* gi = &g[5 * i];
                    const double t_exp = sorted[i].expiry;
                    for (std::size_t j = 0; j < sorted[i].size(); ++j) {
                        const detail::SviVminJet jet = detail::eval_svi_vmin_jet(obs_k[i][j], xi);
                        const double vol = std::sqrt(std::max(1e-12, jet.w) / t_exp);
                        const double diff = vol - sorted[i].market_vols[j];
                        const double w_obs = all_weights[i][j];
                        loss += 0.5 * w_obs * diff * diff;
                        const double dvol_dw = 0.5 / (t_exp * vol);
                        const double factor = w_obs * diff * dvol_dw;
                        for (std::size_t c = 0; c < 5; ++c) {
                            gi[c] += factor * jet.dw_dx[c];
                        }
                    }

                    if (bfly_pen > 0.0) {
                        const double b_val = xi[1];
                        const double rho_val = xi[2];
                        const double wing = b_val * (1.0 + std::abs(rho_val));
                        if (wing > 1.98) {
                            const double viol = wing - 1.98;
                            loss += 0.5 * bfly_pen * viol * viol;
                            gi[1] += bfly_pen * viol * (1.0 + std::abs(rho_val));
                            gi[2] += bfly_pen * viol * b_val * (rho_val >= 0.0 ? 1.0 : -1.0);
                        }
                    }
                }

                for (std::size_t q = 0; q < k_arb.size(); ++q) {
                    const double k = k_arb[q];
                    detail::SviVminJet prev_jet;
                    for (std::size_t i = 0; i < nt; ++i) {
                        const detail::SviVminJet curr_jet =
                            detail::eval_svi_vmin_jet(k, std::span<const double>(&x[5 * i], 5));
                        if (bfly_pen > 0.0) {
                            const double g_val = total_variance_butterfly_g(
                                k, curr_jet.w, curr_jet.dw_dk, curr_jet.d2w_dk2);
                            constexpr double g_margin = 1e-4;
                            if (g_val < g_margin && curr_jet.w > 1e-12) {
                                const double viol = g_margin - g_val;
                                loss += 0.5 * bfly_pen * viol * viol;
                                detail::butterfly_g_gradient_vmin(k, curr_jet, g_grad_scratch);
                                for (std::size_t c = 0; c < 5; ++c) {
                                    g[5 * i + c] += -bfly_pen * viol * g_grad_scratch[c];
                                }
                            }
                        }
                        if (i > 0) {
                            constexpr double cal_margin = 1e-4;
                            const double viol = prev_jet.w - curr_jet.w + cal_margin;
                            if (viol > 0.0) {
                                loss += 0.5 * cal_pen * viol * viol;
                                for (std::size_t c = 0; c < 5; ++c) {
                                    g[5 * (i - 1) + c] += cal_pen * viol * prev_jet.dw_dx[c];
                                    g[5 * i + c] -= cal_pen * viol * curr_jet.dw_dx[c];
                                }
                            }
                        }
                        prev_jet = curr_jet;
                    }
                }
                return loss;
            };

            LbfgsOptions opts;
            opts.max_iterations = std::max<std::size_t>(300, config.max_iterations);
            opts.grad_tol = std::max(1e-8, config.tol);
            const OptimizationResult opt = solve_lbfgs_b(obj_grad, x_joint, lo, hi, opts);
            x_joint = opt.x;
            result.total_iterations += opt.iterations;

            for (std::size_t i = 0; i < nt; ++i) {
                result.svi_slices[i] =
                    detail::svi_from_vmin_vec(std::span<const double>(&x_joint[5 * i], 5));
            }
            result.arbitrage_report =
                check_surface_arbitrage(result.expiries, result.forwards, result.svi_slices,
                                        config.k_min, config.k_max, config.arbitrage_grid_points);

            if (result.arbitrage_report.is_arbitrage_free) {
                result.all_converged = opt.converged;
                break;
            }
            cal_pen *= 10.0;
            bfly_pen *= 5.0;
        }
    }

    for (std::size_t i = 0; i < nt; ++i) {
        const SviParams& p = result.svi_slices[i];
        auto& sr = result.slice_results[i];
        sr.svi_params = p;
        sr.parameters = {p.a, p.b, p.rho, p.m, p.sigma};
        sr.fitted_vols =
            svi_implied_vols(sorted[i].strikes, sorted[i].forward, sorted[i].expiry, p);
        detail::compute_slice_metrics(sorted[i], sr.fitted_vols, all_weights[i], sr);
    }

    detail::aggregate_surface_metrics(sorted, all_weights, result);
    result.arbitrage_free = result.arbitrage_report.is_arbitrage_free;

    const auto t_end = std::chrono::steady_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

} // namespace volsurf
