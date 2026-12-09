#include "volsurf/calibration.hpp"
#include "volsurf/detail/calibration_common.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace volsurf {

CalibrationResult calibrate_sabr_slice(const SmileSlice& slice, const SabrCalibrationConfig& config,
                                       const SabrParams* initial_guess) {
    if (!slice.is_valid()) {
        throw std::invalid_argument("calibrate_sabr_slice: invalid SmileSlice");
    }
    if (!std::isfinite(config.beta) || config.beta < 0.0 || config.beta > 1.0 ||
        !std::isfinite(config.shift) || config.shift < 0.0) {
        throw std::invalid_argument("calibrate_sabr_slice: invalid beta or shift in config");
    }
    if (slice.forward + config.shift <= 0.0) {
        throw std::invalid_argument("calibrate_sabr_slice: forward + shift must be positive");
    }
    for (double k : slice.strikes) {
        if (k + config.shift <= 0.0) {
            throw std::invalid_argument(
                "calibrate_sabr_slice: all strikes + shift must be positive");
        }
    }

    const auto t_start = std::chrono::steady_clock::now();
    const std::size_t m = slice.size();
    const double atm_vol = detail::estimate_atm_vol(slice);
    const double f_shifted = slice.forward + config.shift;

    const std::vector<double> raw_weights = compute_slice_weights(slice, config.weighting);
    std::vector<double> sqrt_w(m);
    for (std::size_t i = 0; i < m; ++i) {
        sqrt_w[i] = std::sqrt(std::max(1e-12, raw_weights[i]));
    }
    const bool use_corridor =
        (config.weighting == WeightingScheme::BidAskCorridor && slice.has_bid_ask());
    const std::size_t n_res = use_corridor ? (2 * m) : m;

    std::vector<SabrParams> starts;
    if (initial_guess != nullptr && initial_guess->is_valid()) {
        starts.push_back(*initial_guess);
    }
    auto make_start = [&](double beta_val, double rho_val, double nu_val) {
        SabrParams p;
        p.beta = beta_val;
        p.rho = rho_val;
        p.nu = nu_val;
        p.shift = config.shift;
        p.alpha = sabr_solve_alpha_from_atm(atm_vol, slice.forward, slice.expiry, beta_val, rho_val,
                                            nu_val, config.shift);
        return p;
    };

    if (starts.empty() || config.multi_start) {
        starts.push_back(make_start(config.beta, -0.35, 0.45));
        if (config.multi_start) {
            starts.push_back(make_start(config.beta, -0.70, 0.75));
            starts.push_back(make_start(config.beta, 0.00, 0.35));
            starts.push_back(make_start(config.beta, 0.35, 0.50));
        }
    }

    const double alpha_max = std::max(5.0, 10.0 * atm_vol * std::pow(f_shifted, 1.0 - config.beta));
    std::vector<double> x0;
    std::vector<double> lo;
    std::vector<double> hi;
    if (config.use_atm_alpha_solver && !config.calibrate_beta) {
        lo = {-0.999, 1e-5};
        hi = {0.999, 5.0};
        x0.resize(2);
    } else if (config.calibrate_beta) {
        lo = {1e-5, 0.0, -0.999, 1e-5};
        hi = {alpha_max, 1.0, 0.999, 5.0};
        x0.resize(4);
    } else {
        lo = {1e-5, -0.999, 1e-5};
        hi = {alpha_max, 0.999, 5.0};
        x0.resize(3);
    }

    CalibrationResult best;
    best.weighted_rmse = std::numeric_limits<double>::infinity();
    best.rmse = std::numeric_limits<double>::infinity();
    best.model_name = "SABR";
    std::size_t total_evals = 0;
    std::size_t total_iters = 0;

    for (const auto& start : starts) {
        if (config.use_atm_alpha_solver && !config.calibrate_beta) {
            x0[0] = start.rho;
            x0[1] = start.nu;
        } else if (config.calibrate_beta) {
            x0[0] = start.alpha;
            x0[1] = start.beta;
            x0[2] = start.rho;
            x0[3] = start.nu;
        } else {
            x0[0] = start.alpha;
            x0[1] = start.rho;
            x0[2] = start.nu;
        }

        auto to_params = [&](std::span<const double> x) -> SabrParams {
            SabrParams p;
            p.shift = config.shift;
            if (config.use_atm_alpha_solver && !config.calibrate_beta) {
                p.beta = config.beta;
                p.rho = x[0];
                p.nu = x[1];
                p.alpha = sabr_solve_alpha_from_atm(atm_vol, slice.forward, slice.expiry, p.beta,
                                                    p.rho, p.nu, config.shift);
            } else if (config.calibrate_beta) {
                p.alpha = x[0];
                p.beta = x[1];
                p.rho = x[2];
                p.nu = x[3];
            } else {
                p.alpha = x[0];
                p.beta = config.beta;
                p.rho = x[1];
                p.nu = x[2];
            }
            return p;
        };

        auto res_fn = [&](const std::vector<double>& x, std::vector<double>& r) {
            const SabrParams p = to_params(x);
            r.assign(n_res, 0.0);
            const double mid_scale = use_corridor ? 0.25 : 1.0;
            for (std::size_t i = 0; i < m; ++i) {
                const double v = sabr_implied_vol(slice.strikes[i], slice.forward, slice.expiry, p);
                r[i] = mid_scale * sqrt_w[i] * (v - slice.market_vols[i]);
                if (use_corridor) {
                    if (v < slice.bid_vols[i]) {
                        r[m + i] = 2.0 * sqrt_w[i] * (v - slice.bid_vols[i]);
                    } else if (v > slice.ask_vols[i]) {
                        r[m + i] = 2.0 * sqrt_w[i] * (v - slice.ask_vols[i]);
                    }
                }
            }
        };

        JacobianFunc jac_fn = nullptr;
        if (!(config.use_atm_alpha_solver && !config.calibrate_beta)) {
            jac_fn = [&](const std::vector<double>& x, std::vector<double>& jac) {
                const SabrParams p = to_params(x);
                const std::size_t n_dim = x.size();
                jac.assign(n_res * n_dim, 0.0);
                const double mid_scale = use_corridor ? 0.25 : 1.0;
                for (std::size_t i = 0; i < m; ++i) {
                    const SabrJacobian j = sabr_implied_vol_with_jacobian(
                        slice.strikes[i], slice.forward, slice.expiry, p);
                    const double sw = mid_scale * sqrt_w[i];
                    auto write_row = [&](std::size_t row, double scale) {
                        if (config.calibrate_beta) {
                            jac[row * n_dim + 0] = scale * j.d_alpha;
                            jac[row * n_dim + 1] = scale * j.d_beta;
                            jac[row * n_dim + 2] = scale * j.d_rho;
                            jac[row * n_dim + 3] = scale * j.d_nu;
                        } else {
                            jac[row * n_dim + 0] = scale * j.d_alpha;
                            jac[row * n_dim + 1] = scale * j.d_rho;
                            jac[row * n_dim + 2] = scale * j.d_nu;
                        }
                    };
                    write_row(i, sw);
                    if (use_corridor && (j.vol < slice.bid_vols[i] || j.vol > slice.ask_vols[i])) {
                        write_row(m + i, 2.0 * sqrt_w[i]);
                    }
                }
            };
        }

        const OptimizationResult opt = detail::run_lsq_with_optimizer(
            config.optimizer, res_fn, jac_fn, x0, lo, hi, config.max_iterations, config.tol);
        total_evals += opt.function_evals;
        total_iters += opt.iterations;

        const SabrParams p_opt = to_params(opt.x);
        const std::vector<double> fitted =
            sabr_implied_vols(slice.strikes, slice.forward, slice.expiry, p_opt);

        CalibrationResult cand;
        cand.converged = opt.converged;
        cand.objective_value = opt.final_cost;
        cand.grad_norm = opt.grad_norm;
        cand.model_name = "SABR";
        cand.status_message = opt.status_message;
        cand.sabr_params = p_opt;
        cand.parameters = {p_opt.alpha, p_opt.beta, p_opt.rho, p_opt.nu, p_opt.shift};
        cand.fitted_vols = fitted;
        detail::compute_slice_metrics(slice, fitted, raw_weights, cand);

        if (cand.weighted_rmse < best.weighted_rmse) {
            best = std::move(cand);
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    best.iterations = total_iters;
    best.function_evals = total_evals;
    best.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return best;
}

MultiExpiryCalibrationResult calibrate_sabr_surface(const std::vector<SmileSlice>& slices,
                                                    const SabrCalibrationConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    const std::vector<SmileSlice> sorted = detail::validate_and_sort_slices(slices);
    const std::size_t nt = sorted.size();

    MultiExpiryCalibrationResult result;
    result.model_name = "SABR";
    result.all_converged = true;
    result.expiries.reserve(nt);
    result.forwards.reserve(nt);
    result.sabr_slices.reserve(nt);
    result.slice_results.reserve(nt);

    std::vector<std::vector<double>> all_weights(nt);
    for (std::size_t i = 0; i < nt; ++i) {
        all_weights[i] = compute_slice_weights(sorted[i], config.weighting);
        const SabrParams* warm = nullptr;
        SabrParams warm_buf;
        if (i > 0) {
            warm_buf = result.sabr_slices.back();
            const double f_prev = sorted[i - 1].forward + config.shift;
            const double f_curr = sorted[i].forward + config.shift;
            warm_buf.alpha *= std::pow(f_curr / f_prev, 1.0 - warm_buf.beta);
            warm = &warm_buf;
        }

        CalibrationResult slice_res = calibrate_sabr_slice(sorted[i], config, warm);
        result.all_converged = result.all_converged && slice_res.converged;
        result.total_iterations += slice_res.iterations;

        result.expiries.push_back(sorted[i].expiry);
        result.forwards.push_back(sorted[i].forward);
        result.sabr_slices.push_back(slice_res.sabr_params);
        result.slice_results.push_back(std::move(slice_res));
    }

    detail::aggregate_surface_metrics(sorted, all_weights, result);

    double k_min = sorted.front().strikes.front();
    double k_max = sorted.front().strikes.back();
    for (const auto& s : sorted) {
        for (double k : s.strikes) {
            k_min = std::min(k_min, k);
            k_max = std::max(k_max, k);
        }
    }
    constexpr std::size_t n_grid_k = 41;
    std::vector<double> eval_strikes(n_grid_k);
    const double step = (k_max - k_min) / static_cast<double>(n_grid_k - 1);
    for (std::size_t j = 0; j < n_grid_k; ++j) {
        eval_strikes[j] = k_min + static_cast<double>(j) * step;
    }
    const SurfaceGrid grid = evaluate_surface_grid(result, eval_strikes);
    result.arbitrage_report = check_grid_arbitrage(grid);
    result.arbitrage_free = result.arbitrage_report.is_arbitrage_free;

    const auto t_end = std::chrono::steady_clock::now();
    result.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return result;
}

} // namespace volsurf
