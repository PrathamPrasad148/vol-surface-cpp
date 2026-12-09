#include "volsurf/calibration.hpp"
#include "volsurf/detail/calibration_common.hpp"
#include "volsurf/detail/math_constants.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace volsurf {
namespace detail {

double estimate_atm_vol(const SmileSlice& slice) {
    const std::size_t n = slice.size();
    if (n == 1) {
        return slice.market_vols[0];
    }

    const double f = slice.forward;
    if (std::is_sorted(slice.strikes.begin(), slice.strikes.end())) {
        if (f <= slice.strikes.front()) {
            return slice.market_vols.front();
        }
        if (f >= slice.strikes.back()) {
            return slice.market_vols.back();
        }
        const auto it = std::upper_bound(slice.strikes.begin(), slice.strikes.end(), f);
        const std::size_t hi = static_cast<std::size_t>(it - slice.strikes.begin());
        const std::size_t lo = hi - 1;
        const double t =
            (f - slice.strikes[lo]) / std::max(1e-15, slice.strikes[hi] - slice.strikes[lo]);
        return slice.market_vols[lo] + t * (slice.market_vols[hi] - slice.market_vols[lo]);
    }

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return slice.strikes[a] < slice.strikes[b]; });
    if (f <= slice.strikes[order.front()]) {
        return slice.market_vols[order.front()];
    }
    if (f >= slice.strikes[order.back()]) {
        return slice.market_vols[order.back()];
    }
    for (std::size_t i = 1; i < n; ++i) {
        const double k0 = slice.strikes[order[i - 1]];
        const double k1 = slice.strikes[order[i]];
        if (f >= k0 && f <= k1) {
            const double t = (f - k0) / std::max(1e-15, k1 - k0);
            return slice.market_vols[order[i - 1]] +
                   t * (slice.market_vols[order[i]] - slice.market_vols[order[i - 1]]);
        }
    }
    return slice.market_vols[order[n / 2]];
}

void compute_slice_metrics(const SmileSlice& slice, std::span<const double> fitted,
                           std::span<const double> weights, CalibrationResult& out) {
    const std::size_t n = fitted.size();
    out.residuals.resize(n);
    double sum_sq = 0.0;
    double w_sum_sq = 0.0;
    double w_total = 0.0;
    double max_abs = 0.0;
    std::size_t hits = 0;
    const bool has_ba = slice.has_bid_ask();

    for (std::size_t i = 0; i < n; ++i) {
        const double diff = fitted[i] - slice.market_vols[i];
        out.residuals[i] = diff;
        sum_sq += diff * diff;
        const double wi = (i < weights.size()) ? weights[i] : 1.0;
        w_sum_sq += wi * diff * diff;
        w_total += wi;
        max_abs = std::max(max_abs, std::abs(diff));
        if (has_ba && fitted[i] >= slice.bid_vols[i] - 1e-6 &&
            fitted[i] <= slice.ask_vols[i] + 1e-6) {
            ++hits;
        }
    }

    out.rmse = std::sqrt(sum_sq / static_cast<double>(std::max<std::size_t>(1, n)));
    out.weighted_rmse = std::sqrt(w_sum_sq / std::max(1e-15, w_total));
    out.max_abs_error = max_abs;
    out.has_bid_ask = has_ba;
    out.bid_ask_hit_rate = has_ba ? (static_cast<double>(hits) / static_cast<double>(n)) : 0.0;
}

void aggregate_surface_metrics(std::span<const SmileSlice> sorted,
                               std::span<const std::vector<double>> slice_weights,
                               MultiExpiryCalibrationResult& result) {
    double sq_sum = 0.0;
    double w_sq_sum = 0.0;
    double w_sum = 0.0;
    std::size_t total_obs = 0;
    std::size_t total_hits = 0;
    std::size_t total_ba_obs = 0;
    result.max_abs_error = 0.0;

    for (std::size_t i = 0; i < sorted.size(); ++i) {
        const auto& sr = result.slice_results[i];
        result.max_abs_error = std::max(result.max_abs_error, sr.max_abs_error);
        const bool has_ba = sorted[i].has_bid_ask();
        for (std::size_t j = 0; j < sorted[i].size(); ++j) {
            const double r = sr.residuals[j];
            const double w = slice_weights[i][j];
            sq_sum += r * r;
            w_sq_sum += w * r * r;
            w_sum += w;
            ++total_obs;
            if (has_ba) {
                ++total_ba_obs;
                if (sr.fitted_vols[j] >= sorted[i].bid_vols[j] - 1e-6 &&
                    sr.fitted_vols[j] <= sorted[i].ask_vols[j] + 1e-6) {
                    ++total_hits;
                }
            }
        }
    }

    result.total_rmse =
        std::sqrt(sq_sum / static_cast<double>(std::max<std::size_t>(1, total_obs)));
    result.weighted_rmse = std::sqrt(w_sq_sum / std::max(1e-15, w_sum));
    result.has_bid_ask = (total_ba_obs > 0);
    result.bid_ask_hit_rate =
        (total_ba_obs > 0) ? (static_cast<double>(total_hits) / static_cast<double>(total_ba_obs))
                           : 0.0;
}

std::vector<double> make_k_grid(double k_min, double k_max, std::size_t n) {
    const std::size_t count = std::max<std::size_t>(5, n);
    std::vector<double> g(count);
    const double step = (k_max - k_min) / static_cast<double>(count - 1);
    for (std::size_t i = 0; i < count; ++i) {
        g[i] = k_min + static_cast<double>(i) * step;
    }
    g.back() = k_max;
    return g;
}

std::vector<SmileSlice> validate_and_sort_slices(std::span<const SmileSlice> slices) {
    if (slices.empty()) {
        throw std::invalid_argument("Surface slices cannot be empty");
    }
    std::vector<SmileSlice> sorted(slices.begin(), slices.end());
    for (const auto& s : sorted) {
        if (!s.is_valid()) {
            throw std::invalid_argument("Invalid SmileSlice in surface calibration");
        }
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const SmileSlice& a, const SmileSlice& b) { return a.expiry < b.expiry; });
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i].expiry <= sorted[i - 1].expiry) {
            throw std::invalid_argument("Surface calibration requires distinct positive expiries");
        }
    }
    return sorted;
}

OptimizationResult run_lsq_with_optimizer(OptimizerType optimizer, const ResidualFunc& res_fn,
                                          const JacobianFunc& jac_fn, const std::vector<double>& x0,
                                          const std::vector<double>& lo,
                                          const std::vector<double>& hi, std::size_t max_iterations,
                                          double tol) {
    if (optimizer == OptimizerType::LevenbergMarquardt) {
        LmOptions lm_opts;
        lm_opts.max_iterations = max_iterations;
        lm_opts.grad_tol = tol;
        lm_opts.step_tol = tol;
        lm_opts.cost_tol = tol * 1e-2;
        return solve_levenberg_marquardt(res_fn, jac_fn, x0, lo, hi, lm_opts);
    }

    const std::size_t n_dim = x0.size();
    std::vector<double> r_buf;
    std::vector<double> jac_buf;
    std::vector<double> x_tmp_buf(n_dim, 0.0);
    std::vector<double> rp_buf;
    std::vector<double> rm_buf;

    auto obj_grad = [&](const std::vector<double>& x, std::vector<double>& g) -> double {
        res_fn(x, r_buf);
        const std::size_t m = r_buf.size();
        g.assign(n_dim, 0.0);
        if (jac_fn) {
            jac_fn(x, jac_buf);
            for (std::size_t i = 0; i < m; ++i) {
                const double ri = r_buf[i];
                const double* jrow = &jac_buf[i * n_dim];
                for (std::size_t c = 0; c < n_dim; ++c) {
                    g[c] += jrow[c] * ri;
                }
            }
        } else {
            std::copy(x.begin(), x.end(), x_tmp_buf.begin());
            constexpr double h = 1e-6;
            for (std::size_t c = 0; c < n_dim; ++c) {
                const double xp = std::min(hi[c], x[c] + h);
                const double xm = std::max(lo[c], x[c] - h);
                x_tmp_buf[c] = xp;
                res_fn(x_tmp_buf, rp_buf);
                x_tmp_buf[c] = xm;
                res_fn(x_tmp_buf, rm_buf);
                const double denom = std::max(1e-12, xp - xm);
                for (std::size_t i = 0; i < m; ++i) {
                    g[c] += ((rp_buf[i] - rm_buf[i]) / denom) * r_buf[i];
                }
                x_tmp_buf[c] = x[c];
            }
        }
        double cost = 0.0;
        for (double ri : r_buf) {
            cost += 0.5 * ri * ri;
        }
        return cost;
    };

    LbfgsOptions lbfgs_opts;
    lbfgs_opts.max_iterations = max_iterations;
    lbfgs_opts.grad_tol = tol;
    return solve_lbfgs_b(obj_grad, x0, lo, hi, lbfgs_opts);
}

} // namespace detail

std::vector<double> compute_slice_weights(const SmileSlice& slice, WeightingScheme scheme) {
    if (!slice.is_valid()) {
        throw std::invalid_argument("compute_slice_weights: invalid SmileSlice");
    }
    const std::size_t n = slice.size();
    std::vector<double> weights(n, 1.0);

    if (scheme == WeightingScheme::Uniform) {
        return weights;
    }

    if (scheme == WeightingScheme::VegaWeighted) {
        const double sqrt_t = std::sqrt(slice.expiry);
        double max_v = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double std_dev = std::max(1e-6, slice.market_vols[i] * sqrt_t);
            const double d1 =
                (std::log(slice.forward / slice.strikes[i]) + 0.5 * std_dev * std_dev) / std_dev;
            const double vega = slice.discount_factor * slice.forward * detail::kInvSqrt2Pi *
                                std::exp(-0.5 * d1 * d1) * sqrt_t;
            weights[i] = vega;
            max_v = std::max(max_v, vega);
        }
        const double floor_v = std::max(1e-12, 1e-4 * max_v);
        for (double& w : weights) {
            w = std::max(w, floor_v);
        }
    } else {
        if (slice.has_bid_ask()) {
            for (std::size_t i = 0; i < n; ++i) {
                const double spread = std::max(1e-4, slice.ask_vols[i] - slice.bid_vols[i]);
                weights[i] = 1.0 / (spread * spread);
            }
        } else if (slice.weights.size() == n) {
            for (std::size_t i = 0; i < n; ++i) {
                weights[i] = std::max(1e-6, slice.weights[i]);
            }
        }
    }

    const double mean_w =
        std::accumulate(weights.begin(), weights.end(), 0.0) / static_cast<double>(n);
    if (mean_w > 0.0) {
        for (double& w : weights) {
            w /= mean_w;
        }
    }
    return weights;
}

SurfaceGrid evaluate_surface_grid(const MultiExpiryCalibrationResult& surface,
                                  const std::vector<double>& strikes, double risk_free_rate,
                                  double dividend_yield) {
    if (surface.expiries.empty() || surface.forwards.size() != surface.expiries.size() ||
        strikes.empty()) {
        throw std::invalid_argument("evaluate_surface_grid: invalid surface or empty strikes");
    }

    SurfaceGrid grid;
    grid.expiries = surface.expiries;
    grid.forwards = surface.forwards;
    grid.strikes = strikes;
    grid.risk_free_rate = risk_free_rate;
    grid.dividend_yield = dividend_yield;

    const std::size_t nt = surface.expiries.size();
    const std::size_t nk = strikes.size();
    grid.implied_vols.reserve(nt * nk);

    if (surface.model_name == "SABR" && surface.sabr_slices.size() == nt) {
        for (std::size_t i = 0; i < nt; ++i) {
            const auto vols = sabr_implied_vols(strikes, surface.forwards[i], surface.expiries[i],
                                                surface.sabr_slices[i]);
            grid.implied_vols.insert(grid.implied_vols.end(), vols.begin(), vols.end());
        }
    } else if ((surface.model_name == "SVI" || surface.model_name == "SSVI") &&
               surface.svi_slices.size() == nt) {
        for (std::size_t i = 0; i < nt; ++i) {
            const auto vols = svi_implied_vols(strikes, surface.forwards[i], surface.expiries[i],
                                               surface.svi_slices[i]);
            grid.implied_vols.insert(grid.implied_vols.end(), vols.begin(), vols.end());
        }
    } else {
        throw std::invalid_argument(
            "evaluate_surface_grid: unsupported or incomplete calibration result");
    }

    grid.sync_variances_from_vols();
    return grid;
}

std::vector<DeskSmileSummary>
compute_surface_desk_summaries(const MultiExpiryCalibrationResult& surface, double risk_free_rate) {
    const std::size_t nt = surface.expiries.size();
    if (nt == 0 || surface.forwards.size() != nt) {
        throw std::invalid_argument("compute_surface_desk_summaries: invalid surface");
    }

    std::vector<DeskSmileSummary> summaries;
    summaries.reserve(nt);
    for (std::size_t i = 0; i < nt; ++i) {
        const double t = surface.expiries[i];
        const double f = surface.forwards[i];
        const double df = std::exp(-risk_free_rate * t);

        std::function<double(double)> vol_fn;
        if (surface.model_name == "SABR" && surface.sabr_slices.size() == nt) {
            const SabrParams p = surface.sabr_slices[i];
            vol_fn = [f, t, p](double k) { return sabr_implied_vol(k, f, t, p); };
        } else if (surface.model_name == "SSVI" && surface.ssvi_params.theta.size() == nt) {
            const double th = surface.ssvi_params.theta[i];
            const double rho = surface.ssvi_params.rho;
            const double eta = surface.ssvi_params.eta;
            const double gamma = surface.ssvi_params.gamma;
            vol_fn = [f, t, th, rho, eta, gamma](double k) {
                return ssvi_implied_vol(std::log(k / f), t, th, rho, eta, gamma);
            };
        } else if (surface.svi_slices.size() == nt) {
            const SviParams p = surface.svi_slices[i];
            vol_fn = [f, t, p](double k) { return svi_implied_vol(std::log(k / f), t, p); };
        } else {
            throw std::invalid_argument(
                "compute_surface_desk_summaries: unsupported surface model");
        }
        summaries.push_back(compute_desk_smile_summary(f, t, vol_fn, df));
    }
    return summaries;
}

} // namespace volsurf
