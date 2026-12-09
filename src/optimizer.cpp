#include "volsurf/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <span>
#include <stdexcept>

namespace volsurf {
namespace {

void normalize_bounds(std::size_t n, std::span<const double> lower_in,
                      std::span<const double> upper_in, std::vector<double>& lower,
                      std::vector<double>& upper) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (lower_in.empty()) {
        lower.assign(n, -inf);
    } else {
        lower.assign(lower_in.begin(), lower_in.end());
    }
    if (upper_in.empty()) {
        upper.assign(n, inf);
    } else {
        upper.assign(upper_in.begin(), upper_in.end());
    }
    if (lower.size() != n || upper.size() != n) {
        throw std::invalid_argument("Bound vectors must be empty or match dimension of initial_x");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (lower[i] > upper[i]) {
            throw std::invalid_argument("Lower bound exceeds upper bound");
        }
    }
}

void project_box(std::span<double> x, std::span<const double> lower,
                 std::span<const double> upper) noexcept {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = std::clamp(x[i], lower[i], upper[i]);
    }
}

[[nodiscard]] double dot_vec(std::span<const double> a, std::span<const double> b) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

[[nodiscard]] double norm2_vec(std::span<const double> a) noexcept {
    return std::sqrt(dot_vec(a, a));
}

[[nodiscard]] double projected_grad_inf_norm(std::span<const double> x, std::span<const double> g,
                                             std::span<const double> lower,
                                             std::span<const double> upper) noexcept {
    double max_v = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double pg = std::clamp(x[i] - g[i], lower[i], upper[i]) - x[i];
        max_v = std::max(max_v, std::abs(pg));
    }
    return max_v;
}

/// Solve symmetric linear system A * sol = rhs using Cholesky L * L^T with fallback diagonal jitter
/// reusing pre-allocated caller scratch buffers (l_buf of size n*n, y_buf of size n).
[[nodiscard]] bool solve_symmetric_pd(std::size_t n, std::span<const double> a,
                                      std::span<const double> rhs, std::span<double> sol,
                                      std::vector<double>& l_buf,
                                      std::vector<double>& y_buf) noexcept {
    if (n == 0) {
        return true;
    }
    std::fill(sol.begin(), sol.end(), 0.0);
    l_buf.resize(n * n);
    y_buf.resize(n);

    double jitter = 0.0;
    bool factored = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        std::fill(l_buf.begin(), l_buf.end(), 0.0);
        bool ok = true;
        for (std::size_t i = 0; i < n && ok; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double sum = a[i * n + j];
                if (i == j) {
                    sum += jitter;
                }
                for (std::size_t k = 0; k < j; ++k) {
                    sum -= l_buf[i * n + k] * l_buf[j * n + k];
                }
                if (i == j) {
                    if (!(sum > 1e-18)) {
                        ok = false;
                        break;
                    }
                    l_buf[i * n + j] = std::sqrt(sum);
                } else {
                    l_buf[i * n + j] = sum / l_buf[j * n + j];
                }
            }
        }
        if (ok) {
            factored = true;
            break;
        }
        jitter = (jitter == 0.0) ? 1e-10 : jitter * 100.0;
    }

    if (!factored) {
        return false;
    }

    for (std::size_t i = 0; i < n; ++i) {
        double sum = rhs[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= l_buf[i * n + k] * y_buf[k];
        }
        y_buf[i] = sum / l_buf[i * n + i];
    }

    for (std::size_t idx = n; idx > 0; --idx) {
        const std::size_t i = idx - 1;
        double sum = y_buf[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            sum -= l_buf[k * n + i] * sol[k];
        }
        sol[i] = sum / l_buf[i * n + i];
    }
    return true;
}

void compute_fd_jacobian(const ResidualFunc& residual_fn, const std::vector<double>& x,
                         std::span<const double> r_base, std::span<const double> lower,
                         std::span<const double> upper, double fd_step, std::vector<double>& jac,
                         std::vector<double>& x_tmp, std::vector<double>& r_plus,
                         std::vector<double>& r_minus, std::size_t& func_evals) {
    const std::size_t m = r_base.size();
    const std::size_t n = x.size();
    jac.assign(m * n, 0.0);

    std::copy(x.begin(), x.end(), x_tmp.begin());
    r_plus.resize(m);
    r_minus.resize(m);

    for (std::size_t j = 0; j < n; ++j) {
        const double h = fd_step * std::max(1.0, std::abs(x[j]));
        const bool can_plus = (x[j] + h <= upper[j]);
        const bool can_minus = (x[j] - h >= lower[j]);

        if (can_plus && can_minus) {
            x_tmp[j] = x[j] + h;
            residual_fn(x_tmp, r_plus);
            x_tmp[j] = x[j] - h;
            residual_fn(x_tmp, r_minus);
            func_evals += 2;
            const double inv_2h = 1.0 / (2.0 * h);
            for (std::size_t i = 0; i < m; ++i) {
                jac[i * n + j] = (r_plus[i] - r_minus[i]) * inv_2h;
            }
        } else if (can_plus) {
            x_tmp[j] = x[j] + h;
            residual_fn(x_tmp, r_plus);
            ++func_evals;
            const double inv_h = 1.0 / h;
            for (std::size_t i = 0; i < m; ++i) {
                jac[i * n + j] = (r_plus[i] - r_base[i]) * inv_h;
            }
        } else if (can_minus) {
            x_tmp[j] = x[j] - h;
            residual_fn(x_tmp, r_minus);
            ++func_evals;
            const double inv_h = 1.0 / h;
            for (std::size_t i = 0; i < m; ++i) {
                jac[i * n + j] = (r_base[i] - r_minus[i]) * inv_h;
            }
        }
        x_tmp[j] = x[j];
    }
}

} // namespace

OptimizationResult solve_levenberg_marquardt(const ResidualFunc& residual_fn,
                                             const JacobianFunc& jacobian_fn,
                                             const std::vector<double>& initial_x,
                                             const std::vector<double>& lower_bounds,
                                             const std::vector<double>& upper_bounds,
                                             const LmOptions& options) {
    if (!residual_fn) {
        throw std::invalid_argument("solve_levenberg_marquardt: residual_fn is null");
    }
    if (initial_x.empty()) {
        throw std::invalid_argument("solve_levenberg_marquardt: initial_x cannot be empty");
    }

    const std::size_t n = initial_x.size();
    std::vector<double> lower;
    std::vector<double> upper;
    normalize_bounds(n, lower_bounds, upper_bounds, lower, upper);

    OptimizationResult res;
    res.x = initial_x;
    project_box(res.x, lower, upper);

    residual_fn(res.x, res.residuals);
    ++res.function_evals;
    const std::size_t m = res.residuals.size();
    if (m == 0) {
        throw std::invalid_argument("solve_levenberg_marquardt: residual vector is empty");
    }

    double cost = 0.5 * dot_vec(res.residuals, res.residuals);
    if (!std::isfinite(cost)) {
        res.status_message = "Non-finite initial objective";
        return res;
    }

    std::vector<double> jac(m * n, 0.0);
    std::vector<double> fd_x_tmp(n, 0.0);
    std::vector<double> fd_r_plus(m, 0.0);
    std::vector<double> fd_r_minus(m, 0.0);
    std::vector<double> chol_l(n * n, 0.0);
    std::vector<double> chol_y(n, 0.0);
    auto evaluate_jac = [&](const std::vector<double>& x_val, const std::vector<double>& r_val) {
        if (jacobian_fn) {
            jacobian_fn(x_val, jac);
            ++res.jacobian_evals;
        } else {
            compute_fd_jacobian(residual_fn, x_val, r_val, lower, upper, options.fd_step, jac,
                                fd_x_tmp, fd_r_plus, fd_r_minus, res.function_evals);
        }
    };

    evaluate_jac(res.x, res.residuals);

    std::vector<double> h_mat(n * n, 0.0);
    std::vector<double> g(n, 0.0);
    std::vector<double> diag_scale(n, 1.0);
    std::vector<double> sys_mat(n * n, 0.0);
    std::vector<double> rhs(n, 0.0);
    std::vector<double> step(n, 0.0);
    std::vector<double> x_cand(n, 0.0);
    std::vector<double> r_cand(m, 0.0);
    std::vector<double> p_actual(n, 0.0);
    std::vector<std::uint8_t> is_active(n, 0);

    auto assemble_normal_eq = [&]() {
        std::fill(h_mat.begin(), h_mat.end(), 0.0);
        std::fill(g.begin(), g.end(), 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            const double ri = res.residuals[i];
            const double* j_row = &jac[i * n];
            for (std::size_t c = 0; c < n; ++c) {
                const double jic = j_row[c];
                g[c] += jic * ri;
                for (std::size_t d = 0; d <= c; ++d) {
                    h_mat[c * n + d] += jic * j_row[d];
                }
            }
        }
        for (std::size_t c = 0; c < n; ++c) {
            for (std::size_t d = 0; d < c; ++d) {
                h_mat[d * n + c] = h_mat[c * n + d];
            }
            diag_scale[c] = std::max(diag_scale[c], std::max(h_mat[c * n + c], 1e-6));
        }
    };

    assemble_normal_eq();
    double lambda = options.initial_lambda;
    double nu_factor = 2.0;

    res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
    if (res.grad_norm <= options.grad_tol) {
        res.converged = true;
        res.final_cost = cost;
        res.status_message = "Converged at initial point (gradient tolerance satisfied)";
        return res;
    }

    for (std::size_t iter = 0; iter < options.max_iterations; ++iter) {
        res.iterations = iter + 1;

        for (std::size_t i = 0; i < n; ++i) {
            const bool at_lo = (res.x[i] <= lower[i] + 1e-12) && (g[i] >= 0.0);
            const bool at_hi = (res.x[i] >= upper[i] - 1e-12) && (g[i] <= 0.0);
            is_active[i] = static_cast<std::uint8_t>(at_lo || at_hi);
        }

        bool accepted = false;
        while (lambda <= options.max_lambda) {
            sys_mat = h_mat;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_active[i] != 0) {
                    for (std::size_t j = 0; j < n; ++j) {
                        sys_mat[i * n + j] = 0.0;
                        sys_mat[j * n + i] = 0.0;
                    }
                    sys_mat[i * n + i] = 1.0;
                    rhs[i] = 0.0;
                } else {
                    sys_mat[i * n + i] += lambda * diag_scale[i];
                    rhs[i] = -g[i];
                }
            }

            if (!solve_symmetric_pd(n, sys_mat, rhs, step, chol_l, chol_y)) {
                lambda = std::min(options.max_lambda, lambda * nu_factor);
                nu_factor *= 2.0;
                if (lambda >= options.max_lambda) {
                    break;
                }
                continue;
            }

            for (std::size_t i = 0; i < n; ++i) {
                x_cand[i] = std::clamp(res.x[i] + step[i], lower[i], upper[i]);
                p_actual[i] = x_cand[i] - res.x[i];
            }

            // Compute quadratic predicted reduction: -g^T p - 0.5 p^T H p
            double hp_dot_p = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                double row_dot = 0.0;
                for (std::size_t j = 0; j < n; ++j) {
                    row_dot += h_mat[i * n + j] * p_actual[j];
                }
                hp_dot_p += p_actual[i] * row_dot;
            }
            const double g_dot_p = dot_vec(g, p_actual);
            double pred_red = -(g_dot_p + 0.5 * hp_dot_p);

            // If heavy bound clipping spoiled the quadratic reduction, fall back to projected
            // gradient scale.
            if (!(pred_red > 0.0)) {
                const double g_free_norm2 = [&]() {
                    double s = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        if (is_active[i] == 0) {
                            s += g[i] * g[i];
                        }
                    }
                    return s;
                }();
                if (g_free_norm2 <= 1e-30) {
                    break;
                }
                const double alpha_sd = 1.0 / (lambda * std::max(1.0, std::sqrt(g_free_norm2)));
                for (std::size_t i = 0; i < n; ++i) {
                    const double dir = (is_active[i] == 0) ? -g[i] : 0.0;
                    x_cand[i] = std::clamp(res.x[i] + alpha_sd * dir, lower[i], upper[i]);
                    p_actual[i] = x_cand[i] - res.x[i];
                }
                pred_red = std::max(1e-30, -dot_vec(g, p_actual));
            }

            const double step_norm = norm2_vec(p_actual);
            const double x_norm = norm2_vec(res.x);
            if (step_norm <= options.step_tol * (x_norm + options.step_tol)) {
                res.converged = true;
                res.final_cost = cost;
                res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
                res.status_message = "Converged (step tolerance satisfied)";
                return res;
            }

            residual_fn(x_cand, r_cand);
            ++res.function_evals;
            const double cost_cand = 0.5 * dot_vec(r_cand, r_cand);
            const double actual_red = cost - cost_cand;
            const double rho =
                std::isfinite(cost_cand) ? (actual_red / std::max(pred_red, 1e-30)) : -1.0;

            if (rho > 0.0) {
                res.x.swap(x_cand);
                res.residuals.swap(r_cand);
                cost = cost_cand;
                evaluate_jac(res.x, res.residuals);
                assemble_normal_eq();
                res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);

                const double factor = std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                lambda = std::max(options.min_lambda, lambda * factor);
                nu_factor = 2.0;
                accepted = true;

                if (res.grad_norm <= options.grad_tol) {
                    res.converged = true;
                    res.final_cost = cost;
                    res.status_message = "Converged (projected gradient tolerance satisfied)";
                    return res;
                }
                if (actual_red <= options.cost_tol * std::max(1.0, cost) && rho > 0.25) {
                    res.converged = true;
                    res.final_cost = cost;
                    res.status_message = "Converged (relative cost reduction tolerance satisfied)";
                    return res;
                }
                break;
            }

            lambda *= nu_factor;
            nu_factor *= 2.0;
        }

        if (!accepted) {
            res.final_cost = cost;
            res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
            res.converged = (res.grad_norm <= 100.0 * options.grad_tol);
            res.status_message = res.converged
                                     ? "Converged (trust-region damping bound reached near optimum)"
                                     : "Stopped (trust-region damping exceeded max_lambda)";
            return res;
        }
    }

    res.final_cost = cost;
    res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
    res.status_message = "Reached max_iterations";
    return res;
}

OptimizationResult solve_lbfgs_b(const ObjectiveGradFunc& obj_grad_fn,
                                 const std::vector<double>& initial_x,
                                 const std::vector<double>& lower_bounds,
                                 const std::vector<double>& upper_bounds,
                                 const LbfgsOptions& options) {
    if (!obj_grad_fn) {
        throw std::invalid_argument("solve_lbfgs_b: obj_grad_fn is null");
    }
    if (initial_x.empty()) {
        throw std::invalid_argument("solve_lbfgs_b: initial_x cannot be empty");
    }

    const std::size_t n = initial_x.size();
    std::vector<double> lower;
    std::vector<double> upper;
    normalize_bounds(n, lower_bounds, upper_bounds, lower, upper);

    OptimizationResult res;
    res.x = initial_x;
    project_box(res.x, lower, upper);

    std::vector<double> g(n, 0.0);
    double cost = obj_grad_fn(res.x, g);
    ++res.function_evals;
    if (!std::isfinite(cost)) {
        res.status_message = "Non-finite initial objective";
        return res;
    }

    res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
    if (res.grad_norm <= options.grad_tol) {
        res.converged = true;
        res.final_cost = cost;
        res.status_message = "Converged at initial point";
        return res;
    }

    struct CurvaturePair {
        std::vector<double> s;
        std::vector<double> y;
        double rho{0.0};
    };
    std::deque<CurvaturePair> history;

    std::vector<std::uint8_t> is_free(n, 1);
    std::vector<double> d(n, 0.0);
    std::vector<double> q(n, 0.0);
    std::vector<double> x_cand(n, 0.0);
    std::vector<double> g_cand(n, 0.0);
    std::vector<double> s_vec(n, 0.0);
    std::vector<double> y_vec(n, 0.0);
    std::vector<double> alphas(options.history_size, 0.0);
    std::size_t small_cost_streak = 0;

    for (std::size_t iter = 0; iter < options.max_iterations; ++iter) {
        res.iterations = iter + 1;

        for (std::size_t i = 0; i < n; ++i) {
            const bool at_lo = (res.x[i] <= lower[i] + 1e-12) && (g[i] >= 0.0);
            const bool at_hi = (res.x[i] >= upper[i] - 1e-12) && (g[i] <= 0.0);
            is_free[i] = static_cast<std::uint8_t>(!(at_lo || at_hi));
            q[i] = is_free[i] ? g[i] : 0.0;
        }

        // Nocedal two-loop recursion restricted to free variables
        const std::size_t m_hist = history.size();
        alphas.resize(m_hist);

        for (std::size_t idx = m_hist; idx > 0; --idx) {
            const std::size_t k = idx - 1;
            double sq = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_free[i] != 0) {
                    sq += history[k].s[i] * q[i];
                }
            }
            const double alpha_k = history[k].rho * sq;
            alphas[k] = alpha_k;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_free[i] != 0) {
                    q[i] -= alpha_k * history[k].y[i];
                }
            }
        }

        double gamma = 1.0;
        if (!history.empty()) {
            const auto& newest = history.back();
            double sy = 0.0;
            double yy = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_free[i] != 0) {
                    sy += newest.s[i] * newest.y[i];
                    yy += newest.y[i] * newest.y[i];
                }
            }
            if (sy > 1e-18 && yy > 1e-18) {
                gamma = sy / yy;
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            d[i] = is_free[i] ? (gamma * q[i]) : 0.0;
        }

        for (std::size_t k = 0; k < m_hist; ++k) {
            double yd = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_free[i] != 0) {
                    yd += history[k].y[i] * d[i];
                }
            }
            const double beta_k = history[k].rho * yd;
            for (std::size_t i = 0; i < n; ++i) {
                if (is_free[i] != 0) {
                    d[i] += history[k].s[i] * (alphas[k] - beta_k);
                }
            }
        }

        for (std::size_t i = 0; i < n; ++i) {
            d[i] = is_free[i] ? -d[i] : 0.0;
        }

        // Guard strict descent on the free subspace
        double g_dot_d = 0.0;
        double g_free_norm2 = 0.0;
        double d_norm2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (is_free[i] != 0) {
                g_dot_d += g[i] * d[i];
                g_free_norm2 += g[i] * g[i];
                d_norm2 += d[i] * d[i];
            }
        }
        bool using_steepest = history.empty();
        if (g_dot_d >= -1e-14 * std::sqrt(g_free_norm2 * d_norm2)) {
            for (std::size_t i = 0; i < n; ++i) {
                d[i] = is_free[i] ? -g[i] : 0.0;
            }
            using_steepest = true;
            history.clear();
        }

        double step_size = 1.0;
        if (using_steepest) {
            const double d_inf = [&]() {
                double mx = 0.0;
                for (double v : d) {
                    mx = std::max(mx, std::abs(v));
                }
                return mx;
            }();
            if (d_inf > 1.0) {
                step_size = 1.0 / d_inf;
            }
        }

        bool accepted = false;
        double cost_cand = cost;
        for (std::size_t ls = 0; ls < options.max_line_search_steps; ++ls) {
            for (std::size_t i = 0; i < n; ++i) {
                x_cand[i] = std::clamp(res.x[i] + step_size * d[i], lower[i], upper[i]);
                s_vec[i] = x_cand[i] - res.x[i];
            }
            const double dir_deriv = dot_vec(g, s_vec);
            if (dir_deriv >= 0.0) {
                // Bound clipping reversed direction: fall back to Cauchy projected gradient
                for (std::size_t i = 0; i < n; ++i) {
                    d[i] = is_free[i] ? -g[i] : 0.0;
                    x_cand[i] = std::clamp(res.x[i] + step_size * d[i], lower[i], upper[i]);
                    s_vec[i] = x_cand[i] - res.x[i];
                }
            }
            const double effective_slope = dot_vec(g, s_vec);
            if (effective_slope >= 0.0) {
                step_size *= 0.5;
                continue;
            }

            cost_cand = obj_grad_fn(x_cand, g_cand);
            ++res.function_evals;
            if (std::isfinite(cost_cand) &&
                cost_cand <= cost + options.armijo_c1 * effective_slope) {
                accepted = true;
                break;
            }
            step_size *= 0.5;
        }

        if (!accepted) {
            res.final_cost = cost;
            res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
            res.converged = (res.grad_norm <= 100.0 * options.grad_tol);
            res.status_message = res.converged ? "Converged (line search reached machine precision)"
                                               : "Line search failed to find decrease";
            return res;
        }

        for (std::size_t i = 0; i < n; ++i) {
            s_vec[i] = x_cand[i] - res.x[i];
            y_vec[i] = g_cand[i] - g[i];
        }

        const double sy = dot_vec(s_vec, y_vec);
        const double s_norm = norm2_vec(s_vec);
        const double y_norm = norm2_vec(y_vec);
        if (sy > 1e-12 * s_norm * y_norm && s_norm > 0.0 && y_norm > 0.0) {
            if (history.size() >= options.history_size) {
                history.pop_front();
            }
            history.push_back(CurvaturePair{s_vec, y_vec, 1.0 / sy});
        }

        const double prev_cost = cost;
        const double x_norm = norm2_vec(x_cand);
        res.x.swap(x_cand);
        g.swap(g_cand);
        cost = cost_cand;
        res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);

        if (res.grad_norm <= options.grad_tol) {
            res.converged = true;
            res.final_cost = cost;
            res.status_message = "Converged (projected gradient tolerance satisfied)";
            return res;
        }
        if (s_norm <= options.step_tol * (x_norm + options.step_tol)) {
            res.converged = true;
            res.final_cost = cost;
            res.status_message = "Converged (step tolerance satisfied)";
            return res;
        }
        if (std::abs(prev_cost - cost) <= options.cost_tol * std::max(1.0, std::abs(cost))) {
            ++small_cost_streak;
            if (small_cost_streak >= 2) {
                res.converged = true;
                res.final_cost = cost;
                res.status_message = "Converged (cost reduction tolerance satisfied)";
                return res;
            }
        } else {
            small_cost_streak = 0;
        }
    }

    res.final_cost = cost;
    res.grad_norm = projected_grad_inf_norm(res.x, g, lower, upper);
    res.status_message = "Reached max_iterations";
    return res;
}

} // namespace volsurf
