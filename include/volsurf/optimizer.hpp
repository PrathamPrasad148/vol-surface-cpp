#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace volsurf {

/// Configuration options for box-constrained Levenberg-Marquardt nonlinear least squares.
struct LmOptions {
    std::size_t max_iterations{200};
    double grad_tol{1e-10};
    double step_tol{1e-10};
    double cost_tol{1e-12};
    double initial_lambda{1e-3};
    double min_lambda{1e-12};
    double max_lambda{1e12};
    double fd_step{1e-6};
};

/// Configuration options for bounded two-loop L-BFGS minimization.
struct LbfgsOptions {
    std::size_t max_iterations{300};
    std::size_t history_size{10};
    double grad_tol{1e-9};
    double step_tol{1e-12};
    double cost_tol{1e-15};
    double armijo_c1{1e-4};
    std::size_t max_line_search_steps{40};
};

/// Result diagnostics returned by custom C++20 optimizers.
struct OptimizationResult {
    bool converged{false};
    std::size_t iterations{0};
    std::size_t function_evals{0};
    std::size_t jacobian_evals{0};
    double final_cost{0.0};
    double grad_norm{0.0};
    std::vector<double> x;
    std::vector<double> residuals;
    std::string status_message;
};

using ResidualFunc =
    std::function<void(const std::vector<double>& x, std::vector<double>& residuals)>;
using JacobianFunc =
    std::function<void(const std::vector<double>& x, std::vector<double>& jacobian_row_major)>;
using ObjectiveGradFunc =
    std::function<double(const std::vector<double>& x, std::vector<double>& grad)>;

/// Minimize 0.5 * ||r(x)||_2^2 subject to lower <= x <= upper using Moré-scaled
/// active-set projected Levenberg-Marquardt. If jacobian_fn is empty, central finite
/// differences respecting bounds are computed automatically.
[[nodiscard]] OptimizationResult solve_levenberg_marquardt(
    const ResidualFunc& residual_fn, const JacobianFunc& jacobian_fn,
    const std::vector<double>& initial_x, const std::vector<double>& lower_bounds = {},
    const std::vector<double>& upper_bounds = {}, const LmOptions& options = {});

/// Minimize smooth objective f(x) subject to lower <= x <= upper using
/// active-set projected two-loop L-BFGS with Armijo backtracking.
[[nodiscard]] OptimizationResult solve_lbfgs_b(const ObjectiveGradFunc& obj_grad_fn,
                                               const std::vector<double>& initial_x,
                                               const std::vector<double>& lower_bounds = {},
                                               const std::vector<double>& upper_bounds = {},
                                               const LbfgsOptions& options = {});

} // namespace volsurf
