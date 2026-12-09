#include "volsurf/optimizer.hpp"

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

void test_lm_rosenbrock_2d_analytic_and_fd() {
    auto residuals = [](const std::vector<double>& x, std::vector<double>& r) {
        r.resize(2);
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
    };
    auto jacobian = [](const std::vector<double>& x, std::vector<double>& j) {
        j.resize(4);
        j[0] = -20.0 * x[0];
        j[1] = 10.0;
        j[2] = -1.0;
        j[3] = 0.0;
    };

    const auto res_ana = volsurf::solve_levenberg_marquardt(residuals, jacobian, {-1.2, 1.0});
    require(res_ana.converged, "LM analytic Rosenbrock must converge");
    require_near(res_ana.x[0], 1.0, 1e-8, "LM analytic Rosenbrock x0");
    require_near(res_ana.x[1], 1.0, 1e-8, "LM analytic Rosenbrock x1");
    require_near(res_ana.final_cost, 0.0, 1e-16, "LM analytic Rosenbrock cost");

    const auto res_fd = volsurf::solve_levenberg_marquardt(residuals, nullptr, {-1.2, 1.0});
    require(res_fd.converged, "LM FD Rosenbrock must converge");
    require_near(res_fd.x[0], 1.0, 1e-6, "LM FD Rosenbrock x0");
    require_near(res_fd.x[1], 1.0, 1e-6, "LM FD Rosenbrock x1");
}

void test_lm_box_constrained_kkt() {
    // Target minimum is (3.0, -2.0), strictly outside box [0, 1.5] x [-0.5, 2.0].
    // Exact constrained optimum on the box is (1.5, -0.5) for diagonal quadratic.
    auto residuals = [](const std::vector<double>& x, std::vector<double>& r) {
        r.resize(2);
        r[0] = 2.0 * (x[0] - 3.0);
        r[1] = 3.0 * (x[1] + 2.0);
    };
    const auto res =
        volsurf::solve_levenberg_marquardt(residuals, nullptr, {0.2, 0.8}, {0.0, -0.5}, {1.5, 2.0});
    require(res.converged, "LM box-constrained must converge");
    require_near(res.x[0], 1.5, 1e-10, "LM box upper clamp");
    require_near(res.x[1], -0.5, 1e-10, "LM box lower clamp");
    require(res.grad_norm < 1e-9, "LM box projected gradient KKT norm");
}

void test_lbfgs_rosenbrock_high_dim() {
    constexpr std::size_t n = 10;
    auto obj_grad = [](const std::vector<double>& x, std::vector<double>& g) {
        const std::size_t dim = x.size();
        g.assign(dim, 0.0);
        double f = 0.0;
        for (std::size_t i = 0; i + 1 < dim; ++i) {
            const double t1 = x[i + 1] - x[i] * x[i];
            const double t2 = 1.0 - x[i];
            f += 100.0 * t1 * t1 + t2 * t2;
            g[i] += -400.0 * x[i] * t1 - 2.0 * t2;
            g[i + 1] += 200.0 * t1;
        }
        return f;
    };

    std::vector<double> x0(n, -1.2);
    for (std::size_t i = 1; i < n; i += 2) {
        x0[i] = 1.0;
    }

    volsurf::LbfgsOptions opts;
    opts.max_iterations = 600;
    opts.grad_tol = 1e-8;
    const auto res = volsurf::solve_lbfgs_b(obj_grad, x0, {}, {}, opts);
    require(res.converged, "10D Rosenbrock L-BFGS must converge");
    require(res.final_cost < 1e-12, "10D Rosenbrock L-BFGS final cost");
    for (std::size_t i = 0; i < n; ++i) {
        require_near(res.x[i], 1.0, 1e-5, "10D Rosenbrock coordinate");
    }
}

void test_lbfgs_b_coupled_box_constrained() {
    // Coupled SPD quadratic: f(x) = 0.5 * x^T Q x - b^T x
    // Q = [[4, 1, 0], [1, 3, 1], [0, 1, 2]], unconstrained optimum at x* = [1, 2, -1].
    // With bounds x in [0, 1.5] x [0, 1.0] x [-0.5, 2.0]:
    // Notice x1* = 2 violates upper bound 1.0, and x2* = -1 violates lower bound -0.5.
    // Let's verify KKT optimality at the constrained solution!
    const double q[3][3] = {{4.0, 1.0, 0.0}, {1.0, 3.0, 1.0}, {0.0, 1.0, 2.0}};
    // b = Q * [1, 2, -1] = [6, 6, 0]
    const double b[3] = {6.0, 6.0, 0.0};

    auto obj_grad = [&](const std::vector<double>& x, std::vector<double>& g) {
        g.assign(3, 0.0);
        double quad = 0.0;
        double lin = 0.0;
        for (std::size_t i = 0; i < 3; ++i) {
            double qx = 0.0;
            for (std::size_t j = 0; j < 3; ++j) {
                qx += q[i][j] * x[j];
            }
            g[i] = qx - b[i];
            quad += 0.5 * x[i] * qx;
            lin += b[i] * x[i];
        }
        return quad - lin;
    };

    const std::vector<double> lo{0.0, 0.0, -0.5};
    const std::vector<double> hi{1.5, 1.0, 2.0};
    const auto res = volsurf::solve_lbfgs_b(obj_grad, {0.5, 0.5, 0.5}, lo, hi);
    require(res.converged, "Coupled box-constrained L-BFGS-B must converge: " + res.status_message);
    if (res.grad_norm >= 1e-8) {
        std::ostringstream oss;
        oss << "Coupled box KKT projected gradient norm too large: grad_norm=" << res.grad_norm
            << ", status=" << res.status_message << ", iters=" << res.iterations << ", x=("
            << res.x[0] << ", " << res.x[1] << ", " << res.x[2] << ")";
        throw std::runtime_error(oss.str());
    }

    // Verify exact KKT signs: with x1=1, x2=-0.5, stationary x0 satisfies 4*x0 + 1*1 - 6 = 0 -> x0
    // = 1.25! Check grad at (1.25, 1.0, -0.5): g0 = 4(1.25) + 1 - 6 = 0 g1 = 1.25 + 3(1) - 0.5 - 6
    // = -2.25 < 0 (at upper bound 1.0 -> KKT satisfied!) g2 = 1 + 2(-0.5) - 0 = 0 (wait: x2* = -0.5
    // is active/free boundary with g2 = 0!)
    require_near(res.x[0], 1.25, 1e-8, "L-BFGS-B coupled x0");
    require_near(res.x[1], 1.00, 1e-8, "L-BFGS-B coupled x1");
    require_near(res.x[2], -0.50, 1e-8, "L-BFGS-B coupled x2");
}

void test_lm_nonlinear_exponential_fit() {
    // Fit y_i = a * exp(b * t_i) + c
    const std::vector<double> ts{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0};
    const double true_a = 2.5, true_b = -0.7, true_c = 0.4;
    std::vector<double> ys;
    for (double t : ts) {
        ys.push_back(true_a * std::exp(true_b * t) + true_c);
    }

    auto residuals = [&](const std::vector<double>& x, std::vector<double>& r) {
        r.resize(ts.size());
        for (std::size_t i = 0; i < ts.size(); ++i) {
            r[i] = (x[0] * std::exp(x[1] * ts[i]) + x[2]) - ys[i];
        }
    };

    const auto res = volsurf::solve_levenberg_marquardt(residuals, nullptr, {1.0, -0.2, 0.1},
                                                        {0.01, -5.0, -5.0}, {20.0, 0.0, 5.0});
    require(res.converged, "LM exponential fit must converge");
    require_near(res.x[0], true_a, 1e-6, "LM exp a");
    require_near(res.x[1], true_b, 1e-6, "LM exp b");
    require_near(res.x[2], true_c, 1e-6, "LM exp c");
}

} // namespace

int main() {
    try {
        test_lm_rosenbrock_2d_analytic_and_fd();
        test_lm_box_constrained_kkt();
        test_lbfgs_rosenbrock_high_dim();
        test_lbfgs_b_coupled_box_constrained();
        test_lm_nonlinear_exponential_fit();
        std::cout << "All LM and bounded L-BFGS optimizer tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
