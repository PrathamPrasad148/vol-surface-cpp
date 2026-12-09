#include "volsurf/svi.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace volsurf {
namespace {

void validate_svi_params(const SviParams& params) {
    if (!std::isfinite(params.a) || !std::isfinite(params.b) || params.b < 0.0 ||
        !std::isfinite(params.rho) || std::abs(params.rho) >= 1.0 || !std::isfinite(params.m) ||
        !std::isfinite(params.sigma) || params.sigma <= 0.0) {
        throw std::invalid_argument("Invalid SVI parameters: require b >= 0, |rho| < 1, sigma > 0");
    }
}

std::vector<double> make_linspace(double start, double stop, std::size_t n) {
    if (n < 2) {
        throw std::invalid_argument("Grid must contain at least 2 points");
    }
    if (!std::isfinite(start) || !std::isfinite(stop) || stop <= start) {
        throw std::invalid_argument("Grid bounds must satisfy start < stop");
    }
    std::vector<double> grid(n);
    const double step = (stop - start) / static_cast<double>(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        grid[i] = start + static_cast<double>(i) * step;
    }
    grid.back() = stop;
    return grid;
}

/// Non-uniform 3-point Lagrange derivative estimates for y(x) on strictly increasing x.
void compute_nonuniform_derivatives(std::span<const double> x, std::span<const double> y,
                                    std::vector<double>& dy, std::vector<double>& d2y) {
    const std::size_t n = x.size();
    dy.assign(n, 0.0);
    d2y.assign(n, 0.0);
    if (n < 2) {
        return;
    }
    if (n == 2) {
        const double slope = (y[1] - y[0]) / (x[1] - x[0]);
        dy[0] = slope;
        dy[1] = slope;
        return;
    }

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t i0 = (i == 0) ? 0 : ((i + 1 == n) ? (n - 3) : (i - 1));
        const std::size_t i1 = i0 + 1;
        const std::size_t i2 = i0 + 2;

        const double x0 = x[i0], x1 = x[i1], x2 = x[i2];
        const double y0 = y[i0], y1 = y[i1], y2 = y[i2];

        const double d01 = x0 - x1;
        const double d02 = x0 - x2;
        const double d12 = x1 - x2;

        const double xi = x[i];
        dy[i] = y0 * ((2.0 * xi - x1 - x2) / (d01 * d02)) +
                y1 * ((2.0 * xi - x0 - x2) / ((-d01) * d12)) +
                y2 * ((2.0 * xi - x0 - x1) / ((-d02) * (-d12)));

        d2y[i] = 2.0 * (y0 / (d01 * d02) + y1 / ((-d01) * d12) + y2 / ((-d02) * (-d12)));
    }
}

/// Linear interpolation with linear extrapolation on strictly increasing x.
[[nodiscard]] double interp_linear(std::span<const double> x, std::span<const double> y,
                                   double q) noexcept {
    const std::size_t n = x.size();
    if (n == 1) {
        return y[0];
    }
    if (q <= x.front()) {
        const double s = (y[1] - y[0]) / (x[1] - x[0]);
        return y[0] + s * (q - x[0]);
    }
    if (q >= x.back()) {
        const double s = (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]);
        return y[n - 1] + s * (q - x[n - 1]);
    }
    const auto it = std::upper_bound(x.begin(), x.end(), q);
    const std::size_t idx = static_cast<std::size_t>(it - x.begin());
    const double t = (q - x[idx - 1]) / (x[idx] - x[idx - 1]);
    return y[idx - 1] + t * (y[idx] - y[idx - 1]);
}

} // namespace

double svi_total_variance(double log_moneyness, const SviParams& params) {
    validate_svi_params(params);
    if (!std::isfinite(log_moneyness)) {
        throw std::invalid_argument("SVI log_moneyness must be finite");
    }
    const double dk = log_moneyness - params.m;
    const double root = std::hypot(dk, params.sigma);
    return params.a + params.b * (params.rho * dk + root);
}

double svi_implied_vol(double log_moneyness, double expiry, const SviParams& params) {
    if (!std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("SVI expiry must be strictly positive");
    }
    const double w = svi_total_variance(log_moneyness, params);
    if (w <= 0.0) {
        throw std::domain_error("SVI total variance is non-positive");
    }
    return std::sqrt(w / expiry);
}

SviDerivatives svi_eval_with_derivatives(double log_moneyness, const SviParams& params) {
    validate_svi_params(params);
    if (!std::isfinite(log_moneyness)) {
        throw std::invalid_argument("SVI log_moneyness must be finite");
    }
    const double dk = log_moneyness - params.m;
    const double r = std::hypot(dk, params.sigma);
    const double inv_r = 1.0 / r;

    SviDerivatives out;
    out.w = params.a + params.b * (params.rho * dk + r);
    out.dw_dk = params.b * (params.rho + dk * inv_r);
    out.d2w_dk2 = params.b * (params.sigma * params.sigma) * inv_r * inv_r * inv_r;

    out.d_a = 1.0;
    out.d_b = params.rho * dk + r;
    out.d_rho = params.b * dk;
    out.d_m = -out.dw_dk;
    out.d_sigma = params.b * params.sigma * inv_r;
    return out;
}

double total_variance_butterfly_g(double log_moneyness, double total_variance, double dw_dk,
                                  double d2w_dk2) noexcept {
    if (!std::isfinite(total_variance) || !std::isfinite(dw_dk) || !std::isfinite(d2w_dk2) ||
        total_variance <= 1e-14) {
        return -1.0;
    }
    const double term1 = 1.0 - (log_moneyness * dw_dk) / (2.0 * total_variance);
    const double term2 = 0.25 * (dw_dk * dw_dk) * (1.0 / total_variance + 0.25);
    return term1 * term1 - term2 + 0.5 * d2w_dk2;
}

double svi_butterfly_g(double log_moneyness, const SviParams& params) {
    const SviDerivatives d = svi_eval_with_derivatives(log_moneyness, params);
    return total_variance_butterfly_g(log_moneyness, d.w, d.dw_dk, d.d2w_dk2);
}

std::vector<double> svi_total_variances(const std::vector<double>& log_moneyness,
                                        const SviParams& params) {
    std::vector<double> out;
    out.reserve(log_moneyness.size());
    for (double k : log_moneyness) {
        out.push_back(svi_total_variance(k, params));
    }
    return out;
}

std::vector<double> svi_implied_vols(const std::vector<double>& strikes, double forward,
                                     double expiry, const SviParams& params) {
    if (!std::isfinite(forward) || forward <= 0.0) {
        throw std::invalid_argument("SVI forward must be strictly positive");
    }
    std::vector<double> vols;
    vols.reserve(strikes.size());
    for (double strike : strikes) {
        if (!std::isfinite(strike) || strike <= 0.0) {
            throw std::invalid_argument("SVI strike must be strictly positive");
        }
        vols.push_back(svi_implied_vol(std::log(strike / forward), expiry, params));
    }
    return vols;
}

ArbitrageReport check_butterfly_arbitrage(const SviParams& params, double expiry, double forward,
                                          double k_min, double k_max, std::size_t n_points,
                                          double tol) {
    if (!std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(forward) || forward <= 0.0) {
        throw std::invalid_argument("Invalid expiry or forward in check_butterfly_arbitrage");
    }
    return check_surface_arbitrage({expiry}, {forward}, {params}, k_min, k_max, n_points, tol);
}

ArbitrageReport check_calendar_arbitrage(const std::vector<double>& expiries,
                                         const std::vector<SviParams>& slices, double k_min,
                                         double k_max, std::size_t n_points, double tol) {
    if (expiries.size() != slices.size() || expiries.empty()) {
        throw std::invalid_argument("check_calendar_arbitrage: expiries and slices size mismatch");
    }
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        if (!std::isfinite(expiries[i]) || expiries[i] <= 0.0) {
            throw std::invalid_argument("Expiries must be strictly positive");
        }
        if (i > 0 && expiries[i] <= expiries[i - 1]) {
            throw std::invalid_argument("Expiries must be strictly increasing");
        }
        validate_svi_params(slices[i]);
    }

    const std::vector<double> k_grid = make_linspace(k_min, k_max, n_points);
    const std::size_t nt = expiries.size();
    const std::size_t nk = k_grid.size();

    ArbitrageReport report;
    report.expiries = expiries;
    report.log_moneyness_grid = k_grid;
    report.min_g_value = 0.0;
    report.min_total_variance = std::numeric_limits<double>::infinity();
    report.min_calendar_diff = (nt > 1) ? std::numeric_limits<double>::infinity() : 0.0;

    std::vector<double> w_prev(nk, 0.0);
    std::vector<double> w_curr(nk, 0.0);
    if (nt > 1) {
        report.calendar_diff_grid.resize((nt - 1) * nk, 0.0);
    }

    for (std::size_t i = 0; i < nt; ++i) {
        for (std::size_t j = 0; j < nk; ++j) {
            const double w = svi_total_variance(k_grid[j], slices[i]);
            w_curr[j] = w;
            report.min_total_variance = std::min(report.min_total_variance, w);
            if (w <= 0.0) {
                report.positive_variance = false;
            }
            if (i > 0) {
                const double diff = w - w_prev[j];
                report.calendar_diff_grid[(i - 1) * nk + j] = diff;
                report.min_calendar_diff = std::min(report.min_calendar_diff, diff);
                if (diff < tol) {
                    report.calendar_arbitrage_free = false;
                    ++report.calendar_violation_count;
                    report.violations.push_back(ArbitrageViolation{
                        "calendar",
                        i,
                        j,
                        expiries[i],
                        k_grid[j],
                        std::exp(k_grid[j]),
                        -diff,
                    });
                }
            }
        }
        w_prev.swap(w_curr);
    }

    report.is_arbitrage_free = report.positive_variance && report.calendar_arbitrage_free;
    return report;
}

ArbitrageReport check_surface_arbitrage(const std::vector<double>& expiries,
                                        const std::vector<double>& forwards,
                                        const std::vector<SviParams>& slices, double k_min,
                                        double k_max, std::size_t n_points, double tol) {
    if (expiries.size() != slices.size() || forwards.size() != slices.size() || expiries.empty()) {
        throw std::invalid_argument(
            "check_surface_arbitrage: expiries, forwards, and slices size mismatch");
    }
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        if (!std::isfinite(expiries[i]) || expiries[i] <= 0.0 || !std::isfinite(forwards[i]) ||
            forwards[i] <= 0.0) {
            throw std::invalid_argument("Expiries and forwards must be strictly positive");
        }
        if (i > 0 && expiries[i] <= expiries[i - 1]) {
            throw std::invalid_argument("Expiries must be strictly increasing");
        }
        validate_svi_params(slices[i]);
    }

    const std::vector<double> k_grid = make_linspace(k_min, k_max, n_points);
    const std::size_t nt = expiries.size();
    const std::size_t nk = k_grid.size();

    ArbitrageReport report;
    report.expiries = expiries;
    report.log_moneyness_grid = k_grid;
    report.butterfly_g_grid.resize(nt * nk, 0.0);
    if (nt > 1) {
        report.calendar_diff_grid.resize((nt - 1) * nk, 0.0);
        report.min_calendar_diff = std::numeric_limits<double>::infinity();
    } else {
        report.min_calendar_diff = 0.0;
    }
    report.min_g_value = std::numeric_limits<double>::infinity();
    report.min_total_variance = std::numeric_limits<double>::infinity();
    report.max_wing_slope = 0.0;

    std::vector<double> w_prev(nk, 0.0);
    std::vector<double> w_curr(nk, 0.0);

    for (std::size_t i = 0; i < nt; ++i) {
        const double wing = slices[i].wing_slope_bound();
        report.max_wing_slope = std::max(report.max_wing_slope, wing);
        if (wing >= 2.0 - 1e-12) {
            // Lee's moment formula / Gatheral asymptotic limit: b*(1 + |rho|) <= 2 (< 2 for finite
            // moments)
            if (wing > 2.0 + 1e-9) {
                report.lee_wing_satisfied = false;
                report.butterfly_arbitrage_free = false;
                report.violations.push_back(ArbitrageViolation{
                    "lee_wing_bound",
                    i,
                    0,
                    expiries[i],
                    k_max,
                    forwards[i] * std::exp(k_max),
                    wing - 2.0,
                });
            }
        }

        const double min_slice_w = slices[i].min_total_variance();
        report.min_total_variance = std::min(report.min_total_variance, min_slice_w);
        if (min_slice_w <= 0.0) {
            report.positive_variance = false;
        }

        for (std::size_t j = 0; j < nk; ++j) {
            const double k = k_grid[j];
            const SviDerivatives d = svi_eval_with_derivatives(k, slices[i]);
            w_curr[j] = d.w;
            report.min_total_variance = std::min(report.min_total_variance, d.w);

            if (d.w <= 0.0) {
                report.positive_variance = false;
                report.butterfly_arbitrage_free = false;
                ++report.butterfly_violation_count;
                report.violations.push_back(ArbitrageViolation{
                    "negative_variance",
                    i,
                    j,
                    expiries[i],
                    k,
                    forwards[i] * std::exp(k),
                    -d.w,
                });
            }

            const double g = total_variance_butterfly_g(k, d.w, d.dw_dk, d.d2w_dk2);
            report.butterfly_g_grid[i * nk + j] = g;
            report.min_g_value = std::min(report.min_g_value, g);

            if (g < tol) {
                report.butterfly_arbitrage_free = false;
                ++report.butterfly_violation_count;
                report.violations.push_back(ArbitrageViolation{
                    "butterfly",
                    i,
                    j,
                    expiries[i],
                    k,
                    forwards[i] * std::exp(k),
                    -g,
                });
            }

            if (i > 0) {
                const double diff = d.w - w_prev[j];
                report.calendar_diff_grid[(i - 1) * nk + j] = diff;
                report.min_calendar_diff = std::min(report.min_calendar_diff, diff);
                if (diff < tol) {
                    report.calendar_arbitrage_free = false;
                    ++report.calendar_violation_count;
                    report.violations.push_back(ArbitrageViolation{
                        "calendar",
                        i,
                        j,
                        expiries[i],
                        k,
                        forwards[i] * std::exp(k),
                        -diff,
                    });
                }
            }
        }
        w_prev.swap(w_curr);
    }

    report.is_arbitrage_free = report.positive_variance && report.lee_wing_satisfied &&
                               report.butterfly_arbitrage_free && report.calendar_arbitrage_free;
    return report;
}

ArbitrageReport check_grid_arbitrage(const SurfaceGrid& grid, double tol) {
    if (!grid.is_valid()) {
        throw std::invalid_argument("check_grid_arbitrage: invalid SurfaceGrid");
    }
    const std::size_t nt = grid.n_expiries();
    const std::size_t nk = grid.n_strikes();

    ArbitrageReport report;
    report.expiries = grid.expiries;
    report.butterfly_g_grid.resize(nt * nk, 0.0);
    if (nt > 1) {
        report.calendar_diff_grid.resize((nt - 1) * nk, 0.0);
        report.min_calendar_diff = std::numeric_limits<double>::infinity();
    } else {
        report.min_calendar_diff = 0.0;
    }
    report.min_g_value = std::numeric_limits<double>::infinity();
    report.min_total_variance = std::numeric_limits<double>::infinity();

    // Representative log-moneyness axis relative to front/mid forward for display.
    report.log_moneyness_grid.resize(nk);
    const double ref_f = grid.forwards[nt / 2];
    for (std::size_t j = 0; j < nk; ++j) {
        report.log_moneyness_grid[j] = std::log(grid.strikes[j] / ref_f);
    }

    std::vector<std::vector<double>> slice_k(nt, std::vector<double>(nk));
    std::vector<std::vector<double>> slice_w(nt, std::vector<double>(nk));
    std::vector<double> dw_dk;
    std::vector<double> d2w_dk2;

    for (std::size_t i = 0; i < nt; ++i) {
        const double t = grid.expiries[i];
        const double f = grid.forwards[i];
        for (std::size_t j = 0; j < nk; ++j) {
            slice_k[i][j] = std::log(grid.strikes[j] / f);
            const double v = grid.implied_vols[i * nk + j];
            const double w = v * v * t;
            slice_w[i][j] = w;
            report.min_total_variance = std::min(report.min_total_variance, w);
            if (w <= 0.0) {
                report.positive_variance = false;
            }
        }

        compute_nonuniform_derivatives(slice_k[i], slice_w[i], dw_dk, d2w_dk2);
        for (std::size_t j = 0; j < nk; ++j) {
            const double g =
                total_variance_butterfly_g(slice_k[i][j], slice_w[i][j], dw_dk[j], d2w_dk2[j]);
            report.butterfly_g_grid[i * nk + j] = g;
            report.min_g_value = std::min(report.min_g_value, g);
            if (g < tol) {
                report.butterfly_arbitrage_free = false;
                ++report.butterfly_violation_count;
                report.violations.push_back(ArbitrageViolation{
                    "butterfly",
                    i,
                    j,
                    t,
                    slice_k[i][j],
                    grid.strikes[j],
                    -g,
                });
            }
        }

        if (i > 0) {
            for (std::size_t j = 0; j < nk; ++j) {
                // Compare total variance at fixed forward-moneyness k of slice i-1.
                const double k_target = slice_k[i - 1][j];
                const double w_next_at_k = interp_linear(slice_k[i], slice_w[i], k_target);
                const double diff = w_next_at_k - slice_w[i - 1][j];
                report.calendar_diff_grid[(i - 1) * nk + j] = diff;
                report.min_calendar_diff = std::min(report.min_calendar_diff, diff);
                if (diff < tol) {
                    report.calendar_arbitrage_free = false;
                    ++report.calendar_violation_count;
                    report.violations.push_back(ArbitrageViolation{
                        "calendar",
                        i,
                        j,
                        t,
                        k_target,
                        grid.forwards[i - 1] * std::exp(k_target),
                        -diff,
                    });
                }
            }
        }
    }

    report.is_arbitrage_free = report.positive_variance && report.butterfly_arbitrage_free &&
                               report.calendar_arbitrage_free;
    return report;
}

} // namespace volsurf
