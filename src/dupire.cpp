#include "volsurf/dupire.hpp"
#include "volsurf/detail/math_constants.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace volsurf {
namespace {

using detail::normal_cdf;
using detail::normal_pdf;

/// High-precision inverse standard normal CDF (Acklam rational approx + Halley refinement).
double inverse_normal_cdf(double p) {
    if (!std::isfinite(p) || p <= 0.0 || p >= 1.0) {
        throw std::invalid_argument("inverse_normal_cdf: probability must lie strictly in (0, 1)");
    }

    // Acklam's coefficients
    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 = 2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 = 2.506628277459239e+00;

    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 = 1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;

    constexpr double c1 = -7.784894002430293e-03;
    constexpr double c2 = -3.223964580411365e-01;
    constexpr double c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00;
    constexpr double c5 = 4.374664141464968e+00;
    constexpr double c6 = 2.938163982698783e+00;

    constexpr double d1 = 7.784695709041462e-03;
    constexpr double d2 = 3.224671290700398e-01;
    constexpr double d3 = 2.445134137142996e+00;
    constexpr double d4 = 3.754408661907416e+00;

    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    double z = 0.0;
    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        z = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } else if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        z = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        z = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }

    // Two Halley refinement steps achieve full IEEE-754 double precision.
    for (int iter = 0; iter < 2; ++iter) {
        const double err = normal_cdf(z) - p;
        const double u = err / std::max(1e-300, normal_pdf(z));
        z -= u / (1.0 + 0.5 * z * u);
    }
    return z;
}

/// Natural cubic spline over strictly increasing x.
class NaturalCubicSpline {
public:
    NaturalCubicSpline(const std::vector<double>& x, const std::vector<double>& y) : x_(x), y_(y) {
        const std::size_t n = x_.size();
        if (n < 2 || y_.size() != n) {
            throw std::invalid_argument("NaturalCubicSpline requires at least 2 matching points");
        }
        for (std::size_t i = 1; i < n; ++i) {
            if (!(x_[i] > x_[i - 1])) {
                throw std::invalid_argument(
                    "NaturalCubicSpline x values must be strictly increasing");
            }
        }
        if (n == 2) {
            b_.assign(1, (y_[1] - y_[0]) / (x_[1] - x_[0]));
            c_.assign(2, 0.0);
            d_.assign(1, 0.0);
            return;
        }

        const std::size_t m = n - 1;
        std::vector<double> h(m);
        for (std::size_t i = 0; i < m; ++i) {
            h[i] = x_[i + 1] - x_[i];
        }

        // Solve tridiagonal system for second derivatives c_ (with c_[0] = c_[n-1] = 0).
        std::vector<double> alpha(n, 0.0);
        for (std::size_t i = 1; i < m; ++i) {
            alpha[i] = 3.0 * ((y_[i + 1] - y_[i]) / h[i] - (y_[i] - y_[i - 1]) / h[i - 1]);
        }

        std::vector<double> l(n, 1.0);
        std::vector<double> mu(n, 0.0);
        std::vector<double> z(n, 0.0);
        for (std::size_t i = 1; i < m; ++i) {
            l[i] = 2.0 * (x_[i + 1] - x_[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }

        c_.assign(n, 0.0);
        b_.assign(m, 0.0);
        d_.assign(m, 0.0);
        for (std::size_t idx = m; idx > 0; --idx) {
            const std::size_t j = idx - 1;
            if (j > 0) {
                c_[j] = z[j] - mu[j] * c_[j + 1];
            }
            b_[j] = (y_[j + 1] - y_[j]) / h[j] - h[j] * (c_[j + 1] + 2.0 * c_[j]) / 3.0;
            d_[j] = (c_[j + 1] - c_[j]) / (3.0 * h[j]);
        }
    }

    void eval(double q, double& val, double& dy, double& d2y) const noexcept {
        const std::size_t n = x_.size();
        if (n == 2) {
            val = y_[0] + b_[0] * (q - x_[0]);
            dy = b_[0];
            d2y = 0.0;
            return;
        }
        if (q <= x_.front()) {
            const double dx = q - x_.front();
            val = y_.front() + b_.front() * dx;
            dy = b_.front();
            d2y = 0.0;
            return;
        }
        if (q >= x_.back()) {
            const std::size_t last = n - 2;
            const double h_last = x_.back() - x_[last];
            const double slope_end =
                b_[last] + 2.0 * c_[last] * h_last + 3.0 * d_[last] * h_last * h_last;
            val = y_.back() + slope_end * (q - x_.back());
            dy = slope_end;
            d2y = 0.0;
            return;
        }

        const auto it = std::upper_bound(x_.begin(), x_.end(), q);
        const std::size_t j = static_cast<std::size_t>(it - x_.begin()) - 1;
        const double dx = q - x_[j];
        val = y_[j] + dx * (b_[j] + dx * (c_[j] + dx * d_[j]));
        dy = b_[j] + dx * (2.0 * c_[j] + 3.0 * d_[j] * dx);
        d2y = 2.0 * c_[j] + 6.0 * d_[j] * dx;
    }

    [[nodiscard]] double eval_value(double q) const noexcept {
        double v = 0.0, dy = 0.0, d2y = 0.0;
        eval(q, v, dy, d2y);
        return v;
    }

private:
    std::vector<double> x_;
    std::vector<double> y_;
    std::vector<double> b_;
    std::vector<double> c_;
    std::vector<double> d_;
};

/// Shape-preserving PCHIP (Fritsch-Carlson) time derivative dw/dT at index t_idx.
/// Preserves O(dT^2) accuracy on smooth term structures while guaranteeing dw/dT >= 0
/// whenever total variance is monotonically non-decreasing in T.
[[nodiscard]] double compute_time_derivative(std::span<const double> expiries,
                                             std::span<const double> w_at_k,
                                             std::size_t t_idx) noexcept {
    const std::size_t nt = expiries.size();
    if (nt == 1) {
        return w_at_k[0] / expiries[0];
    }
    if (nt == 2) {
        return (w_at_k[1] - w_at_k[0]) / (expiries[1] - expiries[0]);
    }

    auto endpoint_slope = [](double h0, double h1, double d0, double d1) noexcept -> double {
        double s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if (d0 >= 0.0) {
            if (s < 0.0) {
                s = 0.0;
            } else if (d1 <= 0.0 && s > 3.0 * d0) {
                s = 3.0 * d0;
            }
        } else {
            // Preserve negative slope when calendar arbitrage exists
            if (s >= 0.0) {
                s = d0;
            }
        }
        return s;
    };

    if (t_idx == 0) {
        const double h0 = expiries[1] - expiries[0];
        const double h1 = expiries[2] - expiries[1];
        const double d0 = (w_at_k[1] - w_at_k[0]) / h0;
        const double d1 = (w_at_k[2] - w_at_k[1]) / h1;
        return endpoint_slope(h0, h1, d0, d1);
    }
    if (t_idx + 1 == nt) {
        const double h0 = expiries[nt - 1] - expiries[nt - 2];
        const double h1 = expiries[nt - 2] - expiries[nt - 3];
        const double d0 = (w_at_k[nt - 1] - w_at_k[nt - 2]) / h0;
        const double d1 = (w_at_k[nt - 2] - w_at_k[nt - 3]) / h1;
        return endpoint_slope(h0, h1, d0, d1);
    }

    const double h_prev = expiries[t_idx] - expiries[t_idx - 1];
    const double h_next = expiries[t_idx + 1] - expiries[t_idx];
    const double d_prev = (w_at_k[t_idx] - w_at_k[t_idx - 1]) / h_prev;
    const double d_next = (w_at_k[t_idx + 1] - w_at_k[t_idx]) / h_next;

    if (d_prev < 0.0 || d_next < 0.0) {
        return std::min(d_prev, d_next);
    }
    if (d_prev == 0.0 || d_next == 0.0) {
        return 0.0;
    }
    const double w1 = 2.0 * h_next + h_prev;
    const double w2 = h_next + 2.0 * h_prev;
    return (w1 + w2) / (w1 / d_prev + w2 / d_next);
}

void finalize_density_diagnostics(DensityDiagnostics& diag, double forward, double expiry) {
    diag.expiry = expiry;
    diag.forward = forward;
    const std::size_t n = diag.strikes.size();
    if (n < 2) {
        return;
    }
    double min_p = std::numeric_limits<double>::infinity();
    double area = 0.0;
    double mean = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        min_p = std::min(min_p, diag.densities[i]);
        if (i > 0) {
            const double dk = diag.strikes[i] - diag.strikes[i - 1];
            const double p0 = diag.densities[i - 1];
            const double p1 = diag.densities[i];
            area += 0.5 * (p0 + p1) * dk;
            mean += 0.5 * (diag.strikes[i - 1] * p0 + diag.strikes[i] * p1) * dk;
        }
    }
    double var = 0.0;
    for (std::size_t i = 1; i < n; ++i) {
        const double dk = diag.strikes[i] - diag.strikes[i - 1];
        const double d0 = diag.strikes[i - 1] - mean;
        const double d1 = diag.strikes[i] - mean;
        var += 0.5 * (d0 * d0 * diag.densities[i - 1] + d1 * d1 * diag.densities[i]) * dk;
    }
    diag.integral = area;
    diag.mean_strike = mean;
    diag.variance = var;
    diag.min_density = min_p;
    diag.non_negative = (min_p >= -1e-10);
}

} // namespace

double black_call_price(double forward, double strike, double expiry, double vol,
                        double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(vol) || vol < 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to black_call_price");
    }
    if (vol == 0.0) {
        return discount_factor * std::max(0.0, forward - strike);
    }
    const double std_dev = vol * std::sqrt(expiry);
    const double d1 = (std::log(forward / strike) + 0.5 * std_dev * std_dev) / std_dev;
    const double d2 = d1 - std_dev;
    return discount_factor * (forward * normal_cdf(d1) - strike * normal_cdf(d2));
}

double black_put_price(double forward, double strike, double expiry, double vol,
                       double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(vol) || vol < 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to black_put_price");
    }
    if (vol == 0.0) {
        return discount_factor * std::max(0.0, strike - forward);
    }
    const double std_dev = vol * std::sqrt(expiry);
    const double d1 = (std::log(forward / strike) + 0.5 * std_dev * std_dev) / std_dev;
    const double d2 = d1 - std_dev;
    return discount_factor * (strike * normal_cdf(-d2) - forward * normal_cdf(-d1));
}

double black_implied_vol(double price, double forward, double strike, double expiry,
                         OptionType type, double discount_factor) {
    if (!std::isfinite(price) || !std::isfinite(forward) || forward <= 0.0 ||
        !std::isfinite(strike) || strike <= 0.0 || !std::isfinite(expiry) || expiry <= 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to black_implied_vol");
    }

    // Work on undiscounted OTM option price via put-call parity for numerical accuracy.
    const double undiscounted = price / discount_factor;
    const bool use_call = (forward < strike);
    double otm_target = 0.0;
    if (type == OptionType::Call) {
        otm_target = use_call ? undiscounted : (undiscounted - (forward - strike));
    } else {
        otm_target = use_call ? (undiscounted + (forward - strike)) : undiscounted;
    }

    const double max_otm = use_call ? forward : strike;
    if (otm_target <= 0.0) {
        if (otm_target >= -1e-12 * std::max(forward, strike)) {
            return 0.0;
        }
        throw std::domain_error("Option price is below no-arbitrage intrinsic bound");
    }
    if (otm_target >= max_otm) {
        throw std::domain_error("Option price exceeds no-arbitrage upper bound");
    }

    const double sqrt_t = std::sqrt(expiry);
    auto eval_otm = [&](double sigma) -> std::pair<double, double> {
        const double std_dev = sigma * sqrt_t;
        const double d1 = (std::log(forward / strike) + 0.5 * std_dev * std_dev) / std_dev;
        const double d2 = d1 - std_dev;
        const double p = use_call ? (forward * normal_cdf(d1) - strike * normal_cdf(d2))
                                  : (strike * normal_cdf(-d2) - forward * normal_cdf(-d1));
        const double vega = forward * normal_pdf(d1) * sqrt_t;
        return {p - otm_target, vega};
    };

    double lo = 1e-8;
    double hi = 5.0;
    while (eval_otm(hi).first < 0.0 && hi < 50.0) {
        hi *= 2.0;
    }
    if (eval_otm(hi).first < 0.0) {
        throw std::runtime_error("black_implied_vol failed to bracket upper volatility");
    }

    // Manaster-Koehler initial guess
    const double mk = std::sqrt(2.0 * std::abs(std::log(forward / strike)) / expiry);
    double sigma = std::clamp(std::max(0.2, mk), lo * 2.0, hi * 0.5);

    for (int iter = 0; iter < 100; ++iter) {
        const auto [diff, vega] = eval_otm(sigma);
        if (std::abs(diff) <= 1e-13 * std::max(1.0, max_otm)) {
            return sigma;
        }
        if (diff < 0.0) {
            lo = sigma;
        } else {
            hi = sigma;
        }
        double next_sigma = (vega > 1e-14) ? (sigma - diff / vega) : 0.5 * (lo + hi);
        if (!(next_sigma > lo && next_sigma < hi)) {
            next_sigma = 0.5 * (lo + hi);
        }
        if (std::abs(next_sigma - sigma) <= 1e-13 * std::max(1.0, sigma)) {
            return next_sigma;
        }
        sigma = next_sigma;
    }
    return sigma;
}

DupireSurfaceResult extract_dupire_local_vol(const SurfaceGrid& grid, double min_g,
                                             double max_local_vol) {
    if (!grid.is_valid()) {
        throw std::invalid_argument("extract_dupire_local_vol: invalid SurfaceGrid");
    }
    if (!std::isfinite(min_g) || min_g <= 0.0 || !std::isfinite(max_local_vol) ||
        max_local_vol <= 0.0) {
        throw std::invalid_argument("extract_dupire_local_vol: invalid min_g or max_local_vol");
    }

    const std::size_t nt = grid.n_expiries();
    const std::size_t nk = grid.n_strikes();

    std::vector<NaturalCubicSpline> splines;
    splines.reserve(nt);
    std::vector<double> k_vec(nk);
    std::vector<double> w_vec(nk);
    for (std::size_t i = 0; i < nt; ++i) {
        const double t = grid.expiries[i];
        const double f = grid.forwards[i];
        for (std::size_t j = 0; j < nk; ++j) {
            k_vec[j] = std::log(grid.strikes[j] / f);
            const double v = grid.implied_vols[i * nk + j];
            w_vec[j] = v * v * t;
        }
        splines.emplace_back(k_vec, w_vec);
    }

    DupireSurfaceResult res;
    res.expiries = grid.expiries;
    res.strikes = grid.strikes;
    res.local_vols.assign(nt * nk, std::numeric_limits<double>::quiet_NaN());
    res.risk_neutral_density.assign(nt * nk, 0.0);
    res.butterfly_g.assign(nt * nk, 0.0);
    res.dw_dt.assign(nt * nk, 0.0);
    res.valid_mask.assign(nt * nk, 0);

    double min_lv = std::numeric_limits<double>::infinity();
    double max_lv = 0.0;
    double min_dens = std::numeric_limits<double>::infinity();
    std::vector<double> w_at_k(nt, 0.0);

    for (std::size_t i = 0; i < nt; ++i) {
        const double f = grid.forwards[i];
        for (std::size_t j = 0; j < nk; ++j) {
            const std::size_t idx = i * nk + j;
            const double strike = grid.strikes[j];
            const double k = std::log(strike / f);

            double w = 0.0, dw_dk = 0.0, d2w_dk2 = 0.0;
            splines[i].eval(k, w, dw_dk, d2w_dk2);

            for (std::size_t m = 0; m < nt; ++m) {
                w_at_k[m] = splines[m].eval_value(k);
            }
            const double dt_w = compute_time_derivative(grid.expiries, w_at_k, i);
            const double g = total_variance_butterfly_g(k, w, dw_dk, d2w_dk2);

            res.dw_dt[idx] = dt_w;
            res.butterfly_g[idx] = g;

            double density = 0.0;
            if (w > 1e-14) {
                const double sqrt_w = std::sqrt(w);
                const double d2 = -k / sqrt_w - 0.5 * sqrt_w;
                density = normal_pdf(d2) / (strike * sqrt_w) * g;
            }
            res.risk_neutral_density[idx] = density;
            min_dens = std::min(min_dens, density);

            if (w > 1e-14 && g > min_g && dt_w >= 0.0 && std::isfinite(dt_w) && std::isfinite(g)) {
                const double lv = std::min(max_local_vol, std::sqrt(dt_w / g));
                res.local_vols[idx] = lv;
                res.valid_mask[idx] = 1;
                min_lv = std::min(min_lv, lv);
                max_lv = std::max(max_lv, lv);
            } else {
                res.valid_mask[idx] = 0;
                ++res.invalid_points;
            }
        }
    }

    res.min_density = std::isfinite(min_dens) ? min_dens : 0.0;
    res.min_local_vol = std::isfinite(min_lv) ? min_lv : 0.0;
    res.max_local_vol = max_lv;
    return res;
}

DupireSurfaceResult extract_dupire_from_svi(const std::vector<double>& expiries,
                                            const std::vector<double>& forwards,
                                            const std::vector<SviParams>& slices,
                                            const std::vector<double>& strikes, double min_g,
                                            double max_local_vol) {
    if (expiries.empty() || expiries.size() != forwards.size() ||
        expiries.size() != slices.size() || strikes.empty()) {
        throw std::invalid_argument("extract_dupire_from_svi: invalid input sizes");
    }
    for (std::size_t i = 0; i < expiries.size(); ++i) {
        if (!std::isfinite(expiries[i]) || expiries[i] <= 0.0 || !std::isfinite(forwards[i]) ||
            forwards[i] <= 0.0) {
            throw std::invalid_argument(
                "extract_dupire_from_svi: expiries and forwards must be positive");
        }
        if (i > 0 && expiries[i] <= expiries[i - 1]) {
            throw std::invalid_argument(
                "extract_dupire_from_svi: expiries must be strictly increasing");
        }
    }
    for (std::size_t j = 0; j < strikes.size(); ++j) {
        if (!std::isfinite(strikes[j]) || strikes[j] <= 0.0) {
            throw std::invalid_argument("extract_dupire_from_svi: strikes must be positive");
        }
        if (j > 0 && strikes[j] <= strikes[j - 1]) {
            throw std::invalid_argument(
                "extract_dupire_from_svi: strikes must be strictly increasing");
        }
    }

    const std::size_t nt = expiries.size();
    const std::size_t nk = strikes.size();

    DupireSurfaceResult res;
    res.expiries = expiries;
    res.strikes = strikes;
    res.local_vols.assign(nt * nk, std::numeric_limits<double>::quiet_NaN());
    res.risk_neutral_density.assign(nt * nk, 0.0);
    res.butterfly_g.assign(nt * nk, 0.0);
    res.dw_dt.assign(nt * nk, 0.0);
    res.valid_mask.assign(nt * nk, 0);

    double min_lv = std::numeric_limits<double>::infinity();
    double max_lv = 0.0;
    double min_dens = std::numeric_limits<double>::infinity();
    std::vector<double> w_at_k(nt, 0.0);

    for (std::size_t i = 0; i < nt; ++i) {
        const double f = forwards[i];
        for (std::size_t j = 0; j < nk; ++j) {
            const std::size_t idx = i * nk + j;
            const double strike = strikes[j];
            const double k = std::log(strike / f);

            const SviDerivatives deriv = svi_eval_with_derivatives(k, slices[i]);
            for (std::size_t m = 0; m < nt; ++m) {
                w_at_k[m] = svi_total_variance(k, slices[m]);
            }
            const double dt_w = compute_time_derivative(expiries, w_at_k, i);
            const double g = total_variance_butterfly_g(k, deriv.w, deriv.dw_dk, deriv.d2w_dk2);

            res.dw_dt[idx] = dt_w;
            res.butterfly_g[idx] = g;

            double density = 0.0;
            if (deriv.w > 1e-14) {
                const double sqrt_w = std::sqrt(deriv.w);
                const double d2 = -k / sqrt_w - 0.5 * sqrt_w;
                density = normal_pdf(d2) / (strike * sqrt_w) * g;
            }
            res.risk_neutral_density[idx] = density;
            min_dens = std::min(min_dens, density);

            if (deriv.w > 1e-14 && g > min_g && dt_w >= 0.0 && std::isfinite(dt_w) &&
                std::isfinite(g)) {
                const double lv = std::min(max_local_vol, std::sqrt(dt_w / g));
                res.local_vols[idx] = lv;
                res.valid_mask[idx] = 1;
                min_lv = std::min(min_lv, lv);
                max_lv = std::max(max_lv, lv);
            } else {
                res.valid_mask[idx] = 0;
                ++res.invalid_points;
            }
        }
    }

    res.min_density = std::isfinite(min_dens) ? min_dens : 0.0;
    res.min_local_vol = std::isfinite(min_lv) ? min_lv : 0.0;
    res.max_local_vol = max_lv;
    return res;
}

DensityDiagnostics compute_risk_neutral_density(const std::vector<double>& strikes,
                                                const std::vector<double>& implied_vols,
                                                double forward, double expiry) {
    if (strikes.size() < 2 || strikes.size() != implied_vols.size() || !std::isfinite(forward) ||
        forward <= 0.0 || !std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("compute_risk_neutral_density: invalid inputs");
    }
    const std::size_t n = strikes.size();
    std::vector<double> k_vec(n);
    std::vector<double> w_vec(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(strikes[i]) || strikes[i] <= 0.0 || !std::isfinite(implied_vols[i]) ||
            implied_vols[i] <= 0.0) {
            throw std::invalid_argument(
                "compute_risk_neutral_density: positive finite strikes/vols required");
        }
        k_vec[i] = std::log(strikes[i] / forward);
        w_vec[i] = implied_vols[i] * implied_vols[i] * expiry;
    }

    NaturalCubicSpline spline(k_vec, w_vec);
    DensityDiagnostics diag;
    diag.strikes = strikes;
    diag.densities.resize(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        double w = 0.0, dw = 0.0, d2w = 0.0;
        spline.eval(k_vec[i], w, dw, d2w);
        if (w > 1e-14) {
            const double g = total_variance_butterfly_g(k_vec[i], w, dw, d2w);
            const double sqrt_w = std::sqrt(w);
            const double d2 = -k_vec[i] / sqrt_w - 0.5 * sqrt_w;
            diag.densities[i] = normal_pdf(d2) / (strikes[i] * sqrt_w) * g;
        }
    }
    finalize_density_diagnostics(diag, forward, expiry);
    return diag;
}

DensityDiagnostics compute_svi_density_diagnostics(const SviParams& params, double forward,
                                                   double expiry, double k_min, double k_max,
                                                   std::size_t n_points) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(expiry) || expiry <= 0.0 ||
        n_points < 2 || !(k_max > k_min)) {
        throw std::invalid_argument("compute_svi_density_diagnostics: invalid arguments");
    }

    DensityDiagnostics diag;
    diag.strikes.resize(n_points);
    diag.densities.resize(n_points);
    const double step = (k_max - k_min) / static_cast<double>(n_points - 1);

    for (std::size_t i = 0; i < n_points; ++i) {
        const double k = k_min + static_cast<double>(i) * step;
        const double strike = forward * std::exp(k);
        diag.strikes[i] = strike;

        const SviDerivatives d = svi_eval_with_derivatives(k, params);
        if (d.w > 1e-14) {
            const double g = total_variance_butterfly_g(k, d.w, d.dw_dk, d.d2w_dk2);
            const double sqrt_w = std::sqrt(d.w);
            const double d2 = -k / sqrt_w - 0.5 * sqrt_w;
            diag.densities[i] = normal_pdf(d2) / (strike * sqrt_w) * g;
        }
    }
    finalize_density_diagnostics(diag, forward, expiry);
    return diag;
}

double delta_from_strike(double forward, double strike, double expiry, double vol, OptionType type,
                         double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(vol) || vol <= 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to delta_from_strike");
    }
    const double std_dev = vol * std::sqrt(expiry);
    const double d1 = (std::log(forward / strike) + 0.5 * std_dev * std_dev) / std_dev;
    const double call_delta = discount_factor * normal_cdf(d1);
    return (type == OptionType::Call) ? call_delta : (call_delta - discount_factor);
}

double strike_from_delta(double delta, double forward, double expiry, double vol, OptionType type,
                         double discount_factor) {
    if (!std::isfinite(delta) || !std::isfinite(forward) || forward <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(vol) || vol <= 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to strike_from_delta");
    }

    double p = 0.0;
    if (type == OptionType::Call) {
        p = delta / discount_factor;
        if (!(p > 0.0 && p < 1.0)) {
            throw std::invalid_argument("Call delta must lie strictly in (0, discount_factor)");
        }
    } else {
        p = 1.0 + delta / discount_factor;
        if (!(p > 0.0 && p < 1.0)) {
            throw std::invalid_argument("Put delta must lie strictly in (-discount_factor, 0)");
        }
    }

    const double d1 = inverse_normal_cdf(p);
    const double std_dev = vol * std::sqrt(expiry);
    return forward * std::exp(-d1 * std_dev + 0.5 * std_dev * std_dev);
}

double smile_strike_from_delta(double delta, double forward, double expiry,
                               const std::function<double(double)>& vol_fn, OptionType type,
                               double discount_factor) {
    if (!vol_fn) {
        throw std::invalid_argument("smile_strike_from_delta: vol_fn cannot be null");
    }
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(expiry) || expiry <= 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("smile_strike_from_delta: invalid market parameters");
    }

    const double atm_vol = std::max(1e-4, vol_fn(forward));
    double k_guess = strike_from_delta(delta, forward, expiry, atm_vol, type, discount_factor);
    const double s_atm = atm_vol * std::sqrt(expiry);

    // Note: delta_from_strike is strictly decreasing in strike K for fixed vol.
    auto eval_err = [&](double k) -> double {
        const double v = std::max(1e-6, vol_fn(k));
        return delta_from_strike(forward, k, expiry, v, type, discount_factor) - delta;
    };

    double lo = std::min(k_guess * 0.6, forward * std::exp(-4.0 * s_atm));
    double hi = std::max(k_guess * 1.4, forward * std::exp(+4.0 * s_atm));
    lo = std::max(lo, forward * 1e-4);

    double f_lo = eval_err(lo);
    double f_hi = eval_err(hi);
    for (int expand = 0; expand < 12 && (f_lo * f_hi > 0.0); ++expand) {
        if (f_lo < 0.0) {
            lo *= 0.5;
            f_lo = eval_err(lo);
        } else {
            hi *= 1.5;
            f_hi = eval_err(hi);
        }
    }
    if (f_lo * f_hi > 0.0) {
        return k_guess;
    }

    // Safeguarded bisection-secant root finder
    double x = std::clamp(k_guess, lo, hi);
    for (int iter = 0; iter < 80; ++iter) {
        const double fx = eval_err(x);
        if (std::abs(fx) <= 1e-12 || (hi - lo) <= 1e-12 * std::max(1.0, x)) {
            return x;
        }
        if ((f_lo > 0.0 && fx > 0.0) || (f_lo < 0.0 && fx < 0.0)) {
            lo = x;
            f_lo = fx;
        } else {
            hi = x;
            f_hi = fx;
        }
        // Secant proposal when slopes differ cleanly
        double next_x = 0.5 * (lo + hi);
        if (std::abs(f_hi - f_lo) > 1e-14) {
            const double sec = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
            if (sec > lo + 0.05 * (hi - lo) && sec < hi - 0.05 * (hi - lo)) {
                next_x = sec;
            }
        }
        x = next_x;
    }
    return x;
}

DeskSmileSummary compute_desk_smile_summary(double forward, double expiry,
                                            const std::function<double(double)>& vol_fn,
                                            double discount_factor) {
    if (!vol_fn) {
        throw std::invalid_argument("compute_desk_smile_summary: vol_fn cannot be null");
    }
    DeskSmileSummary out;
    out.expiry = expiry;
    out.forward = forward;
    out.atm_vol = vol_fn(forward);

    // Forward-delta 25D Call (+0.25 * DF) and 25D Put (-0.25 * DF)
    const double d_25c = 0.25 * discount_factor;
    const double d_25p = -0.25 * discount_factor;
    out.strike_25d_call =
        smile_strike_from_delta(d_25c, forward, expiry, vol_fn, OptionType::Call, discount_factor);
    out.strike_25d_put =
        smile_strike_from_delta(d_25p, forward, expiry, vol_fn, OptionType::Put, discount_factor);
    out.vol_25d_call = vol_fn(out.strike_25d_call);
    out.vol_25d_put = vol_fn(out.strike_25d_put);
    out.rr_25d = out.vol_25d_call - out.vol_25d_put;
    out.bf_25d = 0.5 * (out.vol_25d_call + out.vol_25d_put) - out.atm_vol;
    return out;
}

} // namespace volsurf
