#include "volsurf/sabr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace volsurf {
namespace {

template <std::size_t N> struct Dual {
    double val{0.0};
    std::array<double, N> d{};

    constexpr Dual() noexcept = default;
    constexpr explicit Dual(double v) noexcept : val(v) {}
    constexpr Dual(double v, std::size_t idx) noexcept : val(v) { d[idx] = 1.0; }

    constexpr Dual operator+(const Dual& o) const noexcept {
        Dual r;
        r.val = val + o.val;
        for (std::size_t i = 0; i < N; ++i) {
            r.d[i] = d[i] + o.d[i];
        }
        return r;
    }

    constexpr Dual operator-(const Dual& o) const noexcept {
        Dual r;
        r.val = val - o.val;
        for (std::size_t i = 0; i < N; ++i) {
            r.d[i] = d[i] - o.d[i];
        }
        return r;
    }

    constexpr Dual operator-() const noexcept {
        Dual r;
        r.val = -val;
        for (std::size_t i = 0; i < N; ++i) {
            r.d[i] = -d[i];
        }
        return r;
    }

    constexpr Dual operator*(const Dual& o) const noexcept {
        Dual r;
        r.val = val * o.val;
        for (std::size_t i = 0; i < N; ++i) {
            r.d[i] = d[i] * o.val + val * o.d[i];
        }
        return r;
    }

    constexpr Dual operator/(const Dual& o) const noexcept {
        Dual r;
        const double inv = 1.0 / o.val;
        r.val = val * inv;
        for (std::size_t i = 0; i < N; ++i) {
            r.d[i] = (d[i] - r.val * o.d[i]) * inv;
        }
        return r;
    }
};

template <std::size_t N> constexpr Dual<N> operator+(double c, const Dual<N>& o) noexcept {
    return Dual<N>(c) + o;
}
template <std::size_t N> constexpr Dual<N> operator+(const Dual<N>& o, double c) noexcept {
    return o + Dual<N>(c);
}
template <std::size_t N> constexpr Dual<N> operator-(double c, const Dual<N>& o) noexcept {
    return Dual<N>(c) - o;
}
template <std::size_t N> constexpr Dual<N> operator-(const Dual<N>& o, double c) noexcept {
    return o - Dual<N>(c);
}
template <std::size_t N> constexpr Dual<N> operator*(double c, const Dual<N>& o) noexcept {
    Dual<N> r;
    r.val = c * o.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = c * o.d[i];
    }
    return r;
}
template <std::size_t N> constexpr Dual<N> operator*(const Dual<N>& o, double c) noexcept {
    return c * o;
}
template <std::size_t N> constexpr Dual<N> operator/(double c, const Dual<N>& o) noexcept {
    return Dual<N>(c) / o;
}
template <std::size_t N> constexpr Dual<N> operator/(const Dual<N>& o, double c) noexcept {
    return o * (1.0 / c);
}

template <std::size_t N> Dual<N> sqrt(const Dual<N>& x) noexcept {
    Dual<N> r;
    r.val = std::sqrt(x.val);
    const double deriv = 0.5 / r.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = deriv * x.d[i];
    }
    return r;
}

template <std::size_t N> Dual<N> log(const Dual<N>& x) noexcept {
    Dual<N> r;
    r.val = std::log(x.val);
    const double deriv = 1.0 / x.val;
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = deriv * x.d[i];
    }
    return r;
}

template <std::size_t N> Dual<N> exp(const Dual<N>& x) noexcept {
    Dual<N> r;
    r.val = std::exp(x.val);
    for (std::size_t i = 0; i < N; ++i) {
        r.d[i] = r.val * x.d[i];
    }
    return r;
}

constexpr double scalar_val(double x) noexcept {
    return x;
}
template <std::size_t N> constexpr double scalar_val(const Dual<N>& x) noexcept {
    return x.val;
}

/// Evaluates z / x(z) smoothly across z == 0 (Legendre-Taylor series) and
/// across z - rho < 0 (algebraic rationalization preventing cancellation).
template <typename T> T hagan_z_over_x(const T& z, const T& rho) {
    using std::log;
    using std::sqrt;
    const double z_val = scalar_val(z);
    if (std::abs(z_val) < 1e-4) {
        // x(z)/z = sum_{n=0}^4 P_n(rho) / (n + 1) * z^n + O(z^5)
        const T rho2 = rho * rho;
        const T c1 = 0.5 * rho;
        const T c2 = (3.0 * rho2 - 1.0) / 6.0;
        const T c3 = (5.0 * rho2 - 3.0) * rho / 8.0;
        const T c4 = (35.0 * rho2 * rho2 - 30.0 * rho2 + 3.0) / 40.0;
        const T x_over_z = 1.0 + z * (c1 + z * (c2 + z * (c3 + z * c4)));
        return 1.0 / x_over_z;
    }

    const T diff = z - rho;
    const T disc = diff * diff + (1.0 - rho * rho);
    const T root = sqrt(disc);
    T arg;
    if (scalar_val(diff) >= 0.0) {
        arg = (root + diff) / (1.0 - rho);
    } else {
        arg = (1.0 + rho) / (root - diff);
    }
    const T x = log(arg);
    return z / x;
}

void validate_sabr_inputs(double strike, double forward, double expiry, const SabrParams& params,
                          bool require_positive_prices) {
    if (!params.is_valid()) {
        throw std::invalid_argument("Invalid SABR parameters");
    }
    if (!std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("SABR expiry must be finite and strictly positive");
    }
    if (!std::isfinite(forward) || !std::isfinite(strike)) {
        throw std::invalid_argument("SABR forward and strike must be finite");
    }
    if (require_positive_prices) {
        if (forward + params.shift <= 0.0 || strike + params.shift <= 0.0) {
            throw std::invalid_argument(
                "Shifted SABR forward and strike must be strictly positive");
        }
    }
}

inline double stable_log_ratio(double f, double k) noexcept {
    if (std::abs(f - k) <= 0.25 * (f + k)) {
        return 2.0 * std::atanh((f - k) / (f + k));
    }
    return std::log(f / k);
}

template <typename T>
T sabr_black_vol_core(double strike, double forward, double expiry, const T& alpha, const T& beta,
                      const T& rho, const T& nu, double shift) {
    using std::exp;
    const double f = forward + shift;
    const double k = strike + shift;
    const double ell = stable_log_ratio(f, k);
    const double ell2 = ell * ell;
    const double log_fk = std::log(f * k);

    const T gamma = 1.0 - beta;
    const T gamma2 = gamma * gamma;
    const T fk_gamma_half = exp(0.5 * gamma * log_fk);
    const T fk_gamma = fk_gamma_half * fk_gamma_half;

    const T z = (nu / alpha) * fk_gamma_half * ell;
    const T z_over_x = hagan_z_over_x(z, rho);

    const T log_denom = 1.0 + (gamma2 / 24.0) * ell2 + (gamma2 * gamma2 / 1920.0) * (ell2 * ell2);
    const T time_corr = 1.0 + ((gamma2 / 24.0) * (alpha * alpha) / fk_gamma +
                               0.25 * (rho * beta * nu * alpha) / fk_gamma_half +
                               ((2.0 - 3.0 * rho * rho) / 24.0) * (nu * nu)) *
                                  expiry;

    return (alpha / (fk_gamma_half * log_denom)) * z_over_x * time_corr;
}

} // namespace

double sabr_implied_vol(double strike, double forward, double expiry, const SabrParams& params) {
    validate_sabr_inputs(strike, forward, expiry, params, true);
    return sabr_black_vol_core<double>(strike, forward, expiry, params.alpha, params.beta,
                                       params.rho, params.nu, params.shift);
}

double sabr_atm_vol(double forward, double expiry, const SabrParams& params) {
    validate_sabr_inputs(forward, forward, expiry, params, true);
    const double f = forward + params.shift;
    const double gamma = 1.0 - params.beta;
    const double f_gamma = std::pow(f, gamma);
    const double f_2gamma = f_gamma * f_gamma;
    const double time_corr =
        1.0 + ((gamma * gamma / 24.0) * (params.alpha * params.alpha) / f_2gamma +
               0.25 * (params.rho * params.beta * params.nu * params.alpha) / f_gamma +
               ((2.0 - 3.0 * params.rho * params.rho) / 24.0) * (params.nu * params.nu)) *
                  expiry;
    return (params.alpha / f_gamma) * time_corr;
}

double sabr_normal_vol(double strike, double forward, double expiry, const SabrParams& params) {
    const bool exact_normal = (std::abs(params.beta) < 1e-12);
    validate_sabr_inputs(strike, forward, expiry, params, !exact_normal);

    if (exact_normal) {
        // Exact beta == 0 normal SABR limit (valid for arbitrary signed F, K).
        const double zeta = (params.nu / params.alpha) * (forward - strike);
        const double z_over_x = hagan_z_over_x<double>(zeta, params.rho);
        const double time_corr =
            1.0 + ((2.0 - 3.0 * params.rho * params.rho) / 24.0) * (params.nu * params.nu) * expiry;
        return params.alpha * z_over_x * time_corr;
    }

    const double f = forward + params.shift;
    const double k = strike + params.shift;
    const double ell = stable_log_ratio(f, k);
    const double gamma = 1.0 - params.beta;
    const double fk_gamma_half = std::pow(f * k, 0.5 * gamma);
    const double fk_gamma = fk_gamma_half * fk_gamma_half;

    // sinh(x)/x expansion avoids cancellation when |gamma * ell| is small.
    auto sinhc = [](double x) noexcept -> double {
        if (std::abs(x) < 1e-3) {
            const double x2 = x * x;
            return 1.0 + x2 / 6.0 + (x2 * x2) / 120.0;
        }
        return std::sinh(x) / x;
    };

    // Ratio (f - k) / ((f^gamma - k^gamma) / gamma) = (fk)^{beta/2} * sinhc(ell/2) /
    // sinhc(gamma*ell/2)
    const double fk_beta_half = std::pow(f * k, 0.5 * params.beta);
    const double cev_scale = fk_beta_half * sinhc(0.5 * ell) / sinhc(0.5 * gamma * ell);
    const double zeta = (params.nu / params.alpha) * fk_gamma_half * ell * sinhc(0.5 * gamma * ell);
    const double z_over_x = hagan_z_over_x<double>(zeta, params.rho);

    const double time_corr =
        1.0 +
        ((-params.beta * (2.0 - params.beta) / 24.0) * (params.alpha * params.alpha) / fk_gamma +
         0.25 * (params.rho * params.beta * params.nu * params.alpha) / fk_gamma_half +
         ((2.0 - 3.0 * params.rho * params.rho) / 24.0) * (params.nu * params.nu)) *
            expiry;

    return params.alpha * cev_scale * z_over_x * time_corr;
}

SabrJacobian sabr_implied_vol_with_jacobian(double strike, double forward, double expiry,
                                            const SabrParams& params) {
    validate_sabr_inputs(strike, forward, expiry, params, true);

    using D4 = Dual<4>;
    const D4 alpha(params.alpha, 0);
    const D4 beta(params.beta, 1);
    const D4 rho(params.rho, 2);
    const D4 nu(params.nu, 3);

    const D4 res =
        sabr_black_vol_core<D4>(strike, forward, expiry, alpha, beta, rho, nu, params.shift);

    SabrJacobian jac;
    jac.vol = res.val;
    jac.d_alpha = res.d[0];
    jac.d_beta = res.d[1];
    jac.d_rho = res.d[2];
    jac.d_nu = res.d[3];
    return jac;
}

std::vector<double> sabr_implied_vols(const std::vector<double>& strikes, double forward,
                                      double expiry, const SabrParams& params) {
    std::vector<double> vols;
    vols.reserve(strikes.size());
    for (double k : strikes) {
        vols.push_back(sabr_implied_vol(k, forward, expiry, params));
    }
    return vols;
}

double sabr_solve_alpha_from_atm(double atm_vol, double forward, double expiry, double beta,
                                 double rho, double nu, double shift) {
    if (!std::isfinite(atm_vol) || atm_vol <= 0.0 || !std::isfinite(forward) ||
        forward + shift <= 0.0 || !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(beta) ||
        beta < 0.0 || beta > 1.0 || !std::isfinite(rho) || std::abs(rho) >= 1.0 ||
        !std::isfinite(nu) || nu < 0.0 || !std::isfinite(shift) || shift < 0.0) {
        throw std::invalid_argument("Invalid arguments to sabr_solve_alpha_from_atm");
    }

    const double f = forward + shift;
    const double gamma = 1.0 - beta;
    const double d1 = std::pow(f, gamma);
    const double d2 = d1 * d1;
    const double d3 = d2 * d1;

    // Cubic: c3 * alpha^3 + c2 * alpha^2 + c1 * alpha - atm_vol = 0
    const double c3 = (gamma * gamma * expiry) / (24.0 * d3);
    const double c2 = (rho * beta * nu * expiry) / (4.0 * d2);
    const double c1 = (1.0 + ((2.0 - 3.0 * rho * rho) / 24.0) * nu * nu * expiry) / d1;

    auto eval_cubic = [&](double a) noexcept { return ((c3 * a + c2) * a + c1) * a - atm_vol; };
    auto eval_deriv = [&](double a) noexcept { return (3.0 * c3 * a + 2.0 * c2) * a + c1; };

    // Scan from 0 upward to bracket the smallest positive root (Hagan/West rule).
    const double a_scale = atm_vol * d1;
    double lo = 0.0;
    double hi = std::max(1e-6, a_scale * 0.25);
    const double max_hi = std::max(10.0, a_scale * 20.0);
    while (eval_cubic(hi) < 0.0 && hi < max_hi) {
        lo = hi;
        hi *= 1.5;
    }
    if (eval_cubic(hi) < 0.0) {
        return a_scale;
    }

    // Refine smallest positive root via safeguarded Newton-bisection.
    double x = 0.5 * (lo + hi);
    for (int iter = 0; iter < 60; ++iter) {
        const double fx = eval_cubic(x);
        if (std::abs(fx) < 1e-15 * std::max(1.0, atm_vol)) {
            return x;
        }
        if (fx < 0.0) {
            lo = x;
        } else {
            hi = x;
        }
        const double dfx = eval_deriv(x);
        double next_x = (std::abs(dfx) > 1e-18) ? (x - fx / dfx) : 0.5 * (lo + hi);
        if (!(next_x > lo && next_x < hi)) {
            next_x = 0.5 * (lo + hi);
        }
        if (std::abs(next_x - x) <= 1e-14 * std::max(1.0, x)) {
            return next_x;
        }
        x = next_x;
    }
    return x;
}

} // namespace volsurf
