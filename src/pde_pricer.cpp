#include "volsurf/pde_pricer.hpp"
#include "volsurf/detail/local_vol_grid.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace volsurf {
namespace {

/// Solve tridiagonal system a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]
/// using Thomas algorithm with preallocated scratch buffers.
void solve_tridiagonal(std::size_t n, std::span<const double> a, std::span<const double> b,
                       std::span<const double> c, std::span<const double> rhs,
                       std::span<double> c_prime, std::span<double> d_prime,
                       std::span<double> sol) noexcept {
    if (n == 0) {
        return;
    }
    c_prime[0] = c[0] / b[0];
    d_prime[0] = rhs[0] / b[0];
    for (std::size_t i = 1; i < n; ++i) {
        const double denom = b[i] - a[i] * c_prime[i - 1];
        c_prime[i] = (i + 1 < n) ? (c[i] / denom) : 0.0;
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
    }
    sol[n - 1] = d_prime[n - 1];
    for (std::size_t idx = n - 1; idx > 0; --idx) {
        const std::size_t i = idx - 1;
        sol[i] = d_prime[i] - c_prime[i] * sol[i + 1];
    }
}

/// Reusable natural cubic spline interpolator for uniform-grid values f[0..n-1] on [x_min, x_max].
class UniformCubicInterpolator {
public:
    explicit UniformCubicInterpolator(std::size_t n)
        : alpha_(n, 0.0), l_(n, 1.0), mu_(n, 0.0), z_(n, 0.0), c_(n, 0.0),
          b_(n > 0 ? n - 1 : 0, 0.0), d_(n > 0 ? n - 1 : 0, 0.0) {}

    void fit(double x_min, double dx, std::span<const double> y) noexcept {
        x_min_ = x_min;
        dx_ = dx;
        y_ = y;
        const std::size_t n = y_.size();
        const std::size_t m = n - 1;
        const double inv_dx = 1.0 / dx_;
        for (std::size_t i = 1; i < m; ++i) {
            alpha_[i] = 3.0 * inv_dx * (y_[i + 1] - 2.0 * y_[i] + y_[i - 1]);
        }
        l_[0] = 1.0;
        mu_[0] = 0.0;
        z_[0] = 0.0;
        for (std::size_t i = 1; i < m; ++i) {
            l_[i] = 4.0 * dx_ - dx_ * mu_[i - 1];
            mu_[i] = dx_ / l_[i];
            z_[i] = (alpha_[i] - dx_ * z_[i - 1]) / l_[i];
        }
        std::fill(c_.begin(), c_.end(), 0.0);
        for (std::size_t idx = m; idx > 0; --idx) {
            const std::size_t j = idx - 1;
            if (j > 0) {
                c_[j] = z_[j] - mu_[j] * c_[j + 1];
            }
            b_[j] = (y_[j + 1] - y_[j]) * inv_dx - dx_ * (c_[j + 1] + 2.0 * c_[j]) / 3.0;
            d_[j] = (c_[j + 1] - c_[j]) / (3.0 * dx_);
        }
    }

    [[nodiscard]] double eval(double x) const noexcept {
        const std::size_t n = y_.size();
        const double x_max = x_min_ + static_cast<double>(n - 1) * dx_;
        if (x <= x_min_) {
            return y_.front();
        }
        if (x >= x_max) {
            return y_.back();
        }
        const double pos = (x - x_min_) / dx_;
        const std::size_t j = std::min(n - 2, static_cast<std::size_t>(std::floor(pos)));
        const double h = x - (x_min_ + static_cast<double>(j) * dx_);
        return y_[j] + h * (b_[j] + h * (c_[j] + h * d_[j]));
    }

private:
    double x_min_{0.0};
    double dx_{1.0};
    std::span<const double> y_{};
    std::vector<double> alpha_;
    std::vector<double> l_;
    std::vector<double> mu_;
    std::vector<double> z_;
    std::vector<double> c_;
    std::vector<double> b_;
    std::vector<double> d_;
};

/// Build a short-end augmented Dupire grid on [0, T0] using linear total-variance scaling
/// w(t, k) = (t / T0) * w(T0, k) while preserving the caller's exact `dupire.local_vols` on [T0+,
/// T_M].
void build_short_end_augmented_dupire(
    const std::vector<double>& expiries, const std::vector<double>& forwards,
    const std::vector<double>& target_strikes, const std::vector<double>& target_vols,
    const DupireSurfaceResult& dupire, DupireSurfaceResult& out_dupire,
    std::vector<double>& out_forwards, std::vector<std::size_t>& out_read_rows) {
    const std::size_t nt = expiries.size();
    const std::size_t nk_tgt = target_strikes.size();
    const std::size_t nk_dup = dupire.n_strikes();
    const double t0 = expiries.front();
    const double f0 = forwards.front();

    // Natural cubic spline over w(T0, k) at target strikes for smooth short-end derivatives
    std::vector<double> k_t0(nk_tgt);
    std::vector<double> w_t0(nk_tgt);
    for (std::size_t j = 0; j < nk_tgt; ++j) {
        k_t0[j] = std::log(target_strikes[j] / f0);
        const double v = target_vols[j];
        w_t0[j] = v * v * t0;
    }

    // Simple natural cubic spline along k_t0
    std::vector<double> b_sp, c_sp, d_sp;
    if (nk_tgt >= 3) {
        const std::size_t m = nk_tgt - 1;
        std::vector<double> h(m);
        for (std::size_t i = 0; i < m; ++i) {
            h[i] = k_t0[i + 1] - k_t0[i];
        }
        std::vector<double> alpha(nk_tgt, 0.0);
        for (std::size_t i = 1; i < m; ++i) {
            alpha[i] = 3.0 * ((w_t0[i + 1] - w_t0[i]) / h[i] - (w_t0[i] - w_t0[i - 1]) / h[i - 1]);
        }
        std::vector<double> l(nk_tgt, 1.0), mu(nk_tgt, 0.0), z(nk_tgt, 0.0);
        for (std::size_t i = 1; i < m; ++i) {
            l[i] = 2.0 * (k_t0[i + 1] - k_t0[i - 1]) - h[i - 1] * mu[i - 1];
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }
        c_sp.assign(nk_tgt, 0.0);
        b_sp.assign(m, 0.0);
        d_sp.assign(m, 0.0);
        for (std::size_t idx = m; idx > 0; --idx) {
            const std::size_t j = idx - 1;
            if (j > 0) {
                c_sp[j] = z[j] - mu[j] * c_sp[j + 1];
            }
            b_sp[j] = (w_t0[j + 1] - w_t0[j]) / h[j] - h[j] * (c_sp[j + 1] + 2.0 * c_sp[j]) / 3.0;
            d_sp[j] = (c_sp[j + 1] - c_sp[j]) / (3.0 * h[j]);
        }
    }

    auto eval_w_t0 = [&](double k, double& w, double& dw, double& d2w) {
        if (nk_tgt < 3) {
            w = w_t0.front();
            dw = 0.0;
            d2w = 0.0;
            return;
        }
        if (k <= k_t0.front()) {
            w = w_t0.front() + b_sp.front() * (k - k_t0.front());
            dw = b_sp.front();
            d2w = 0.0;
            return;
        }
        if (k >= k_t0.back()) {
            const std::size_t last = nk_tgt - 2;
            const double hl = k_t0.back() - k_t0[last];
            const double sl = b_sp[last] + 2.0 * c_sp[last] * hl + 3.0 * d_sp[last] * hl * hl;
            w = w_t0.back() + sl * (k - k_t0.back());
            dw = sl;
            d2w = 0.0;
            return;
        }
        const auto it = std::upper_bound(k_t0.begin(), k_t0.end(), k);
        const std::size_t j = static_cast<std::size_t>(it - k_t0.begin()) - 1;
        const double dx = k - k_t0[j];
        w = w_t0[j] + dx * (b_sp[j] + dx * (c_sp[j] + dx * d_sp[j]));
        dw = b_sp[j] + dx * (2.0 * c_sp[j] + 3.0 * d_sp[j] * dx);
        d2w = 2.0 * c_sp[j] + 6.0 * d_sp[j] * dx;
    };

    constexpr std::size_t n_pre = 8;
    out_dupire.strikes = dupire.strikes;
    out_dupire.expiries.clear();
    out_forwards.clear();
    out_read_rows.resize(nt);

    for (std::size_t m = 1; m <= n_pre; ++m) {
        const double alpha = static_cast<double>(m) / static_cast<double>(n_pre);
        out_dupire.expiries.push_back(t0 * alpha);
        out_forwards.push_back(f0);
    }
    out_read_rows[0] = n_pre - 1;
    for (std::size_t i = 0; i < nt; ++i) {
        out_dupire.expiries.push_back((i == 0) ? (t0 + 1e-6) : expiries[i]);
        out_forwards.push_back(forwards[i]);
        if (i > 0) {
            out_read_rows[i] = n_pre + i;
        }
    }

    const std::size_t nt_tot = out_dupire.expiries.size();
    out_dupire.local_vols.assign(nt_tot * nk_dup, std::numeric_limits<double>::quiet_NaN());
    out_dupire.valid_mask.assign(nt_tot * nk_dup, 0);

    for (std::size_t m = 0; m < n_pre; ++m) {
        const double alpha = static_cast<double>(m + 1) / static_cast<double>(n_pre);
        for (std::size_t j = 0; j < nk_dup; ++j) {
            const double k = std::log(dupire.strikes[j] / f0);
            double w = 0.0, dw = 0.0, d2w = 0.0;
            eval_w_t0(k, w, dw, d2w);
            if (w > 1e-14) {
                const double g_t =
                    total_variance_butterfly_g(k, alpha * w, alpha * dw, alpha * d2w);
                if (g_t > 1e-8) {
                    out_dupire.local_vols[m * nk_dup + j] =
                        std::min(3.0, std::sqrt((w / t0) / g_t));
                    out_dupire.valid_mask[m * nk_dup + j] = 1;
                }
            }
        }
    }
    for (std::size_t i = 0; i < nt; ++i) {
        for (std::size_t j = 0; j < nk_dup; ++j) {
            const std::size_t src = i * nk_dup + j;
            const std::size_t dst = (n_pre + i) * nk_dup + j;
            out_dupire.local_vols[dst] = dupire.local_vols[src];
            out_dupire.valid_mask[dst] = dupire.valid_mask[src];
        }
    }
}

DupireRoundtripResult run_roundtrip_common(const std::vector<double>& expiries,
                                           const std::vector<double>& forwards,
                                           const std::vector<double>& target_strikes,
                                           const std::vector<double>& target_vols,
                                           const DupireSurfaceResult& dupire,
                                           const PdePricerConfig& config) {
    const auto t_start = std::chrono::steady_clock::now();
    const std::size_t nt = expiries.size();
    const std::size_t nk = target_strikes.size();

    DupireSurfaceResult aug_dupire;
    std::vector<double> aug_forwards;
    std::vector<std::size_t> read_rows;
    build_short_end_augmented_dupire(expiries, forwards, target_strikes, target_vols, dupire,
                                     aug_dupire, aug_forwards, read_rows);

    const std::vector<double> aug_prices =
        solve_dupire_forward_pde(aug_dupire, aug_forwards, target_strikes, config);

    DupireRoundtripResult res;
    res.expiries = expiries;
    res.forwards = forwards;
    res.strikes = target_strikes;
    res.target_implied_vols = target_vols;
    res.pde_prices.resize(nt * nk, 0.0);
    res.pde_implied_vols.assign(nt * nk, std::numeric_limits<double>::quiet_NaN());
    res.error_bps.assign(nt * nk, std::numeric_limits<double>::quiet_NaN());
    res.total_nodes = nt * nk;

    double sq_err_bps = 0.0;
    double max_abs_bps = 0.0;
    std::size_t valid = 0;

    for (std::size_t i = 0; i < nt; ++i) {
        const double t = expiries[i];
        const double f = forwards[i];
        const std::size_t src_row = read_rows[i];
        for (std::size_t j = 0; j < nk; ++j) {
            const std::size_t idx = i * nk + j;
            const double k = target_strikes[j];
            const double price = aug_prices[src_row * nk + j];
            res.pde_prices[idx] = price;
            const double intrinsic = std::max(0.0, f - k);
            if (!std::isfinite(price) || price <= intrinsic + 1e-12 * f || price >= f - 1e-12 * f) {
                continue;
            }
            try {
                const double iv = black_implied_vol(price, f, k, t, OptionType::Call, 1.0);
                if (std::isfinite(iv)) {
                    res.pde_implied_vols[idx] = iv;
                    const double err_bps = (iv - target_vols[idx]) * 1e4;
                    res.error_bps[idx] = err_bps;
                    sq_err_bps += err_bps * err_bps;
                    max_abs_bps = std::max(max_abs_bps, std::abs(err_bps));
                    ++valid;
                }
            } catch (const std::exception&) {
                // Leave deep wing out-of-bounds numerical floor as NaN
            }
        }
    }

    res.valid_nodes = valid;
    res.rmse_bps = (valid > 0) ? std::sqrt(sq_err_bps / static_cast<double>(valid)) : 0.0;
    res.max_abs_error_bps = max_abs_bps;
    res.passed = (valid == res.total_nodes) && std::isfinite(res.rmse_bps);

    const auto t_end = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

} // namespace

std::vector<double> solve_dupire_forward_pde(const DupireSurfaceResult& dupire,
                                             const std::vector<double>& forwards,
                                             const std::vector<double>& target_strikes,
                                             const PdePricerConfig& config) {
    if (dupire.n_expiries() == 0 || dupire.n_strikes() == 0 ||
        forwards.size() != dupire.n_expiries() || target_strikes.empty()) {
        throw std::invalid_argument("solve_dupire_forward_pde: invalid inputs");
    }
    if (config.n_space < 21 || !(config.x_max > config.x_min) || config.x_min >= 0.0 ||
        config.x_max <= 0.0) {
        throw std::invalid_argument("solve_dupire_forward_pde: invalid spatial grid configuration");
    }

    // Ensure odd spatial count and symmetric range around 0 when x_min == -x_max so x = 0 hits a
    // node
    const std::size_t nx = (config.n_space % 2 == 0) ? (config.n_space + 1) : config.n_space;
    const double dx = (config.x_max - config.x_min) / static_cast<double>(nx - 1);
    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_2dx = 1.0 / (2.0 * dx);

    std::vector<double> x_grid(nx);
    std::vector<double> u(nx);
    for (std::size_t j = 0; j < nx; ++j) {
        x_grid[j] = config.x_min + static_cast<double>(j) * dx;
        u[j] = std::max(0.0, 1.0 - std::exp(x_grid[j]));
    }
    const double left_bc = 1.0 - std::exp(config.x_min);
    const double right_bc = 0.0;

    const detail::LocalVolSurface lv_lookup(dupire, forwards, config.fallback_local_vol,
                                            config.max_local_vol);

    const std::size_t n_int = nx - 2;
    std::vector<double> sub(n_int, 0.0);
    std::vector<double> diag(n_int, 0.0);
    std::vector<double> sup(n_int, 0.0);
    std::vector<double> rhs(n_int, 0.0);
    std::vector<double> u_next(n_int, 0.0);
    std::vector<double> c_prime(n_int, 0.0);
    std::vector<double> d_prime(n_int, 0.0);
    UniformCubicInterpolator interp(nx);

    auto advance_step = [&](double t_eval, double dt, double theta) {
        for (std::size_t idx = 0; idx < n_int; ++idx) {
            const std::size_t j = idx + 1;
            const double lv = lv_lookup.eval(t_eval, x_grid[j]);
            const double diff = 0.5 * lv * lv;
            const double alpha_j = diff * (inv_dx2 + inv_2dx);
            const double gamma_j = diff * (inv_dx2 - inv_2dx);
            const double beta_j = alpha_j + gamma_j;

            sub[idx] = -theta * dt * alpha_j;
            diag[idx] = 1.0 + theta * dt * beta_j;
            sup[idx] = -theta * dt * gamma_j;

            const double lu_j = alpha_j * u[j - 1] - beta_j * u[j] + gamma_j * u[j + 1];
            rhs[idx] = u[j] + (1.0 - theta) * dt * lu_j;
            if (idx == 0) {
                rhs[idx] += theta * dt * alpha_j * left_bc;
            }
            if (idx + 1 == n_int) {
                rhs[idx] += theta * dt * gamma_j * right_bc;
            }
        }
        solve_tridiagonal(n_int, sub, diag, sup, rhs, c_prime, d_prime, u_next);
        u[0] = left_bc;
        for (std::size_t idx = 0; idx < n_int; ++idx) {
            u[idx + 1] = u_next[idx];
        }
        u[nx - 1] = right_bc;
    };

    const std::size_t nt = dupire.n_expiries();
    const std::size_t nk_out = target_strikes.size();
    std::vector<double> prices(nt * nk_out, 0.0);

    double t_curr = 0.0;
    std::size_t rannacher_remaining = config.rannacher_steps;

    for (std::size_t m = 0; m < nt; ++m) {
        const double t_target = dupire.expiries[m];
        const double interval = t_target - t_curr;
        if (interval > 0.0) {
            const std::size_t n_steps =
                std::max(config.min_steps_per_interval,
                         static_cast<std::size_t>(std::ceil(
                             interval * static_cast<double>(config.time_steps_per_year))));
            const double dt = interval / static_cast<double>(n_steps);

            for (std::size_t step = 0; step < n_steps; ++step) {
                if (rannacher_remaining > 0) {
                    // Two implicit half-steps (theta = 1.0) smooth initial payoff kink
                    const double half_dt = 0.5 * dt;
                    advance_step(t_curr + 0.5 * half_dt, half_dt, 1.0);
                    t_curr += half_dt;
                    --rannacher_remaining;

                    if (rannacher_remaining > 0) {
                        advance_step(t_curr + 0.5 * half_dt, half_dt, 1.0);
                        t_curr += half_dt;
                        --rannacher_remaining;
                    } else {
                        advance_step(t_curr + 0.5 * half_dt, half_dt, 0.5);
                        t_curr += half_dt;
                    }
                } else {
                    advance_step(t_curr + 0.5 * dt, dt, 0.5);
                    t_curr += dt;
                }
            }
            t_curr = t_target;
        }

        // Read out undiscounted option prices C(T_m, K_j) = F_m * u(T_m, ln(K_j / F_m))
        interp.fit(config.x_min, dx, u);
        const double fwd = forwards[m];
        for (std::size_t j = 0; j < nk_out; ++j) {
            const double x = std::log(target_strikes[j] / fwd);
            prices[m * nk_out + j] = fwd * interp.eval(x);
        }
    }

    return prices;
}

DupireRoundtripResult validate_dupire_roundtrip(const MultiExpiryCalibrationResult& surface,
                                                const DupireSurfaceResult& dupire,
                                                const std::vector<double>& eval_strikes,
                                                const PdePricerConfig& config) {
    const std::vector<double>& strikes = eval_strikes.empty() ? dupire.strikes : eval_strikes;
    const std::size_t nt = surface.expiries.size();
    const std::size_t nk = strikes.size();
    if (nt == 0 || nt != dupire.n_expiries() || nk == 0) {
        throw std::invalid_argument(
            "validate_dupire_roundtrip: mismatched or empty surface/dupire");
    }

    std::vector<double> target_vols;
    target_vols.reserve(nt * nk);
    for (std::size_t i = 0; i < nt; ++i) {
        if (surface.model_name == "SABR" && surface.sabr_slices.size() == nt) {
            const auto vols = sabr_implied_vols(strikes, surface.forwards[i], surface.expiries[i],
                                                surface.sabr_slices[i]);
            target_vols.insert(target_vols.end(), vols.begin(), vols.end());
        } else if ((surface.model_name == "SVI" || surface.model_name == "SSVI") &&
                   surface.svi_slices.size() == nt) {
            const auto vols = svi_implied_vols(strikes, surface.forwards[i], surface.expiries[i],
                                               surface.svi_slices[i]);
            target_vols.insert(target_vols.end(), vols.begin(), vols.end());
        } else {
            throw std::invalid_argument("validate_dupire_roundtrip: unsupported surface model");
        }
    }

    return run_roundtrip_common(surface.expiries, surface.forwards, strikes, target_vols, dupire,
                                config);
}

DupireRoundtripResult validate_grid_dupire_roundtrip(const SurfaceGrid& reference_grid,
                                                     const DupireSurfaceResult& dupire,
                                                     const PdePricerConfig& config) {
    if (!reference_grid.is_valid() || reference_grid.n_expiries() != dupire.n_expiries()) {
        throw std::invalid_argument(
            "validate_grid_dupire_roundtrip: invalid grid or size mismatch");
    }
    return run_roundtrip_common(reference_grid.expiries, reference_grid.forwards,
                                reference_grid.strikes, reference_grid.implied_vols, dupire,
                                config);
}

} // namespace volsurf
