#include "volsurf/mc_pricer.hpp"
#include "volsurf/detail/local_vol_grid.hpp"
#include "volsurf/detail/math_constants.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace volsurf {
namespace {

using detail::normal_cdf;

[[nodiscard]] inline double bs_spot_vanilla(bool is_call, double spot, double strike, double expiry,
                                            double vol, double r, double q) {
    const double df = std::exp(-r * expiry);
    const double fwd = spot * std::exp((r - q) * expiry);
    return is_call ? black_call_price(fwd, strike, expiry, vol, df)
                   : black_put_price(fwd, strike, expiry, vol, df);
}

[[nodiscard]] constexpr bool is_barrier_type(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::DownAndOutCall || t == ExoticPayoffType::UpAndOutPut ||
           t == ExoticPayoffType::DownAndInPut || t == ExoticPayoffType::UpAndInCall;
}

[[nodiscard]] constexpr bool is_down_barrier(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::DownAndOutCall || t == ExoticPayoffType::DownAndInPut;
}

[[nodiscard]] constexpr bool is_knock_out(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::DownAndOutCall || t == ExoticPayoffType::UpAndOutPut;
}

[[nodiscard]] constexpr bool is_asian_type(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::ArithmeticAsianCall || t == ExoticPayoffType::ArithmeticAsianPut;
}

[[nodiscard]] constexpr bool is_forward_start_type(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::ForwardStartCall || t == ExoticPayoffType::ForwardStartPut;
}

[[nodiscard]] constexpr bool is_call_payoff(ExoticPayoffType t) noexcept {
    return t == ExoticPayoffType::DownAndOutCall || t == ExoticPayoffType::UpAndInCall ||
           t == ExoticPayoffType::ArithmeticAsianCall || t == ExoticPayoffType::ForwardStartCall;
}

void validate_exotic_spec(const ExoticOptionSpec& spec) {
    if (!std::isfinite(spec.spot) || spec.spot <= 0.0 || !std::isfinite(spec.expiry) ||
        spec.expiry <= 0.0 || !std::isfinite(spec.risk_free_rate) ||
        !std::isfinite(spec.dividend_yield)) {
        throw std::invalid_argument("ExoticOptionSpec: invalid spot, expiry, or rates");
    }
    if (is_forward_start_type(spec.type)) {
        if (!std::isfinite(spec.start_time) || spec.start_time <= 0.0 ||
            spec.start_time >= spec.expiry) {
            throw std::invalid_argument("ForwardStart option requires 0 < start_time < expiry");
        }
        if (!std::isfinite(spec.forward_moneyness) || spec.forward_moneyness <= 0.0) {
            throw std::invalid_argument("ForwardStart option requires positive forward_moneyness");
        }
    } else {
        if (!std::isfinite(spec.strike) || spec.strike <= 0.0) {
            throw std::invalid_argument("ExoticOptionSpec: strike must be positive");
        }
        if (is_barrier_type(spec.type) && (!std::isfinite(spec.barrier) || spec.barrier <= 0.0)) {
            throw std::invalid_argument("Barrier option requires positive barrier level");
        }
    }
}

[[nodiscard]] double interpolate_surface_atm_vol(const MultiExpiryCalibrationResult& surface,
                                                 double target_expiry) {
    const std::size_t nt = surface.expiries.size();
    std::vector<double> atm_vars(nt, 0.0);
    for (std::size_t i = 0; i < nt; ++i) {
        const double t = surface.expiries[i];
        const double f = surface.forwards[i];
        double v = 0.20;
        if (surface.model_name == "SABR" && surface.sabr_slices.size() == nt) {
            v = sabr_atm_vol(f, t, surface.sabr_slices[i]);
        } else if (surface.model_name == "SSVI" && surface.ssvi_params.theta.size() == nt) {
            v = std::sqrt(surface.ssvi_params.theta[i] / t);
        } else if (surface.svi_slices.size() == nt) {
            v = svi_implied_vol(0.0, t, surface.svi_slices[i]);
        }
        atm_vars[i] = v * v * t;
    }

    if (nt == 1 || target_expiry <= surface.expiries.front()) {
        return std::sqrt(atm_vars.front() / surface.expiries.front());
    }
    if (target_expiry >= surface.expiries.back()) {
        const double t_last = surface.expiries.back();
        return std::sqrt(atm_vars.back() / t_last);
    }
    const auto it =
        std::upper_bound(surface.expiries.begin(), surface.expiries.end(), target_expiry);
    const std::size_t hi = static_cast<std::size_t>(it - surface.expiries.begin());
    const std::size_t lo = hi - 1;
    const double alpha =
        (target_expiry - surface.expiries[lo]) / (surface.expiries[hi] - surface.expiries[lo]);
    const double w_interp = atm_vars[lo] + alpha * (atm_vars[hi] - atm_vars[lo]);
    return std::sqrt(std::max(1e-8, w_interp / target_expiry));
}

/// Fast SplitMix64 hash + xoshiro256++ deterministic PRNG for zero-contention substreams.
class Xoshiro256PlusPlus {
public:
    static constexpr std::uint64_t splitmix64(std::uint64_t& x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        std::uint64_t z = x;
        z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31U);
    }

    explicit constexpr Xoshiro256PlusPlus(std::uint64_t seed) noexcept {
        std::uint64_t state = seed;
        s_[0] = splitmix64(state);
        s_[1] = splitmix64(state);
        s_[2] = splitmix64(state);
        s_[3] = splitmix64(state);
    }

    [[nodiscard]] constexpr std::uint64_t next_u64() noexcept {
        const std::uint64_t result = std::rotl(s_[0] + s_[3], 23) + s_[0];
        const std::uint64_t t = s_[1] << 17U;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return result;
    }

    // Uniform sample in [-1.0, 1.0) using exact 53-bit significand mantissa
    [[nodiscard]] constexpr double next_sym_unit() noexcept {
        constexpr double kScale = 0x1.0p-52;
        return static_cast<double>(next_u64() >> 11U) * kScale - 1.0;
    }

private:
    std::array<std::uint64_t, 4> s_{};
};

struct PolarNormalPair {
    double z0{0.0};
    double z1{0.0};
};

[[nodiscard]] inline PolarNormalPair draw_polar_pair(Xoshiro256PlusPlus& rng) noexcept {
    while (true) {
        const double u = rng.next_sym_unit();
        const double v = rng.next_sym_unit();
        const double s = u * u + v * v;
        if (s > 1e-18 && s < 1.0) {
            const double mul = std::sqrt(-2.0 * std::log(s) / s);
            return {u * mul, v * mul};
        }
    }
}

struct McStepData {
    double dt{0.0};
    double sqrt_dt{0.0};
    double carry_dt{0.0};
    double bs_drift_dt{0.0};
    double inv_bs_var_dt{0.0};
    double log_fwd{0.0};
    detail::LocalVolUniformLut::TimeRowSlice lv_row{};
};

struct BatchAccumulator {
    std::size_t count{0};
    double mean{0.0};
    double m2{0.0};
    double sum_arith_cv{0.0};
    double sum_prob{0.0};
};

enum class PayoffFamily : std::uint8_t { Barrier = 0, Asian = 1, ForwardStart = 2 };

struct McSimContext {
    double spot{0.0};
    double strike{0.0};
    double forward_moneyness{1.0};
    double log_s0{0.0};
    double log_h{0.0};
    double df{1.0};
    double flat_atm_vol{0.2};
    double bs_var{0.04};
    double cv_target_mean{0.0};
    std::size_t start_step_idx{0};
    bool is_call{true};
    bool is_down{true};
    bool is_ko{true};
    bool use_brownian_bridge{true};
    const detail::LocalVolUniformLut* lv_lut{nullptr};
    std::span<const McStepData> steps;
};

[[nodiscard]] inline double update_barrier_surv(double x0, double x1, double inv_var_dt,
                                                double log_h, bool is_down, bool use_bridge,
                                                double surv) noexcept {
    if (surv <= 0.0) {
        return 0.0;
    }
    const bool breached = is_down ? (x0 <= log_h || x1 <= log_h) : (x0 >= log_h || x1 >= log_h);
    if (breached) {
        return 0.0;
    }
    if (!use_bridge) {
        return surv;
    }
    const double d0 = x0 - log_h;
    const double d1 = x1 - log_h;
    const double expo = -2.0 * d0 * d1 * inv_var_dt;
    const double p_hit = std::exp(std::min(0.0, expo));
    return surv * std::max(0.0, 1.0 - p_hit);
}

template <PayoffFamily Family, bool UseAntithetic, bool UseCV>
BatchAccumulator simulate_batch(const McSimContext& ctx, std::size_t pair_count,
                                std::uint64_t batch_seed) noexcept {
    Xoshiro256PlusPlus rng(batch_seed);
    BatchAccumulator acc;

    const std::size_t n_steps = ctx.steps.size();
    const McStepData* step_ptr = ctx.steps.data();
    const detail::LocalVolUniformLut& lv_lut = *ctx.lv_lut;
    const double inv_steps = 1.0 / static_cast<double>(n_steps);

    for (std::size_t p = 0; p < pair_count; ++p) {
        double x_loc_p = ctx.log_s0;
        double x_bs_p = ctx.log_s0;
        double w_surv_loc_p = 1.0;
        double w_surv_bs_p = 1.0;
        double sum_s_loc_p = 0.0;
        double sum_s_bs_p = 0.0;
        double sum_log_s_bs_p = 0.0;
        double s_t1_loc_p = ctx.spot;
        double s_t1_bs_p = ctx.spot;

        double x_loc_m = ctx.log_s0;
        double x_bs_m = ctx.log_s0;
        double w_surv_loc_m = 1.0;
        double w_surv_bs_m = 1.0;
        double sum_s_loc_m = 0.0;
        double sum_s_bs_m = 0.0;
        double sum_log_s_bs_m = 0.0;
        double s_t1_loc_m = ctx.spot;
        double s_t1_bs_m = ctx.spot;

        double cached_z = 0.0;
        for (std::size_t k = 0; k < n_steps; ++k) {
            double z = 0.0;
            if ((k & 1U) == 0U) {
                const PolarNormalPair np = draw_polar_pair(rng);
                z = np.z0;
                cached_z = np.z1;
            } else {
                z = cached_z;
            }

            const McStepData& st = step_ptr[k];
            const double bs_step_vol_z = ctx.flat_atm_vol * st.sqrt_dt * z;

            // +z path
            {
                const double loc_var = lv_lut.eval_variance(st.lv_row, x_loc_p - st.log_fwd);
                const double sigma_loc = std::sqrt(loc_var);
                const double x_loc_next =
                    x_loc_p + (st.carry_dt - 0.5 * loc_var * st.dt) + sigma_loc * st.sqrt_dt * z;
                double x_bs_next = x_bs_p;
                if constexpr (UseCV) {
                    x_bs_next = x_bs_p + st.bs_drift_dt + bs_step_vol_z;
                }
                if constexpr (Family == PayoffFamily::Barrier) {
                    const double inv_loc_var_dt = 1.0 / std::max(1e-16, loc_var * st.dt);
                    w_surv_loc_p =
                        update_barrier_surv(x_loc_p, x_loc_next, inv_loc_var_dt, ctx.log_h,
                                            ctx.is_down, ctx.use_brownian_bridge, w_surv_loc_p);
                    if constexpr (UseCV) {
                        w_surv_bs_p =
                            update_barrier_surv(x_bs_p, x_bs_next, st.inv_bs_var_dt, ctx.log_h,
                                                ctx.is_down, ctx.use_brownian_bridge, w_surv_bs_p);
                    }
                }
                x_loc_p = x_loc_next;
                if constexpr (UseCV) {
                    x_bs_p = x_bs_next;
                }
                if constexpr (Family == PayoffFamily::Asian) {
                    sum_s_loc_p += std::exp(x_loc_p);
                    if constexpr (UseCV) {
                        sum_s_bs_p += std::exp(x_bs_p);
                        sum_log_s_bs_p += x_bs_p;
                    }
                } else if constexpr (Family == PayoffFamily::ForwardStart) {
                    if (k + 1 == ctx.start_step_idx) {
                        s_t1_loc_p = std::exp(x_loc_p);
                        if constexpr (UseCV) {
                            s_t1_bs_p = std::exp(x_bs_p);
                        }
                    }
                }
            }

            // -z antithetic path (processed in lockstep while st.lv_row stays hot in L1/registers)
            if constexpr (UseAntithetic) {
                const double loc_var = lv_lut.eval_variance(st.lv_row, x_loc_m - st.log_fwd);
                const double sigma_loc = std::sqrt(loc_var);
                const double x_loc_next =
                    x_loc_m + (st.carry_dt - 0.5 * loc_var * st.dt) - sigma_loc * st.sqrt_dt * z;
                double x_bs_next = x_bs_m;
                if constexpr (UseCV) {
                    x_bs_next = x_bs_m + st.bs_drift_dt - bs_step_vol_z;
                }
                if constexpr (Family == PayoffFamily::Barrier) {
                    const double inv_loc_var_dt = 1.0 / std::max(1e-16, loc_var * st.dt);
                    w_surv_loc_m =
                        update_barrier_surv(x_loc_m, x_loc_next, inv_loc_var_dt, ctx.log_h,
                                            ctx.is_down, ctx.use_brownian_bridge, w_surv_loc_m);
                    if constexpr (UseCV) {
                        w_surv_bs_m =
                            update_barrier_surv(x_bs_m, x_bs_next, st.inv_bs_var_dt, ctx.log_h,
                                                ctx.is_down, ctx.use_brownian_bridge, w_surv_bs_m);
                    }
                }
                x_loc_m = x_loc_next;
                if constexpr (UseCV) {
                    x_bs_m = x_bs_next;
                }
                if constexpr (Family == PayoffFamily::Asian) {
                    sum_s_loc_m += std::exp(x_loc_m);
                    if constexpr (UseCV) {
                        sum_s_bs_m += std::exp(x_bs_m);
                        sum_log_s_bs_m += x_bs_m;
                    }
                } else if constexpr (Family == PayoffFamily::ForwardStart) {
                    if (k + 1 == ctx.start_step_idx) {
                        s_t1_loc_m = std::exp(x_loc_m);
                        if constexpr (UseCV) {
                            s_t1_bs_m = std::exp(x_bs_m);
                        }
                    }
                }
            }
        }

        auto eval_payoff =
            [&](double x_end_loc, double x_end_bs, [[maybe_unused]] double w_surv_loc,
                [[maybe_unused]] double w_surv_bs, [[maybe_unused]] double sum_s_loc,
                [[maybe_unused]] double sum_s_bs, [[maybe_unused]] double sum_log_s_bs,
                [[maybe_unused]] double s_t1_loc, [[maybe_unused]] double s_t1_bs, double& out_loc,
                double& out_cv, double& out_arith_bs, double& out_prob) noexcept {
                const double s_end_loc = std::exp(x_end_loc);
                const double s_end_bs = UseCV ? std::exp(x_end_bs) : 0.0;
                if constexpr (Family == PayoffFamily::Barrier) {
                    const double van_loc =
                        ctx.df * (ctx.is_call ? std::max(0.0, s_end_loc - ctx.strike)
                                              : std::max(0.0, ctx.strike - s_end_loc));
                    out_loc = (ctx.is_ko ? w_surv_loc : (1.0 - w_surv_loc)) * van_loc;
                    if constexpr (UseCV) {
                        const double van_bs =
                            ctx.df * (ctx.is_call ? std::max(0.0, s_end_bs - ctx.strike)
                                                  : std::max(0.0, ctx.strike - s_end_bs));
                        out_cv = (ctx.is_ko ? w_surv_bs : (1.0 - w_surv_bs)) * van_bs;
                    } else {
                        out_cv = 0.0;
                    }
                    out_arith_bs = 0.0;
                    out_prob = 1.0 - w_surv_loc;
                } else if constexpr (Family == PayoffFamily::Asian) {
                    const double avg_loc = sum_s_loc * inv_steps;
                    out_loc = ctx.df * (ctx.is_call ? std::max(0.0, avg_loc - ctx.strike)
                                                    : std::max(0.0, ctx.strike - avg_loc));
                    if constexpr (UseCV) {
                        const double avg_bs = sum_s_bs * inv_steps;
                        const double geom_bs = std::exp(sum_log_s_bs * inv_steps);
                        out_arith_bs = ctx.df * (ctx.is_call ? std::max(0.0, avg_bs - ctx.strike)
                                                             : std::max(0.0, ctx.strike - avg_bs));
                        out_cv = ctx.df * (ctx.is_call ? std::max(0.0, geom_bs - ctx.strike)
                                                       : std::max(0.0, ctx.strike - geom_bs));
                    } else {
                        out_arith_bs = 0.0;
                        out_cv = 0.0;
                    }
                    out_prob = (out_loc > 0.0) ? 1.0 : 0.0;
                } else {
                    const double k_eff_loc = ctx.forward_moneyness * s_t1_loc;
                    out_loc = ctx.df * (ctx.is_call ? std::max(0.0, s_end_loc - k_eff_loc)
                                                    : std::max(0.0, k_eff_loc - s_end_loc));
                    if constexpr (UseCV) {
                        const double k_eff_bs = ctx.forward_moneyness * s_t1_bs;
                        out_cv = ctx.df * (ctx.is_call ? std::max(0.0, s_end_bs - k_eff_bs)
                                                       : std::max(0.0, k_eff_bs - s_end_bs));
                    } else {
                        out_cv = 0.0;
                    }
                    out_arith_bs = 0.0;
                    out_prob = (out_loc > 0.0) ? 1.0 : 0.0;
                }
            };

        double loc_p = 0.0, cv_p = 0.0, arith_p = 0.0, prob_p = 0.0;
        eval_payoff(x_loc_p, x_bs_p, w_surv_loc_p, w_surv_bs_p, sum_s_loc_p, sum_s_bs_p,
                    sum_log_s_bs_p, s_t1_loc_p, s_t1_bs_p, loc_p, cv_p, arith_p, prob_p);

        double est_pair = UseCV ? (ctx.cv_target_mean + (loc_p - cv_p)) : loc_p;
        double arith_pair = UseCV ? (ctx.cv_target_mean + (arith_p - cv_p)) : 0.0;
        double prob_pair = prob_p;

        if constexpr (UseAntithetic) {
            double loc_m = 0.0, cv_m = 0.0, arith_m = 0.0, prob_m = 0.0;
            eval_payoff(x_loc_m, x_bs_m, w_surv_loc_m, w_surv_bs_m, sum_s_loc_m, sum_s_bs_m,
                        sum_log_s_bs_m, s_t1_loc_m, s_t1_bs_m, loc_m, cv_m, arith_m, prob_m);
            const double est_m = UseCV ? (ctx.cv_target_mean + (loc_m - cv_m)) : loc_m;
            est_pair = 0.5 * (est_pair + est_m);
            if constexpr (UseCV) {
                arith_pair = 0.5 * (arith_pair + (ctx.cv_target_mean + (arith_m - cv_m)));
            }
            prob_pair = 0.5 * (prob_pair + prob_m);
        }

        // Exact Welford update per sample within batch
        ++acc.count;
        const double delta = est_pair - acc.mean;
        acc.mean += delta / static_cast<double>(acc.count);
        const double delta2 = est_pair - acc.mean;
        acc.m2 += delta * delta2;
        acc.sum_arith_cv += arith_pair;
        acc.sum_prob += prob_pair;
    }

    return acc;
}

template <PayoffFamily Family>
BatchAccumulator dispatch_batch(const McSimContext& ctx, std::size_t pair_count,
                                std::uint64_t batch_seed, bool use_antithetic,
                                bool use_cv) noexcept {
    if (use_antithetic) {
        return use_cv ? simulate_batch<Family, true, true>(ctx, pair_count, batch_seed)
                      : simulate_batch<Family, true, false>(ctx, pair_count, batch_seed);
    }
    return use_cv ? simulate_batch<Family, false, true>(ctx, pair_count, batch_seed)
                  : simulate_batch<Family, false, false>(ctx, pair_count, batch_seed);
}

} // namespace

double analytical_barrier_bs(ExoticPayoffType type, double spot, double strike, double barrier,
                             double expiry, double vol, double r, double q) {
    if (!is_barrier_type(type)) {
        throw std::invalid_argument("analytical_barrier_bs: payoff type is not a barrier option");
    }
    if (spot <= 0.0 || strike <= 0.0 || barrier <= 0.0 || expiry <= 0.0 || vol <= 0.0) {
        throw std::invalid_argument("analytical_barrier_bs: invalid positive inputs");
    }

    const double df_r = std::exp(-r * expiry);
    const double df_q = std::exp(-q * expiry);
    const double v = vol * std::sqrt(expiry);
    const double mu = (r - q - 0.5 * vol * vol) / (vol * vol);

    const double x1 = std::log(spot / strike) / v + (1.0 + mu) * v;
    const double x2 = std::log(spot / barrier) / v + (1.0 + mu) * v;
    const double y1 = std::log((barrier * barrier) / (spot * strike)) / v + (1.0 + mu) * v;
    const double y2 = std::log(barrier / spot) / v + (1.0 + mu) * v;

    const double h_over_s_2mu = std::pow(barrier / spot, 2.0 * mu);
    const double h_over_s_2mu1 = h_over_s_2mu * (barrier / spot) * (barrier / spot);

    auto A = [&](double phi) noexcept -> double {
        return phi * spot * df_q * normal_cdf(phi * x1) -
               phi * strike * df_r * normal_cdf(phi * (x1 - v));
    };
    auto B = [&](double phi) noexcept -> double {
        return phi * spot * df_q * normal_cdf(phi * x2) -
               phi * strike * df_r * normal_cdf(phi * (x2 - v));
    };
    auto C = [&](double phi, double eta) noexcept -> double {
        return phi * spot * df_q * h_over_s_2mu1 * normal_cdf(eta * y1) -
               phi * strike * df_r * h_over_s_2mu * normal_cdf(eta * (y1 - v));
    };
    auto D = [&](double phi, double eta) noexcept -> double {
        return phi * spot * df_q * h_over_s_2mu1 * normal_cdf(eta * y2) -
               phi * strike * df_r * h_over_s_2mu * normal_cdf(eta * (y2 - v));
    };

    switch (type) {
    case ExoticPayoffType::DownAndOutCall:
        if (spot <= barrier) {
            return 0.0;
        }
        return (strike > barrier) ? (A(+1.0) - C(+1.0, +1.0)) : (B(+1.0) - D(+1.0, +1.0));
    case ExoticPayoffType::DownAndInPut:
        if (spot <= barrier) {
            return bs_spot_vanilla(false, spot, strike, expiry, vol, r, q);
        }
        return (strike > barrier) ? (B(-1.0) - C(-1.0, +1.0) + D(-1.0, +1.0)) : A(-1.0);
    case ExoticPayoffType::UpAndOutPut:
        if (spot >= barrier) {
            return 0.0;
        }
        return (strike < barrier) ? (A(-1.0) - C(-1.0, -1.0)) : (B(-1.0) - D(-1.0, -1.0));
    case ExoticPayoffType::UpAndInCall:
        if (spot >= barrier) {
            return bs_spot_vanilla(true, spot, strike, expiry, vol, r, q);
        }
        return (strike < barrier) ? (B(+1.0) - C(+1.0, -1.0) + D(+1.0, -1.0)) : A(+1.0);
    default:
        return 0.0;
    }
}

double analytical_forward_start_bs(bool is_call, double spot, double forward_moneyness,
                                   double start_time, double expiry, double vol, double r,
                                   double q) {
    if (spot <= 0.0 || forward_moneyness <= 0.0 || start_time <= 0.0 || expiry <= start_time ||
        vol <= 0.0) {
        throw std::invalid_argument("Invalid arguments to analytical_forward_start_bs");
    }
    const double tau = expiry - start_time;
    const double fwd_unit = std::exp((r - q) * tau);
    const double df_tau = std::exp(-r * tau);
    const double unit_opt = is_call
                                ? black_call_price(fwd_unit, forward_moneyness, tau, vol, df_tau)
                                : black_put_price(fwd_unit, forward_moneyness, tau, vol, df_tau);
    return spot * std::exp(-q * start_time) * unit_opt;
}

double analytical_discrete_geom_asian_bs(bool is_call, double spot, double strike, double expiry,
                                         std::size_t n_fixings, double vol, double r, double q) {
    if (spot <= 0.0 || strike <= 0.0 || expiry <= 0.0 || n_fixings == 0 || vol <= 0.0) {
        throw std::invalid_argument("Invalid arguments to analytical_discrete_geom_asian_bs");
    }
    const double n_d = static_cast<double>(n_fixings);
    const double dt = expiry / n_d;
    const double mu_g = (r - q - 0.5 * vol * vol) * dt * 0.5 * (n_d + 1.0);
    const double var_g = vol * vol * dt * ((n_d + 1.0) * (2.0 * n_d + 1.0)) / (6.0 * n_d);
    const double std_g = std::sqrt(var_g);
    const double fwd_g = spot * std::exp(mu_g + 0.5 * var_g);
    const double df = std::exp(-r * expiry);
    const double d1 = (std::log(fwd_g / strike) + 0.5 * var_g) / std_g;
    const double d2 = d1 - std_g;

    return is_call ? df * (fwd_g * normal_cdf(d1) - strike * normal_cdf(d2))
                   : df * (strike * normal_cdf(-d2) - fwd_g * normal_cdf(-d1));
}

ExoticMcResult price_exotic_mc_from_dupire(const DupireSurfaceResult& dupire,
                                           const std::vector<double>& forwards, double flat_atm_vol,
                                           const ExoticOptionSpec& spec,
                                           const McPricerConfig& config) {
    validate_exotic_spec(spec);
    if (dupire.n_expiries() == 0 || dupire.n_strikes() == 0 ||
        forwards.size() != dupire.n_expiries()) {
        throw std::invalid_argument(
            "price_exotic_mc_from_dupire: invalid Dupire surface or forwards");
    }
    if (!std::isfinite(flat_atm_vol) || flat_atm_vol <= 0.0) {
        throw std::invalid_argument("price_exotic_mc_from_dupire: flat_atm_vol must be positive");
    }
    if (config.n_paths < 2 || config.steps_per_year == 0) {
        throw std::invalid_argument("price_exotic_mc_from_dupire: invalid MC path or step count");
    }

    const auto t_start = std::chrono::steady_clock::now();

    const detail::LocalVolSurface lv_surface(dupire, forwards, config.fallback_local_vol,
                                             config.max_local_vol);
    const detail::LocalVolUniformLut lv_lut(lv_surface, 96, 160);

    const bool is_call = is_call_payoff(spec.type);
    const bool is_barrier = is_barrier_type(spec.type);
    const bool is_down = is_down_barrier(spec.type);
    const bool is_ko = is_knock_out(spec.type);
    const bool is_asian = is_asian_type(spec.type);
    const bool is_fwd_start = is_forward_start_type(spec.type);

    std::vector<double> dt_steps;
    std::size_t start_step_idx = 0;
    const std::size_t raw_steps =
        std::max<std::size_t>(20, static_cast<std::size_t>(std::ceil(
                                      spec.expiry * static_cast<double>(config.steps_per_year))));

    if (is_fwd_start) {
        const std::size_t n1 = std::max<std::size_t>(
            5, static_cast<std::size_t>(
                   std::llround(static_cast<double>(raw_steps) * (spec.start_time / spec.expiry))));
        const std::size_t n2 = std::max<std::size_t>(5, (raw_steps > n1) ? (raw_steps - n1) : 5);
        const double dt1 = spec.start_time / static_cast<double>(n1);
        const double dt2 = (spec.expiry - spec.start_time) / static_cast<double>(n2);
        dt_steps.assign(n1, dt1);
        dt_steps.insert(dt_steps.end(), n2, dt2);
        start_step_idx = n1;
    } else {
        dt_steps.assign(raw_steps, spec.expiry / static_cast<double>(raw_steps));
    }

    const std::size_t n_steps = dt_steps.size();
    const double carry = spec.risk_free_rate - spec.dividend_yield;
    const double bs_var = flat_atm_vol * flat_atm_vol;
    const double log_s0 = std::log(spec.spot);

    std::vector<McStepData> step_table(n_steps);
    double t_curr = 0.0;
    for (std::size_t k = 0; k < n_steps; ++k) {
        const double dt = dt_steps[k];
        McStepData& sd = step_table[k];
        sd.dt = dt;
        sd.sqrt_dt = std::sqrt(dt);
        sd.carry_dt = carry * dt;
        sd.bs_drift_dt = (carry - 0.5 * bs_var) * dt;
        sd.inv_bs_var_dt = 1.0 / std::max(1e-16, bs_var * dt);
        sd.log_fwd = log_s0 + carry * t_curr;
        sd.lv_row = lv_lut.prepare_time_row(t_curr);
        t_curr += dt;
    }

    double cv_target_mean = 0.0;
    double flat_bs_exact = 0.0;
    const bool use_cv = config.use_control_variate && (!is_barrier || config.use_brownian_bridge);

    if (is_barrier) {
        flat_bs_exact =
            analytical_barrier_bs(spec.type, spec.spot, spec.strike, spec.barrier, spec.expiry,
                                  flat_atm_vol, spec.risk_free_rate, spec.dividend_yield);
        cv_target_mean = flat_bs_exact;
    } else if (is_fwd_start) {
        flat_bs_exact = analytical_forward_start_bs(is_call, spec.spot, spec.forward_moneyness,
                                                    spec.start_time, spec.expiry, flat_atm_vol,
                                                    spec.risk_free_rate, spec.dividend_yield);
        cv_target_mean = flat_bs_exact;
    } else if (is_asian) {
        cv_target_mean = analytical_discrete_geom_asian_bs(
            is_call, spec.spot, spec.strike, spec.expiry, n_steps, flat_atm_vol,
            spec.risk_free_rate, spec.dividend_yield);
    }

    if (is_barrier &&
        ((is_down && spec.spot <= spec.barrier) || (!is_down && spec.spot >= spec.barrier))) {
        ExoticMcResult imm;
        imm.flat_atm_vol = flat_atm_vol;
        imm.flat_bs_price = flat_bs_exact;
        imm.dupire_price =
            is_ko ? 0.0
                  : bs_spot_vanilla(is_call, spec.spot, spec.strike, spec.expiry, flat_atm_vol,
                                    spec.risk_free_rate, spec.dividend_yield);
        imm.ci_95_low = imm.dupire_price;
        imm.ci_95_high = imm.dupire_price;
        imm.knockout_or_exercise_prob = 1.0;
        imm.paths_simulated = 0;
        imm.time_steps = n_steps;
        return imm;
    }

    McSimContext ctx;
    ctx.spot = spec.spot;
    ctx.strike = spec.strike;
    ctx.forward_moneyness = spec.forward_moneyness;
    ctx.log_s0 = log_s0;
    ctx.log_h = is_barrier ? std::log(spec.barrier) : 0.0;
    ctx.df = std::exp(-spec.risk_free_rate * spec.expiry);
    ctx.flat_atm_vol = flat_atm_vol;
    ctx.bs_var = bs_var;
    ctx.cv_target_mean = cv_target_mean;
    ctx.start_step_idx = start_step_idx;
    ctx.is_call = is_call;
    ctx.is_down = is_down;
    ctx.is_ko = is_ko;
    ctx.use_brownian_bridge = config.use_brownian_bridge;
    ctx.lv_lut = &lv_lut;
    ctx.steps = step_table;

    const std::size_t n_pairs = config.use_antithetic ? ((config.n_paths + 1) / 2) : config.n_paths;
    const std::size_t total_paths = config.use_antithetic ? (2 * n_pairs) : n_pairs;

    // Deterministic fixed chunking independent of thread count
    constexpr std::size_t kBatchSizePairs = 512;
    const std::size_t n_batches =
        std::max<std::size_t>(1, (n_pairs + kBatchSizePairs - 1) / kBatchSizePairs);
    std::vector<BatchAccumulator> batch_results(n_batches);

    auto run_batch = [&](std::size_t b) noexcept {
        const std::size_t begin_idx = b * kBatchSizePairs;
        const std::size_t count = std::min(kBatchSizePairs, n_pairs - begin_idx);
        std::uint64_t mix_seed = config.seed ^ (b * 0x9e3779b97f4a7c15ULL);
        const std::uint64_t b_seed = Xoshiro256PlusPlus::splitmix64(mix_seed);

        if (is_barrier) {
            batch_results[b] = dispatch_batch<PayoffFamily::Barrier>(ctx, count, b_seed,
                                                                     config.use_antithetic, use_cv);
        } else if (is_asian) {
            batch_results[b] = dispatch_batch<PayoffFamily::Asian>(ctx, count, b_seed,
                                                                   config.use_antithetic, use_cv);
        } else {
            batch_results[b] = dispatch_batch<PayoffFamily::ForwardStart>(
                ctx, count, b_seed, config.use_antithetic, use_cv);
        }
    };

    const std::size_t hw_threads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t req_threads = (config.num_threads > 0) ? config.num_threads : hw_threads;
    const std::size_t n_workers = std::min(req_threads, n_batches);

    if (n_workers <= 1 || n_pairs < 1024) {
        for (std::size_t b = 0; b < n_batches; ++b) {
            run_batch(b);
        }
    } else {
        std::atomic<std::size_t> next_batch{0};
        auto worker_loop = [&]() noexcept {
            while (true) {
                const std::size_t b = next_batch.fetch_add(1, std::memory_order_relaxed);
                if (b >= n_batches) {
                    break;
                }
                run_batch(b);
            }
        };
        {
            std::vector<std::jthread> workers;
            workers.reserve(n_workers - 1);
            for (std::size_t t = 1; t < n_workers; ++t) {
                workers.emplace_back(worker_loop);
            }
            worker_loop();
        } // std::jthread destructors join deterministically here
    }

    // Deterministic parallel Welford merge (Chan et al.) in strict chunk order
    std::size_t total_count = 0;
    double mean_est = 0.0;
    double m2_est = 0.0;
    double sum_arith_cv = 0.0;
    double sum_prob = 0.0;

    for (const auto& br : batch_results) {
        if (br.count == 0) {
            continue;
        }
        if (total_count == 0) {
            total_count = br.count;
            mean_est = br.mean;
            m2_est = br.m2;
        } else {
            const double n_a = static_cast<double>(total_count);
            const double n_b = static_cast<double>(br.count);
            const double n_tot = n_a + n_b;
            const double delta = br.mean - mean_est;
            mean_est += delta * (n_b / n_tot);
            m2_est += br.m2 + delta * delta * (n_a * n_b / n_tot);
            total_count += br.count;
        }
        sum_arith_cv += br.sum_arith_cv;
        sum_prob += br.sum_prob;
    }

    const double n_samples = static_cast<double>(total_count);
    const double var_est =
        (total_count > 1) ? std::max(0.0, m2_est / static_cast<double>(total_count - 1)) : 0.0;
    const double std_err = std::sqrt(var_est / n_samples);

    ExoticMcResult res;
    res.dupire_price = std::max(0.0, mean_est);
    res.dupire_std_error = std_err;
    res.ci_95_low = std::max(0.0, res.dupire_price - 1.96 * std_err);
    res.ci_95_high = res.dupire_price + 1.96 * std_err;
    res.flat_atm_vol = flat_atm_vol;
    res.flat_bs_price = is_asian ? std::max(0.0, sum_arith_cv / n_samples) : flat_bs_exact;
    res.skew_adjustment = res.dupire_price - res.flat_bs_price;
    res.knockout_or_exercise_prob = std::clamp(sum_prob / n_samples, 0.0, 1.0);
    res.paths_simulated = total_paths;
    res.time_steps = n_steps;

    const auto t_end = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

ExoticMcResult price_exotic_mc(const MultiExpiryCalibrationResult& surface,
                               const DupireSurfaceResult& dupire, const ExoticOptionSpec& spec,
                               const McPricerConfig& config) {
    if (surface.expiries.empty() || surface.forwards.size() != dupire.n_expiries()) {
        throw std::invalid_argument("price_exotic_mc: invalid surface or forwards mismatch");
    }
    const double atm_vol = interpolate_surface_atm_vol(surface, spec.expiry);
    return price_exotic_mc_from_dupire(dupire, surface.forwards, atm_vol, spec, config);
}

} // namespace volsurf
