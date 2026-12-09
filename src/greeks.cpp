#include "volsurf/greeks.hpp"
#include "volsurf/detail/math_constants.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace volsurf {
namespace {

using detail::normal_cdf;
using detail::normal_pdf;

} // namespace

BlackGreeks compute_black_greeks(double forward, double strike, double expiry, double vol,
                                 OptionType type, double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0 || !std::isfinite(vol) || vol <= 0.0 ||
        !std::isfinite(discount_factor) || discount_factor <= 0.0) {
        throw std::invalid_argument("Invalid arguments to compute_black_greeks");
    }

    const double sqrt_t = std::sqrt(expiry);
    const double std_dev = vol * sqrt_t;
    const double d1 = (std::log(forward / strike) + 0.5 * std_dev * std_dev) / std_dev;
    const double d2 = d1 - std_dev;
    const double pdf_d1 = normal_pdf(d1);
    const double cdf_d1 = normal_cdf(d1);
    const double cdf_d2 = normal_cdf(d2);

    BlackGreeks g;
    if (type == OptionType::Call) {
        g.price = discount_factor * (forward * cdf_d1 - strike * cdf_d2);
        g.delta = discount_factor * cdf_d1;
    } else {
        g.price = discount_factor * (strike * normal_cdf(-d2) - forward * normal_cdf(-d1));
        g.delta = discount_factor * (cdf_d1 - 1.0);
    }

    g.gamma = discount_factor * pdf_d1 / (forward * std_dev);
    g.vega = discount_factor * forward * pdf_d1 * sqrt_t;
    g.vanna = -discount_factor * pdf_d1 * (d2 / vol);
    g.volga = g.vega * ((d1 * d2) / vol);
    return g;
}

SmileAdjustedGreeks compute_sabr_smile_greeks(double forward, double strike, double expiry,
                                              const SabrParams& params, OptionType type,
                                              double discount_factor) {
    const SabrJacobian jac = sabr_implied_vol_with_jacobian(strike, forward, expiry, params);

    // Central finite differences for d_sigma / dF and d_sigma / dK (very smooth away from zero
    // shift)
    const double f_eff = forward + params.shift;
    const double k_eff = strike + params.shift;
    const double hf = 1e-5 * std::max(1.0, f_eff);
    const double hk = 1e-5 * std::max(1.0, k_eff);

    const double dvol_df = (sabr_implied_vol(strike, forward + hf, expiry, params) -
                            sabr_implied_vol(strike, forward - hf, expiry, params)) /
                           (2.0 * hf);
    const double dvol_dk = (sabr_implied_vol(strike + hk, forward, expiry, params) -
                            sabr_implied_vol(strike - hk, forward, expiry, params)) /
                           (2.0 * hk);
    const double dvol_df_sd = -(strike / forward) * dvol_dk;

    SmileAdjustedGreeks out;
    out.strike = strike;
    out.implied_vol = jac.vol;
    out.bs = compute_black_greeks(forward, strike, expiry, jac.vol, type, discount_factor);
    out.dvol_dforward_sticky_delta = dvol_df_sd;
    out.dvol_dforward_model = dvol_df;
    out.dvol_dalpha = jac.d_alpha;

    out.sticky_strike_delta = out.bs.delta;
    out.sticky_delta = out.bs.delta + out.bs.vega * dvol_df_sd;
    out.sabr_hagan_delta = out.bs.delta + out.bs.vega * dvol_df;

    const double bartlett_backbone =
        jac.d_alpha * (params.rho * params.nu / std::pow(f_eff, params.beta));
    out.bartlett_delta = out.bs.delta + out.bs.vega * (dvol_df + bartlett_backbone);
    return out;
}

SmileAdjustedGreeks compute_svi_smile_greeks(double forward, double strike, double expiry,
                                             const SviParams& params, OptionType type,
                                             double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("Invalid arguments to compute_svi_smile_greeks");
    }
    const double k = std::log(strike / forward);
    const SviDerivatives d = svi_eval_with_derivatives(k, params);
    const double vol = std::sqrt(std::max(1e-12, d.w) / expiry);
    const double dvol_dk = d.dw_dk / (2.0 * expiry * vol);
    const double dvol_df_sd = -dvol_dk / forward;

    SmileAdjustedGreeks out;
    out.strike = strike;
    out.implied_vol = vol;
    out.bs = compute_black_greeks(forward, strike, expiry, vol, type, discount_factor);
    out.dvol_dforward_sticky_delta = dvol_df_sd;
    out.dvol_dforward_model = dvol_df_sd;
    out.dvol_dalpha = 0.0;
    out.sticky_strike_delta = out.bs.delta;
    out.sticky_delta = out.bs.delta + out.bs.vega * dvol_df_sd;
    out.sabr_hagan_delta = out.sticky_delta;
    out.bartlett_delta = out.sticky_delta;
    return out;
}

SmileAdjustedGreeks compute_ssvi_smile_greeks(double forward, double strike, double expiry,
                                              double theta, double rho, double eta, double gamma,
                                              OptionType type, double discount_factor) {
    if (!std::isfinite(forward) || forward <= 0.0 || !std::isfinite(strike) || strike <= 0.0 ||
        !std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("Invalid arguments to compute_ssvi_smile_greeks");
    }
    const double k = std::log(strike / forward);
    const SsviDerivatives d = ssvi_eval_with_derivatives(k, theta, rho, eta, gamma);
    const double vol = std::sqrt(std::max(1e-12, d.w) / expiry);
    const double dvol_dk = d.dw_dk / (2.0 * expiry * vol);
    const double dvol_df_sd = -dvol_dk / forward;

    SmileAdjustedGreeks out;
    out.strike = strike;
    out.implied_vol = vol;
    out.bs = compute_black_greeks(forward, strike, expiry, vol, type, discount_factor);
    out.dvol_dforward_sticky_delta = dvol_df_sd;
    out.dvol_dforward_model = dvol_df_sd;
    out.dvol_dalpha = 0.0;
    out.sticky_strike_delta = out.bs.delta;
    out.sticky_delta = out.bs.delta + out.bs.vega * dvol_df_sd;
    out.sabr_hagan_delta = out.sticky_delta;
    out.bartlett_delta = out.sticky_delta;
    return out;
}

std::vector<SmileAdjustedGreeks>
compute_sabr_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                                const SabrParams& params, OptionType type, double discount_factor) {
    std::vector<SmileAdjustedGreeks> out;
    out.reserve(strikes.size());
    for (double k : strikes) {
        out.push_back(compute_sabr_smile_greeks(forward, k, expiry, params, type, discount_factor));
    }
    return out;
}

std::vector<SmileAdjustedGreeks>
compute_svi_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                               const SviParams& params, OptionType type, double discount_factor) {
    std::vector<SmileAdjustedGreeks> out;
    out.reserve(strikes.size());
    for (double k : strikes) {
        out.push_back(compute_svi_smile_greeks(forward, k, expiry, params, type, discount_factor));
    }
    return out;
}

std::vector<SmileAdjustedGreeks>
compute_ssvi_smile_greeks_strip(double forward, const std::vector<double>& strikes, double expiry,
                                double theta, double rho, double eta, double gamma, OptionType type,
                                double discount_factor) {
    std::vector<SmileAdjustedGreeks> out;
    out.reserve(strikes.size());
    for (double k : strikes) {
        out.push_back(compute_ssvi_smile_greeks(forward, k, expiry, theta, rho, eta, gamma, type,
                                                discount_factor));
    }
    return out;
}

} // namespace volsurf
