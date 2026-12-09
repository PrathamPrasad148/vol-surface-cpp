#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace volsurf {
namespace {

void validate_ssvi_scalar_params(double theta, double rho, double eta, double gamma) {
    if (!std::isfinite(theta) || theta <= 0.0 || !std::isfinite(rho) || std::abs(rho) >= 1.0 ||
        !std::isfinite(eta) || eta <= 0.0 || !std::isfinite(gamma) || gamma <= 0.0 ||
        gamma >= 1.0) {
        throw std::invalid_argument("Invalid SSVI scalar parameters: require theta > 0, |rho| < 1, "
                                    "eta > 0, gamma in (0, 1)");
    }
}

} // namespace

double ssvi_phi(double theta, double eta, double gamma) {
    if (!std::isfinite(theta) || theta <= 0.0 || !std::isfinite(eta) || eta <= 0.0 ||
        !std::isfinite(gamma) || gamma <= 0.0 || gamma >= 1.0) {
        throw std::invalid_argument("Invalid arguments to ssvi_phi");
    }
    return eta / (std::pow(theta, gamma) * std::pow(1.0 + theta, 1.0 - gamma));
}

double ssvi_total_variance(double log_moneyness, double theta, double rho, double eta,
                           double gamma) {
    validate_ssvi_scalar_params(theta, rho, eta, gamma);
    if (!std::isfinite(log_moneyness)) {
        throw std::invalid_argument("SSVI log_moneyness must be finite");
    }
    const double phi = ssvi_phi(theta, eta, gamma);
    const double u = phi * log_moneyness;
    const double s_rho = std::sqrt(std::max(0.0, 1.0 - rho * rho));
    const double r = std::hypot(u + rho, s_rho);
    return 0.5 * theta * (1.0 + rho * u + r);
}

double ssvi_implied_vol(double log_moneyness, double expiry, double theta, double rho, double eta,
                        double gamma) {
    if (!std::isfinite(expiry) || expiry <= 0.0) {
        throw std::invalid_argument("SSVI expiry must be strictly positive");
    }
    const double w = ssvi_total_variance(log_moneyness, theta, rho, eta, gamma);
    return std::sqrt(std::max(0.0, w) / expiry);
}

SsviDerivatives ssvi_eval_with_derivatives(double log_moneyness, double theta, double rho,
                                           double eta, double gamma) {
    validate_ssvi_scalar_params(theta, rho, eta, gamma);
    if (!std::isfinite(log_moneyness)) {
        throw std::invalid_argument("SSVI log_moneyness must be finite");
    }

    const double phi = ssvi_phi(theta, eta, gamma);
    const double dphi_dtheta = -phi * (gamma + theta) / (theta * (1.0 + theta));
    const double u = phi * log_moneyness;
    const double s_rho = std::sqrt(std::max(1e-14, 1.0 - rho * rho));
    const double r = std::hypot(u + rho, s_rho);
    const double inv_r = 1.0 / r;

    SsviDerivatives out;
    out.phi = phi;
    out.dphi_dtheta = dphi_dtheta;
    out.w = 0.5 * theta * (1.0 + rho * u + r);

    const double dw_du = 0.5 * theta * (rho + (u + rho) * inv_r);
    out.dw_dk = dw_du * phi;
    out.d2w_dk2 = 0.5 * theta * (phi * phi) * (1.0 - rho * rho) * inv_r * inv_r * inv_r;
    out.dw_dtheta = (out.w / theta) + dw_du * (dphi_dtheta * log_moneyness);

    out.d_rho = 0.5 * theta * u * (1.0 + inv_r);
    out.d_eta = dw_du * (u / eta);
    out.d_gamma = dw_du * u * std::log((1.0 + theta) / theta);
    return out;
}

SviParams ssvi_slice_to_svi(const SsviParams& ssvi, std::size_t expiry_idx) {
    if (!ssvi.is_valid()) {
        throw std::invalid_argument("ssvi_slice_to_svi: invalid SsviParams");
    }
    if (expiry_idx >= ssvi.theta.size()) {
        throw std::out_of_range("ssvi_slice_to_svi: expiry_idx out of range");
    }
    const double th = ssvi.theta[expiry_idx];
    const double phi = ssvi_phi(th, ssvi.eta, ssvi.gamma);

    SviParams raw;
    raw.a = 0.5 * th * (1.0 - ssvi.rho * ssvi.rho);
    raw.b = 0.5 * th * phi;
    raw.rho = ssvi.rho;
    raw.m = -ssvi.rho / phi;
    raw.sigma = std::sqrt(std::max(1e-14, 1.0 - ssvi.rho * ssvi.rho)) / phi;
    return raw;
}

std::vector<SviParams> ssvi_to_svi_slices(const SsviParams& ssvi) {
    if (!ssvi.is_valid()) {
        throw std::invalid_argument("ssvi_to_svi_slices: invalid SsviParams");
    }
    std::vector<SviParams> slices;
    slices.reserve(ssvi.theta.size());
    for (std::size_t i = 0; i < ssvi.theta.size(); ++i) {
        slices.push_back(ssvi_slice_to_svi(ssvi, i));
    }
    return slices;
}

std::vector<double> ssvi_implied_vols(const std::vector<double>& strikes, double forward,
                                      double expiry, double theta, double rho, double eta,
                                      double gamma) {
    if (!std::isfinite(forward) || forward <= 0.0) {
        throw std::invalid_argument("SSVI forward must be strictly positive");
    }
    std::vector<double> vols;
    vols.reserve(strikes.size());
    for (double k : strikes) {
        if (!std::isfinite(k) || k <= 0.0) {
            throw std::invalid_argument("SSVI strike must be strictly positive");
        }
        vols.push_back(ssvi_implied_vol(std::log(k / forward), expiry, theta, rho, eta, gamma));
    }
    return vols;
}

ArbitrageReport check_ssvi_arbitrage(const SsviParams& ssvi, double k_min, double k_max,
                                     std::size_t n_points, double tol) {
    if (!ssvi.is_valid()) {
        throw std::invalid_argument("check_ssvi_arbitrage: invalid SsviParams");
    }
    std::vector<double> forwards = ssvi.forwards;
    if (forwards.empty()) {
        forwards.assign(ssvi.expiries.size(), 100.0);
    }
    const std::vector<SviParams> raw_slices = ssvi_to_svi_slices(ssvi);
    ArbitrageReport rep =
        check_surface_arbitrage(ssvi.expiries, forwards, raw_slices, k_min, k_max, n_points, tol);

    // Also enforce Gatheral-Jacquier SSVI sufficient bounds explicitly
    if (!ssvi.satisfies_sufficient_no_arbitrage()) {
        rep.is_arbitrage_free = false;
        if (ssvi.gamma > 0.5 || ssvi.butterfly_bound_lhs() > 2.0 + 1e-12) {
            rep.butterfly_arbitrage_free = false;
        }
    }
    return rep;
}

DupireSurfaceResult extract_dupire_from_ssvi(const SsviParams& ssvi,
                                             const std::vector<double>& strikes, double min_g,
                                             double max_local_vol) {
    if (!ssvi.is_valid()) {
        throw std::invalid_argument("extract_dupire_from_ssvi: invalid SsviParams");
    }
    std::vector<double> forwards = ssvi.forwards;
    if (forwards.empty()) {
        forwards.assign(ssvi.expiries.size(), 100.0);
    }
    return extract_dupire_from_svi(ssvi.expiries, forwards, ssvi_to_svi_slices(ssvi), strikes,
                                   min_g, max_local_vol);
}

} // namespace volsurf
