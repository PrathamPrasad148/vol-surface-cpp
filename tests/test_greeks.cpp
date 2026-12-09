#include "volsurf/dupire.hpp"
#include "volsurf/greeks.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"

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

void test_black_greeks_bump_and_revalue() {
    const double f = 102.5;
    const double t = 0.85;
    const double sigma = 0.235;
    const double df = 0.965;
    const double hf = 1e-4;
    const double hv = 1e-5;

    for (auto type : {volsurf::OptionType::Call, volsurf::OptionType::Put}) {
        for (double k : {85.0, 102.5, 120.0}) {
            const auto g = volsurf::compute_black_greeks(f, k, t, sigma, type, df);

            auto price_fn = [&](double fwd, double vol) {
                return (type == volsurf::OptionType::Call)
                           ? volsurf::black_call_price(fwd, k, t, vol, df)
                           : volsurf::black_put_price(fwd, k, t, vol, df);
            };

            const double p0 = price_fn(f, sigma);
            const double p_fp = price_fn(f + hf, sigma);
            const double p_fm = price_fn(f - hf, sigma);
            const double p_vp = price_fn(f, sigma + hv);
            const double p_vm = price_fn(f, sigma - hv);

            const double fd_delta = (p_fp - p_fm) / (2.0 * hf);
            const double fd_gamma = (p_fp - 2.0 * p0 + p_fm) / (hf * hf);
            const double fd_vega = (p_vp - p_vm) / (2.0 * hv);
            const double fd_volga = (p_vp - 2.0 * p0 + p_vm) / (hv * hv);

            const double d_vp = volsurf::compute_black_greeks(f, k, t, sigma + hv, type, df).delta;
            const double d_vm = volsurf::compute_black_greeks(f, k, t, sigma - hv, type, df).delta;
            const double fd_vanna = (d_vp - d_vm) / (2.0 * hv);

            require_near(g.price, p0, 1e-12, "Black price");
            require_near(g.delta, fd_delta, 1e-7, "Black delta");
            require_near(g.gamma, fd_gamma, 1e-5, "Black gamma");
            require_near(g.vega, fd_vega, 1e-5, "Black vega");
            require_near(g.vanna, fd_vanna, 1e-5, "Black vanna");
            require_near(g.volga, fd_volga, 1e-3, "Black volga");
        }
    }
}

void test_smile_adjusted_and_bartlett_sabr_deltas() {
    const double f = 100.0;
    const double t = 1.0;
    const double df = 0.97;

    // 1. SVI Sticky-Delta vs finite-difference bump holding log-moneyness k fixed vs holding K
    // fixed
    const volsurf::SviParams svi{0.038, 0.12, -0.50, 0.0, 0.14};
    const double hf = 1e-4;
    for (double k : {85.0, 100.0, 115.0}) {
        const auto sg =
            volsurf::compute_svi_smile_greeks(f, k, t, svi, volsurf::OptionType::Call, df);
        // Under sticky-delta, bumping F -> F + hf changes log-moneyness to ln(K / (F + hf))
        const double v_p = volsurf::svi_implied_vol(std::log(k / (f + hf)), t, svi);
        const double v_m = volsurf::svi_implied_vol(std::log(k / (f - hf)), t, svi);
        const double c_p = volsurf::black_call_price(f + hf, k, t, v_p, df);
        const double c_m = volsurf::black_call_price(f - hf, k, t, v_m, df);
        const double fd_sd = (c_p - c_m) / (2.0 * hf);
        require_near(sg.sticky_delta, fd_sd, 1e-6, "SVI sticky-delta bump-and-revalue");
        if (k <= 105.0) {
            // Left of smile trough -> negative strike slope -> dvol/dF > 0
            require(sg.sticky_delta > sg.sticky_strike_delta,
                    "Negative strike slope implies sticky_delta > sticky_strike_delta");
        } else {
            // Right of smile trough (K > 108.4) -> positive strike slope -> dvol/dF < 0
            require(sg.sticky_delta < sg.sticky_strike_delta,
                    "Positive right-wing slope implies sticky_delta < sticky_strike_delta");
        }
    }

    // 2. SSVI Sticky-Delta matches bump-and-revalue
    const auto ssvi_g = volsurf::compute_ssvi_smile_greeks(f, 95.0, t, 0.04, -0.5, 1.0, 0.4,
                                                           volsurf::OptionType::Call, df);
    const double v_sp =
        volsurf::ssvi_implied_vol(std::log(95.0 / (f + hf)), t, 0.04, -0.5, 1.0, 0.4);
    const double v_sm =
        volsurf::ssvi_implied_vol(std::log(95.0 / (f - hf)), t, 0.04, -0.5, 1.0, 0.4);
    const double fd_ssvi = (volsurf::black_call_price(f + hf, 95.0, t, v_sp, df) -
                            volsurf::black_call_price(f - hf, 95.0, t, v_sm, df)) /
                           (2.0 * hf);
    require_near(ssvi_g.sticky_delta, fd_ssvi, 1e-6, "SSVI sticky-delta bump-and-revalue");

    // 3. SABR Hagan Delta vs bump-and-revalue + Bartlett delta verification
    const volsurf::SabrParams sabr_cev{1.85, 0.5, -0.45, 0.55, 0.0};
    const auto g_sabr =
        volsurf::compute_sabr_smile_greeks(f, 95.0, t, sabr_cev, volsurf::OptionType::Call, df);

    const double sabr_vp = volsurf::sabr_implied_vol(95.0, f + hf, t, sabr_cev);
    const double sabr_vm = volsurf::sabr_implied_vol(95.0, f - hf, t, sabr_cev);
    const double fd_hagan = (volsurf::black_call_price(f + hf, 95.0, t, sabr_vp, df) -
                             volsurf::black_call_price(f - hf, 95.0, t, sabr_vm, df)) /
                            (2.0 * hf);
    require_near(g_sabr.sabr_hagan_delta, fd_hagan, 1e-6, "SABR Hagan delta bump-and-revalue");

    // Bartlett correction adds Vega * (d_sigma/d_alpha) * (rho * nu / F^beta)
    // With rho < 0 and d_sigma/d_alpha > 0, Bartlett delta is strictly less than Hagan delta.
    const double expected_bartlett_shift =
        g_sabr.bs.vega * g_sabr.dvol_dalpha *
        (sabr_cev.rho * sabr_cev.nu / std::pow(f, sabr_cev.beta));
    require_near(g_sabr.bartlett_delta - g_sabr.sabr_hagan_delta, expected_bartlett_shift, 1e-12,
                 "Bartlett SABR delta correction");
    require(g_sabr.bartlett_delta < g_sabr.sabr_hagan_delta,
            "Negative rho implies Bartlett delta < Hagan delta");

    // 4. For beta == 1.0 (lognormal SABR), Hagan d_sigma/dF equals Sticky-Delta d_sigma/dF
    const volsurf::SabrParams sabr_ln{0.22, 1.0, -0.45, 0.55, 0.0};
    const auto g_ln =
        volsurf::compute_sabr_smile_greeks(f, 90.0, t, sabr_ln, volsurf::OptionType::Call, df);
    require_near(g_ln.sabr_hagan_delta, g_ln.sticky_delta, 1e-8,
                 "Beta=1 SABR Hagan delta equals Sticky-Delta");
}

} // namespace

int main() {
    try {
        test_black_greeks_bump_and_revalue();
        test_smile_adjusted_and_bartlett_sabr_deltas();
        std::cout << "All Black and smile-adjusted Greeks tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
