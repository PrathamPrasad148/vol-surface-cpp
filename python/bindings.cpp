#include "volsurf/calibration.hpp"
#include "volsurf/dupire.hpp"
#include "volsurf/greeks.hpp"
#include "volsurf/market_data.hpp"
#include "volsurf/mc_pricer.hpp"
#include "volsurf/optimizer.hpp"
#include "volsurf/pde_pricer.hpp"
#include "volsurf/sabr.hpp"
#include "volsurf/ssvi.hpp"
#include "volsurf/svi.hpp"
#include "volsurf/types.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

template <typename T>
py::array_t<T> make_2d_view(const std::vector<T>& data, std::size_t rows, std::size_t cols,
                            const py::object& owner) {
    if (rows == 0 || cols == 0 || data.size() != rows * cols) {
        return py::array_t<T>(std::vector<py::ssize_t>{0, 0});
    }
    const std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(rows),
                                         static_cast<py::ssize_t>(cols)};
    const std::vector<py::ssize_t> strides{static_cast<py::ssize_t>(cols * sizeof(T)),
                                           static_cast<py::ssize_t>(sizeof(T))};
    return py::array_t<T>(shape, strides, data.data(), owner);
}

std::vector<double>
array_to_vector(const py::array_t<double, py::array::c_style | py::array::forcecast>& arr) {
    const py::buffer_info info = arr.request();
    if (info.ndim != 1) {
        throw std::invalid_argument("Expected a 1D NumPy array");
    }
    const auto* ptr = static_cast<const double*>(info.ptr);
    return std::vector<double>(ptr, ptr + static_cast<std::size_t>(info.shape[0]));
}

py::array_t<double> vector_to_array(const std::vector<double>& vec) {
    py::array_t<double> out(static_cast<py::ssize_t>(vec.size()));
    auto buf = out.mutable_unchecked<1>();
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(vec.size()); ++i) {
        buf(i) = vec[static_cast<std::size_t>(i)];
    }
    return out;
}

} // namespace

PYBIND11_MODULE(volsurf_cpp, m) {
    m.doc() = "C++20 SABR/SVI/SSVI Volatility Surface Calibrator, No-Arbitrage Validator, Greeks, "
              "and Dupire PDE Engine";

    py::enum_<volsurf::OptionType>(m, "OptionType")
        .value("Call", volsurf::OptionType::Call)
        .value("Put", volsurf::OptionType::Put);

    py::enum_<volsurf::OptimizerType>(m, "OptimizerType")
        .value("LevenbergMarquardt", volsurf::OptimizerType::LevenbergMarquardt)
        .value("LbfgsB", volsurf::OptimizerType::LbfgsB);

    py::enum_<volsurf::WeightingScheme>(m, "WeightingScheme")
        .value("Uniform", volsurf::WeightingScheme::Uniform)
        .value("VegaWeighted", volsurf::WeightingScheme::VegaWeighted)
        .value("InverseSpreadWeighted", volsurf::WeightingScheme::InverseSpreadWeighted)
        .value("BidAskCorridor", volsurf::WeightingScheme::BidAskCorridor);

    py::class_<volsurf::OptionQuote>(m, "OptionQuote")
        .def(py::init<>())
        .def(py::init([](double strike, double expiry, double forward, double market_vol,
                         double bid_vol, double ask_vol, double weight, volsurf::OptionType type) {
                 return volsurf::OptionQuote{strike,  expiry,  forward, market_vol,
                                             bid_vol, ask_vol, weight,  type};
             }),
             py::arg("strike"), py::arg("expiry"), py::arg("forward"), py::arg("market_vol"),
             py::arg("bid_vol") = 0.0, py::arg("ask_vol") = 0.0, py::arg("weight") = 1.0,
             py::arg("type") = volsurf::OptionType::Call)
        .def_readwrite("strike", &volsurf::OptionQuote::strike)
        .def_readwrite("expiry", &volsurf::OptionQuote::expiry)
        .def_readwrite("forward", &volsurf::OptionQuote::forward)
        .def_readwrite("market_vol", &volsurf::OptionQuote::market_vol)
        .def_readwrite("bid_vol", &volsurf::OptionQuote::bid_vol)
        .def_readwrite("ask_vol", &volsurf::OptionQuote::ask_vol)
        .def_readwrite("weight", &volsurf::OptionQuote::weight)
        .def_readwrite("type", &volsurf::OptionQuote::type)
        .def("is_valid", &volsurf::OptionQuote::is_valid);

    py::class_<volsurf::SmileSlice>(m, "SmileSlice")
        .def(py::init<>())
        .def(py::init(
                 [](double expiry, double forward,
                    const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
                    const py::array_t<double, py::array::c_style | py::array::forcecast>&
                        market_vols,
                    const std::vector<double>& weights, double discount_factor,
                    const std::vector<double>& bid_vols, const std::vector<double>& ask_vols) {
                     volsurf::SmileSlice s;
                     s.expiry = expiry;
                     s.forward = forward;
                     s.discount_factor = discount_factor;
                     s.strikes = array_to_vector(strikes);
                     s.market_vols = array_to_vector(market_vols);
                     s.weights = weights;
                     s.bid_vols = bid_vols;
                     s.ask_vols = ask_vols;
                     return s;
                 }),
             py::arg("expiry"), py::arg("forward"), py::arg("strikes"), py::arg("market_vols"),
             py::arg("weights") = std::vector<double>{}, py::arg("discount_factor") = 1.0,
             py::arg("bid_vols") = std::vector<double>{},
             py::arg("ask_vols") = std::vector<double>{})
        .def_readwrite("expiry", &volsurf::SmileSlice::expiry)
        .def_readwrite("forward", &volsurf::SmileSlice::forward)
        .def_readwrite("discount_factor", &volsurf::SmileSlice::discount_factor)
        .def_readwrite("strikes", &volsurf::SmileSlice::strikes)
        .def_readwrite("market_vols", &volsurf::SmileSlice::market_vols)
        .def_readwrite("weights", &volsurf::SmileSlice::weights)
        .def_readwrite("bid_vols", &volsurf::SmileSlice::bid_vols)
        .def_readwrite("ask_vols", &volsurf::SmileSlice::ask_vols)
        .def("size", &volsurf::SmileSlice::size)
        .def("has_bid_ask", &volsurf::SmileSlice::has_bid_ask)
        .def("is_valid", &volsurf::SmileSlice::is_valid)
        .def_static("from_quotes", &volsurf::SmileSlice::from_quotes, py::arg("quotes"),
                    py::arg("discount_factor") = 1.0);

    py::class_<volsurf::SabrParams>(m, "SabrParams")
        .def(py::init<>())
        .def(py::init([](double alpha, double beta, double rho, double nu, double shift) {
                 return volsurf::SabrParams{alpha, beta, rho, nu, shift};
             }),
             py::arg("alpha") = 0.2, py::arg("beta") = 0.5, py::arg("rho") = -0.3,
             py::arg("nu") = 0.4, py::arg("shift") = 0.0)
        .def_readwrite("alpha", &volsurf::SabrParams::alpha)
        .def_readwrite("beta", &volsurf::SabrParams::beta)
        .def_readwrite("rho", &volsurf::SabrParams::rho)
        .def_readwrite("nu", &volsurf::SabrParams::nu)
        .def_readwrite("shift", &volsurf::SabrParams::shift)
        .def("is_valid", &volsurf::SabrParams::is_valid)
        .def("__repr__", [](const volsurf::SabrParams& p) {
            std::ostringstream oss;
            oss << "SabrParams(alpha=" << p.alpha << ", beta=" << p.beta << ", rho=" << p.rho
                << ", nu=" << p.nu << ", shift=" << p.shift << ")";
            return oss.str();
        });

    py::class_<volsurf::SviParams>(m, "SviParams")
        .def(py::init<>())
        .def(py::init([](double a, double b, double rho, double m_param, double sigma) {
                 return volsurf::SviParams{a, b, rho, m_param, sigma};
             }),
             py::arg("a") = 0.04, py::arg("b") = 0.1, py::arg("rho") = -0.4, py::arg("m") = 0.0,
             py::arg("sigma") = 0.1)
        .def_readwrite("a", &volsurf::SviParams::a)
        .def_readwrite("b", &volsurf::SviParams::b)
        .def_readwrite("rho", &volsurf::SviParams::rho)
        .def_readwrite("m", &volsurf::SviParams::m)
        .def_readwrite("sigma", &volsurf::SviParams::sigma)
        .def("min_total_variance", &volsurf::SviParams::min_total_variance)
        .def("wing_slope_bound", &volsurf::SviParams::wing_slope_bound)
        .def("is_valid", &volsurf::SviParams::is_valid)
        .def("__repr__", [](const volsurf::SviParams& p) {
            std::ostringstream oss;
            oss << "SviParams(a=" << p.a << ", b=" << p.b << ", rho=" << p.rho << ", m=" << p.m
                << ", sigma=" << p.sigma << ")";
            return oss.str();
        });

    py::class_<volsurf::SsviParams>(m, "SsviParams")
        .def(py::init<>())
        .def(py::init([](double rho, double eta, double gamma, const std::vector<double>& expiries,
                         const std::vector<double>& forwards, const std::vector<double>& theta) {
                 return volsurf::SsviParams{rho, eta, gamma, expiries, forwards, theta};
             }),
             py::arg("rho") = -0.4, py::arg("eta") = 0.8, py::arg("gamma") = 0.4,
             py::arg("expiries") = std::vector<double>{},
             py::arg("forwards") = std::vector<double>{}, py::arg("theta") = std::vector<double>{})
        .def_readwrite("rho", &volsurf::SsviParams::rho)
        .def_readwrite("eta", &volsurf::SsviParams::eta)
        .def_readwrite("gamma", &volsurf::SsviParams::gamma)
        .def_readwrite("expiries", &volsurf::SsviParams::expiries)
        .def_readwrite("forwards", &volsurf::SsviParams::forwards)
        .def_readwrite("theta", &volsurf::SsviParams::theta)
        .def("butterfly_bound_lhs", &volsurf::SsviParams::butterfly_bound_lhs)
        .def("satisfies_sufficient_no_arbitrage",
             &volsurf::SsviParams::satisfies_sufficient_no_arbitrage)
        .def("is_valid", &volsurf::SsviParams::is_valid)
        .def("__repr__", [](const volsurf::SsviParams& p) {
            std::ostringstream oss;
            oss << "SsviParams(rho=" << p.rho << ", eta=" << p.eta << ", gamma=" << p.gamma
                << ", n_expiries=" << p.expiries.size() << ")";
            return oss.str();
        });

    py::class_<volsurf::SabrJacobian>(m, "SabrJacobian")
        .def_readonly("vol", &volsurf::SabrJacobian::vol)
        .def_readonly("d_alpha", &volsurf::SabrJacobian::d_alpha)
        .def_readonly("d_beta", &volsurf::SabrJacobian::d_beta)
        .def_readonly("d_rho", &volsurf::SabrJacobian::d_rho)
        .def_readonly("d_nu", &volsurf::SabrJacobian::d_nu);

    py::class_<volsurf::SviDerivatives>(m, "SviDerivatives")
        .def_readonly("w", &volsurf::SviDerivatives::w)
        .def_readonly("dw_dk", &volsurf::SviDerivatives::dw_dk)
        .def_readonly("d2w_dk2", &volsurf::SviDerivatives::d2w_dk2)
        .def_readonly("d_a", &volsurf::SviDerivatives::d_a)
        .def_readonly("d_b", &volsurf::SviDerivatives::d_b)
        .def_readonly("d_rho", &volsurf::SviDerivatives::d_rho)
        .def_readonly("d_m", &volsurf::SviDerivatives::d_m)
        .def_readonly("d_sigma", &volsurf::SviDerivatives::d_sigma);

    py::class_<volsurf::SsviDerivatives>(m, "SsviDerivatives")
        .def_readonly("w", &volsurf::SsviDerivatives::w)
        .def_readonly("dw_dk", &volsurf::SsviDerivatives::dw_dk)
        .def_readonly("d2w_dk2", &volsurf::SsviDerivatives::d2w_dk2)
        .def_readonly("dw_dtheta", &volsurf::SsviDerivatives::dw_dtheta)
        .def_readonly("d_rho", &volsurf::SsviDerivatives::d_rho)
        .def_readonly("d_eta", &volsurf::SsviDerivatives::d_eta)
        .def_readonly("d_gamma", &volsurf::SsviDerivatives::d_gamma)
        .def_readonly("phi", &volsurf::SsviDerivatives::phi)
        .def_readonly("dphi_dtheta", &volsurf::SsviDerivatives::dphi_dtheta);

    py::class_<volsurf::SurfaceGrid>(m, "SurfaceGrid")
        .def(py::init<>())
        .def_readwrite("expiries", &volsurf::SurfaceGrid::expiries)
        .def_readwrite("forwards", &volsurf::SurfaceGrid::forwards)
        .def_readwrite("strikes", &volsurf::SurfaceGrid::strikes)
        .def_readwrite("implied_vols", &volsurf::SurfaceGrid::implied_vols)
        .def_readwrite("total_variances", &volsurf::SurfaceGrid::total_variances)
        .def_readwrite("risk_free_rate", &volsurf::SurfaceGrid::risk_free_rate)
        .def_readwrite("dividend_yield", &volsurf::SurfaceGrid::dividend_yield)
        .def("n_expiries", &volsurf::SurfaceGrid::n_expiries)
        .def("n_strikes", &volsurf::SurfaceGrid::n_strikes)
        .def("implied_vol", &volsurf::SurfaceGrid::implied_vol)
        .def("total_variance", &volsurf::SurfaceGrid::total_variance)
        .def("sync_variances_from_vols", &volsurf::SurfaceGrid::sync_variances_from_vols)
        .def("is_valid", &volsurf::SurfaceGrid::is_valid)
        .def("implied_vols_2d",
             [](const py::object& self) {
                 const auto& g = self.cast<const volsurf::SurfaceGrid&>();
                 return make_2d_view(g.implied_vols, g.n_expiries(), g.n_strikes(), self);
             })
        .def("total_variances_2d", [](const py::object& self) {
            const auto& g = self.cast<const volsurf::SurfaceGrid&>();
            return make_2d_view(g.total_variances, g.n_expiries(), g.n_strikes(), self);
        });

    py::class_<volsurf::ArbitrageViolation>(m, "ArbitrageViolation")
        .def_readonly("kind", &volsurf::ArbitrageViolation::kind)
        .def_readonly("expiry_index", &volsurf::ArbitrageViolation::expiry_index)
        .def_readonly("strike_index", &volsurf::ArbitrageViolation::strike_index)
        .def_readonly("expiry", &volsurf::ArbitrageViolation::expiry)
        .def_readonly("log_moneyness", &volsurf::ArbitrageViolation::log_moneyness)
        .def_readonly("strike", &volsurf::ArbitrageViolation::strike)
        .def_readonly("severity", &volsurf::ArbitrageViolation::severity);

    py::class_<volsurf::ArbitrageReport>(m, "ArbitrageReport")
        .def_readonly("is_arbitrage_free", &volsurf::ArbitrageReport::is_arbitrage_free)
        .def_readonly("butterfly_arbitrage_free",
                      &volsurf::ArbitrageReport::butterfly_arbitrage_free)
        .def_readonly("calendar_arbitrage_free", &volsurf::ArbitrageReport::calendar_arbitrage_free)
        .def_readonly("positive_variance", &volsurf::ArbitrageReport::positive_variance)
        .def_readonly("lee_wing_satisfied", &volsurf::ArbitrageReport::lee_wing_satisfied)
        .def_readonly("min_g_value", &volsurf::ArbitrageReport::min_g_value)
        .def_readonly("min_calendar_diff", &volsurf::ArbitrageReport::min_calendar_diff)
        .def_readonly("min_total_variance", &volsurf::ArbitrageReport::min_total_variance)
        .def_readonly("max_wing_slope", &volsurf::ArbitrageReport::max_wing_slope)
        .def_readonly("expiries", &volsurf::ArbitrageReport::expiries)
        .def_readonly("log_moneyness_grid", &volsurf::ArbitrageReport::log_moneyness_grid)
        .def_readonly("violations", &volsurf::ArbitrageReport::violations)
        .def_readonly("butterfly_violation_count",
                      &volsurf::ArbitrageReport::butterfly_violation_count)
        .def_readonly("calendar_violation_count",
                      &volsurf::ArbitrageReport::calendar_violation_count)
        .def("butterfly_g_2d",
             [](const py::object& self) {
                 const auto& r = self.cast<const volsurf::ArbitrageReport&>();
                 return make_2d_view(r.butterfly_g_grid, r.expiries.size(),
                                     r.log_moneyness_grid.size(), self);
             })
        .def("calendar_diff_2d", [](const py::object& self) {
            const auto& r = self.cast<const volsurf::ArbitrageReport&>();
            const std::size_t rows = r.expiries.size() > 1 ? (r.expiries.size() - 1) : 0;
            return make_2d_view(r.calendar_diff_grid, rows, r.log_moneyness_grid.size(), self);
        });

    py::class_<volsurf::CalibrationResult>(m, "CalibrationResult")
        .def_readonly("converged", &volsurf::CalibrationResult::converged)
        .def_readonly("has_bid_ask", &volsurf::CalibrationResult::has_bid_ask)
        .def_readonly("iterations", &volsurf::CalibrationResult::iterations)
        .def_readonly("function_evals", &volsurf::CalibrationResult::function_evals)
        .def_readonly("rmse", &volsurf::CalibrationResult::rmse)
        .def_readonly("weighted_rmse", &volsurf::CalibrationResult::weighted_rmse)
        .def_readonly("max_abs_error", &volsurf::CalibrationResult::max_abs_error)
        .def_readonly("bid_ask_hit_rate", &volsurf::CalibrationResult::bid_ask_hit_rate)
        .def_readonly("objective_value", &volsurf::CalibrationResult::objective_value)
        .def_readonly("grad_norm", &volsurf::CalibrationResult::grad_norm)
        .def_readonly("elapsed_ms", &volsurf::CalibrationResult::elapsed_ms)
        .def_readonly("model_name", &volsurf::CalibrationResult::model_name)
        .def_readonly("status_message", &volsurf::CalibrationResult::status_message)
        .def_readonly("sabr_params", &volsurf::CalibrationResult::sabr_params)
        .def_readonly("svi_params", &volsurf::CalibrationResult::svi_params)
        .def_readonly("parameters", &volsurf::CalibrationResult::parameters)
        .def_readonly("fitted_vols", &volsurf::CalibrationResult::fitted_vols)
        .def_readonly("residuals", &volsurf::CalibrationResult::residuals);

    py::class_<volsurf::MultiExpiryCalibrationResult>(m, "MultiExpiryCalibrationResult")
        .def_readonly("all_converged", &volsurf::MultiExpiryCalibrationResult::all_converged)
        .def_readonly("arbitrage_free", &volsurf::MultiExpiryCalibrationResult::arbitrage_free)
        .def_readonly("has_bid_ask", &volsurf::MultiExpiryCalibrationResult::has_bid_ask)
        .def_readonly("total_iterations", &volsurf::MultiExpiryCalibrationResult::total_iterations)
        .def_readonly("total_rmse", &volsurf::MultiExpiryCalibrationResult::total_rmse)
        .def_readonly("weighted_rmse", &volsurf::MultiExpiryCalibrationResult::weighted_rmse)
        .def_readonly("max_abs_error", &volsurf::MultiExpiryCalibrationResult::max_abs_error)
        .def_readonly("bid_ask_hit_rate", &volsurf::MultiExpiryCalibrationResult::bid_ask_hit_rate)
        .def_readonly("elapsed_ms", &volsurf::MultiExpiryCalibrationResult::elapsed_ms)
        .def_readonly("model_name", &volsurf::MultiExpiryCalibrationResult::model_name)
        .def_readonly("expiries", &volsurf::MultiExpiryCalibrationResult::expiries)
        .def_readonly("forwards", &volsurf::MultiExpiryCalibrationResult::forwards)
        .def_readonly("sabr_slices", &volsurf::MultiExpiryCalibrationResult::sabr_slices)
        .def_readonly("svi_slices", &volsurf::MultiExpiryCalibrationResult::svi_slices)
        .def_readonly("ssvi_params", &volsurf::MultiExpiryCalibrationResult::ssvi_params)
        .def_readonly("slice_results", &volsurf::MultiExpiryCalibrationResult::slice_results)
        .def_readonly("arbitrage_report", &volsurf::MultiExpiryCalibrationResult::arbitrage_report);

    py::class_<volsurf::DupireSurfaceResult>(m, "DupireSurfaceResult")
        .def_readonly("expiries", &volsurf::DupireSurfaceResult::expiries)
        .def_readonly("strikes", &volsurf::DupireSurfaceResult::strikes)
        .def_readonly("invalid_points", &volsurf::DupireSurfaceResult::invalid_points)
        .def_readonly("min_local_vol", &volsurf::DupireSurfaceResult::min_local_vol)
        .def_readonly("max_local_vol", &volsurf::DupireSurfaceResult::max_local_vol)
        .def_readonly("min_density", &volsurf::DupireSurfaceResult::min_density)
        .def("n_expiries", &volsurf::DupireSurfaceResult::n_expiries)
        .def("n_strikes", &volsurf::DupireSurfaceResult::n_strikes)
        .def("local_vols_2d",
             [](const py::object& self) {
                 const auto& d = self.cast<const volsurf::DupireSurfaceResult&>();
                 return make_2d_view(d.local_vols, d.n_expiries(), d.n_strikes(), self);
             })
        .def("risk_neutral_density_2d",
             [](const py::object& self) {
                 const auto& d = self.cast<const volsurf::DupireSurfaceResult&>();
                 return make_2d_view(d.risk_neutral_density, d.n_expiries(), d.n_strikes(), self);
             })
        .def("butterfly_g_2d",
             [](const py::object& self) {
                 const auto& d = self.cast<const volsurf::DupireSurfaceResult&>();
                 return make_2d_view(d.butterfly_g, d.n_expiries(), d.n_strikes(), self);
             })
        .def("dw_dt_2d",
             [](const py::object& self) {
                 const auto& d = self.cast<const volsurf::DupireSurfaceResult&>();
                 return make_2d_view(d.dw_dt, d.n_expiries(), d.n_strikes(), self);
             })
        .def("valid_mask_2d", [](const py::object& self) {
            const auto& d = self.cast<const volsurf::DupireSurfaceResult&>();
            return make_2d_view(d.valid_mask, d.n_expiries(), d.n_strikes(), self);
        });

    py::class_<volsurf::DensityDiagnostics>(m, "DensityDiagnostics")
        .def_readonly("expiry", &volsurf::DensityDiagnostics::expiry)
        .def_readonly("forward", &volsurf::DensityDiagnostics::forward)
        .def_readonly("integral", &volsurf::DensityDiagnostics::integral)
        .def_readonly("mean_strike", &volsurf::DensityDiagnostics::mean_strike)
        .def_readonly("variance", &volsurf::DensityDiagnostics::variance)
        .def_readonly("min_density", &volsurf::DensityDiagnostics::min_density)
        .def_readonly("non_negative", &volsurf::DensityDiagnostics::non_negative)
        .def_readonly("strikes", &volsurf::DensityDiagnostics::strikes)
        .def_readonly("densities", &volsurf::DensityDiagnostics::densities);

    py::class_<volsurf::DeskSmileSummary>(m, "DeskSmileSummary")
        .def_readonly("expiry", &volsurf::DeskSmileSummary::expiry)
        .def_readonly("forward", &volsurf::DeskSmileSummary::forward)
        .def_readonly("atm_vol", &volsurf::DeskSmileSummary::atm_vol)
        .def_readonly("vol_25d_call", &volsurf::DeskSmileSummary::vol_25d_call)
        .def_readonly("vol_25d_put", &volsurf::DeskSmileSummary::vol_25d_put)
        .def_readonly("strike_25d_call", &volsurf::DeskSmileSummary::strike_25d_call)
        .def_readonly("strike_25d_put", &volsurf::DeskSmileSummary::strike_25d_put)
        .def_readonly("rr_25d", &volsurf::DeskSmileSummary::rr_25d)
        .def_readonly("bf_25d", &volsurf::DeskSmileSummary::bf_25d);

    py::class_<volsurf::BlackGreeks>(m, "BlackGreeks")
        .def_readonly("price", &volsurf::BlackGreeks::price)
        .def_readonly("delta", &volsurf::BlackGreeks::delta)
        .def_readonly("gamma", &volsurf::BlackGreeks::gamma)
        .def_readonly("vega", &volsurf::BlackGreeks::vega)
        .def_readonly("vanna", &volsurf::BlackGreeks::vanna)
        .def_readonly("volga", &volsurf::BlackGreeks::volga);

    py::class_<volsurf::SmileAdjustedGreeks>(m, "SmileAdjustedGreeks")
        .def_readonly("strike", &volsurf::SmileAdjustedGreeks::strike)
        .def_readonly("implied_vol", &volsurf::SmileAdjustedGreeks::implied_vol)
        .def_readonly("bs", &volsurf::SmileAdjustedGreeks::bs)
        .def_readonly("dvol_dforward_sticky_delta",
                      &volsurf::SmileAdjustedGreeks::dvol_dforward_sticky_delta)
        .def_readonly("dvol_dforward_model", &volsurf::SmileAdjustedGreeks::dvol_dforward_model)
        .def_readonly("dvol_dalpha", &volsurf::SmileAdjustedGreeks::dvol_dalpha)
        .def_readonly("sticky_strike_delta", &volsurf::SmileAdjustedGreeks::sticky_strike_delta)
        .def_readonly("sticky_delta", &volsurf::SmileAdjustedGreeks::sticky_delta)
        .def_readonly("sabr_hagan_delta", &volsurf::SmileAdjustedGreeks::sabr_hagan_delta)
        .def_readonly("bartlett_delta", &volsurf::SmileAdjustedGreeks::bartlett_delta);

    py::class_<volsurf::PdePricerConfig>(m, "PdePricerConfig")
        .def(py::init<>())
        .def_readwrite("n_space", &volsurf::PdePricerConfig::n_space)
        .def_readwrite("time_steps_per_year", &volsurf::PdePricerConfig::time_steps_per_year)
        .def_readwrite("min_steps_per_interval", &volsurf::PdePricerConfig::min_steps_per_interval)
        .def_readwrite("rannacher_steps", &volsurf::PdePricerConfig::rannacher_steps)
        .def_readwrite("x_min", &volsurf::PdePricerConfig::x_min)
        .def_readwrite("x_max", &volsurf::PdePricerConfig::x_max)
        .def_readwrite("fallback_local_vol", &volsurf::PdePricerConfig::fallback_local_vol)
        .def_readwrite("max_local_vol", &volsurf::PdePricerConfig::max_local_vol);

    py::class_<volsurf::DupireRoundtripResult>(m, "DupireRoundtripResult")
        .def_readonly("passed", &volsurf::DupireRoundtripResult::passed)
        .def_readonly("expiries", &volsurf::DupireRoundtripResult::expiries)
        .def_readonly("forwards", &volsurf::DupireRoundtripResult::forwards)
        .def_readonly("strikes", &volsurf::DupireRoundtripResult::strikes)
        .def_readonly("rmse_bps", &volsurf::DupireRoundtripResult::rmse_bps)
        .def_readonly("max_abs_error_bps", &volsurf::DupireRoundtripResult::max_abs_error_bps)
        .def_readonly("elapsed_ms", &volsurf::DupireRoundtripResult::elapsed_ms)
        .def_readonly("valid_nodes", &volsurf::DupireRoundtripResult::valid_nodes)
        .def_readonly("total_nodes", &volsurf::DupireRoundtripResult::total_nodes)
        .def("n_expiries", &volsurf::DupireRoundtripResult::n_expiries)
        .def("n_strikes", &volsurf::DupireRoundtripResult::n_strikes)
        .def("target_implied_vols_2d",
             [](const py::object& self) {
                 const auto& r = self.cast<const volsurf::DupireRoundtripResult&>();
                 return make_2d_view(r.target_implied_vols, r.n_expiries(), r.n_strikes(), self);
             })
        .def("pde_implied_vols_2d",
             [](const py::object& self) {
                 const auto& r = self.cast<const volsurf::DupireRoundtripResult&>();
                 return make_2d_view(r.pde_implied_vols, r.n_expiries(), r.n_strikes(), self);
             })
        .def("error_bps_2d",
             [](const py::object& self) {
                 const auto& r = self.cast<const volsurf::DupireRoundtripResult&>();
                 return make_2d_view(r.error_bps, r.n_expiries(), r.n_strikes(), self);
             })
        .def("pde_prices_2d", [](const py::object& self) {
            const auto& r = self.cast<const volsurf::DupireRoundtripResult&>();
            return make_2d_view(r.pde_prices, r.n_expiries(), r.n_strikes(), self);
        });

    py::class_<volsurf::LmOptions>(m, "LmOptions")
        .def(py::init<>())
        .def_readwrite("max_iterations", &volsurf::LmOptions::max_iterations)
        .def_readwrite("grad_tol", &volsurf::LmOptions::grad_tol)
        .def_readwrite("step_tol", &volsurf::LmOptions::step_tol)
        .def_readwrite("cost_tol", &volsurf::LmOptions::cost_tol)
        .def_readwrite("initial_lambda", &volsurf::LmOptions::initial_lambda);

    py::class_<volsurf::LbfgsOptions>(m, "LbfgsOptions")
        .def(py::init<>())
        .def_readwrite("max_iterations", &volsurf::LbfgsOptions::max_iterations)
        .def_readwrite("history_size", &volsurf::LbfgsOptions::history_size)
        .def_readwrite("grad_tol", &volsurf::LbfgsOptions::grad_tol)
        .def_readwrite("step_tol", &volsurf::LbfgsOptions::step_tol)
        .def_readwrite("cost_tol", &volsurf::LbfgsOptions::cost_tol);

    py::class_<volsurf::OptimizationResult>(m, "OptimizationResult")
        .def_readonly("converged", &volsurf::OptimizationResult::converged)
        .def_readonly("iterations", &volsurf::OptimizationResult::iterations)
        .def_readonly("function_evals", &volsurf::OptimizationResult::function_evals)
        .def_readonly("jacobian_evals", &volsurf::OptimizationResult::jacobian_evals)
        .def_readonly("final_cost", &volsurf::OptimizationResult::final_cost)
        .def_readonly("grad_norm", &volsurf::OptimizationResult::grad_norm)
        .def_readonly("x", &volsurf::OptimizationResult::x)
        .def_readonly("residuals", &volsurf::OptimizationResult::residuals)
        .def_readonly("status_message", &volsurf::OptimizationResult::status_message);

    py::class_<volsurf::SabrCalibrationConfig>(m, "SabrCalibrationConfig")
        .def(py::init<>())
        .def_readwrite("beta", &volsurf::SabrCalibrationConfig::beta)
        .def_readwrite("shift", &volsurf::SabrCalibrationConfig::shift)
        .def_readwrite("calibrate_beta", &volsurf::SabrCalibrationConfig::calibrate_beta)
        .def_readwrite("use_atm_alpha_solver",
                       &volsurf::SabrCalibrationConfig::use_atm_alpha_solver)
        .def_readwrite("optimizer", &volsurf::SabrCalibrationConfig::optimizer)
        .def_readwrite("weighting", &volsurf::SabrCalibrationConfig::weighting)
        .def_readwrite("max_iterations", &volsurf::SabrCalibrationConfig::max_iterations)
        .def_readwrite("tol", &volsurf::SabrCalibrationConfig::tol)
        .def_readwrite("multi_start", &volsurf::SabrCalibrationConfig::multi_start);

    py::class_<volsurf::SviCalibrationConfig>(m, "SviCalibrationConfig")
        .def(py::init<>())
        .def_readwrite("optimizer", &volsurf::SviCalibrationConfig::optimizer)
        .def_readwrite("weighting", &volsurf::SviCalibrationConfig::weighting)
        .def_readwrite("max_iterations", &volsurf::SviCalibrationConfig::max_iterations)
        .def_readwrite("tol", &volsurf::SviCalibrationConfig::tol)
        .def_readwrite("multi_start", &volsurf::SviCalibrationConfig::multi_start)
        .def_readwrite("enforce_butterfly_arbitrage",
                       &volsurf::SviCalibrationConfig::enforce_butterfly_arbitrage)
        .def_readwrite("butterfly_penalty", &volsurf::SviCalibrationConfig::butterfly_penalty)
        .def_readwrite("enforce_calendar_arbitrage",
                       &volsurf::SviCalibrationConfig::enforce_calendar_arbitrage)
        .def_readwrite("calendar_penalty", &volsurf::SviCalibrationConfig::calendar_penalty)
        .def_readwrite("arbitrage_grid_points",
                       &volsurf::SviCalibrationConfig::arbitrage_grid_points)
        .def_readwrite("k_min", &volsurf::SviCalibrationConfig::k_min)
        .def_readwrite("k_max", &volsurf::SviCalibrationConfig::k_max);

    py::class_<volsurf::SsviCalibrationConfig>(m, "SsviCalibrationConfig")
        .def(py::init<>())
        .def_readwrite("optimizer", &volsurf::SsviCalibrationConfig::optimizer)
        .def_readwrite("weighting", &volsurf::SsviCalibrationConfig::weighting)
        .def_readwrite("max_iterations", &volsurf::SsviCalibrationConfig::max_iterations)
        .def_readwrite("tol", &volsurf::SsviCalibrationConfig::tol)
        .def_readwrite("multi_start", &volsurf::SsviCalibrationConfig::multi_start)
        .def_readwrite("arbitrage_grid_points",
                       &volsurf::SsviCalibrationConfig::arbitrage_grid_points)
        .def_readwrite("k_min", &volsurf::SsviCalibrationConfig::k_min)
        .def_readwrite("k_max", &volsurf::SsviCalibrationConfig::k_max);

    // SABR functions
    m.def("sabr_implied_vol", &volsurf::sabr_implied_vol, py::arg("strike"), py::arg("forward"),
          py::arg("expiry"), py::arg("params"));
    m.def("sabr_atm_vol", &volsurf::sabr_atm_vol, py::arg("forward"), py::arg("expiry"),
          py::arg("params"));
    m.def("sabr_normal_vol", &volsurf::sabr_normal_vol, py::arg("strike"), py::arg("forward"),
          py::arg("expiry"), py::arg("params"));
    m.def("sabr_implied_vol_with_jacobian", &volsurf::sabr_implied_vol_with_jacobian,
          py::arg("strike"), py::arg("forward"), py::arg("expiry"), py::arg("params"));
    m.def("sabr_solve_alpha_from_atm", &volsurf::sabr_solve_alpha_from_atm, py::arg("atm_vol"),
          py::arg("forward"), py::arg("expiry"), py::arg("beta"), py::arg("rho"), py::arg("nu"),
          py::arg("shift") = 0.0);
    m.def(
        "sabr_implied_vols",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
           double forward, double expiry, const volsurf::SabrParams& params) {
            return vector_to_array(
                volsurf::sabr_implied_vols(array_to_vector(strikes), forward, expiry, params));
        },
        py::arg("strikes"), py::arg("forward"), py::arg("expiry"), py::arg("params"));

    // SVI & arbitrage functions
    m.def("svi_total_variance", &volsurf::svi_total_variance, py::arg("log_moneyness"),
          py::arg("params"));
    m.def("svi_implied_vol", &volsurf::svi_implied_vol, py::arg("log_moneyness"), py::arg("expiry"),
          py::arg("params"));
    m.def("svi_eval_with_derivatives", &volsurf::svi_eval_with_derivatives,
          py::arg("log_moneyness"), py::arg("params"));
    m.def("svi_butterfly_g", &volsurf::svi_butterfly_g, py::arg("log_moneyness"),
          py::arg("params"));
    m.def("total_variance_butterfly_g", &volsurf::total_variance_butterfly_g,
          py::arg("log_moneyness"), py::arg("total_variance"), py::arg("dw_dk"),
          py::arg("d2w_dk2"));
    m.def(
        "svi_total_variances",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& ks,
           const volsurf::SviParams& params) {
            return vector_to_array(volsurf::svi_total_variances(array_to_vector(ks), params));
        },
        py::arg("log_moneyness"), py::arg("params"));
    m.def(
        "svi_implied_vols",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
           double forward, double expiry, const volsurf::SviParams& params) {
            return vector_to_array(
                volsurf::svi_implied_vols(array_to_vector(strikes), forward, expiry, params));
        },
        py::arg("strikes"), py::arg("forward"), py::arg("expiry"), py::arg("params"));

    m.def("check_butterfly_arbitrage", &volsurf::check_butterfly_arbitrage, py::arg("params"),
          py::arg("expiry") = 1.0, py::arg("forward") = 100.0, py::arg("k_min") = -2.5,
          py::arg("k_max") = 2.5, py::arg("n_points") = 201, py::arg("tol") = -1e-9);
    m.def("check_calendar_arbitrage", &volsurf::check_calendar_arbitrage, py::arg("expiries"),
          py::arg("slices"), py::arg("k_min") = -2.5, py::arg("k_max") = 2.5,
          py::arg("n_points") = 201, py::arg("tol") = -1e-9);
    m.def("check_surface_arbitrage", &volsurf::check_surface_arbitrage, py::arg("expiries"),
          py::arg("forwards"), py::arg("slices"), py::arg("k_min") = -2.5, py::arg("k_max") = 2.5,
          py::arg("n_points") = 201, py::arg("tol") = -1e-9);
    m.def("check_grid_arbitrage", &volsurf::check_grid_arbitrage, py::arg("grid"),
          py::arg("tol") = -1e-9);

    // SSVI functions
    m.def("ssvi_phi", &volsurf::ssvi_phi, py::arg("theta"), py::arg("eta"), py::arg("gamma"));
    m.def("ssvi_total_variance", &volsurf::ssvi_total_variance, py::arg("log_moneyness"),
          py::arg("theta"), py::arg("rho"), py::arg("eta"), py::arg("gamma"));
    m.def("ssvi_implied_vol", &volsurf::ssvi_implied_vol, py::arg("log_moneyness"),
          py::arg("expiry"), py::arg("theta"), py::arg("rho"), py::arg("eta"), py::arg("gamma"));
    m.def("ssvi_eval_with_derivatives", &volsurf::ssvi_eval_with_derivatives,
          py::arg("log_moneyness"), py::arg("theta"), py::arg("rho"), py::arg("eta"),
          py::arg("gamma"));
    m.def("ssvi_slice_to_svi", &volsurf::ssvi_slice_to_svi, py::arg("ssvi"), py::arg("expiry_idx"));
    m.def("ssvi_to_svi_slices", &volsurf::ssvi_to_svi_slices, py::arg("ssvi"));
    m.def(
        "ssvi_implied_vols",
        [](const py::array_t<double, py::array::c_style | py::array::forcecast>& strikes,
           double forward, double expiry, double theta, double rho, double eta, double gamma) {
            return vector_to_array(volsurf::ssvi_implied_vols(array_to_vector(strikes), forward,
                                                              expiry, theta, rho, eta, gamma));
        },
        py::arg("strikes"), py::arg("forward"), py::arg("expiry"), py::arg("theta"), py::arg("rho"),
        py::arg("eta"), py::arg("gamma"));
    m.def("check_ssvi_arbitrage", &volsurf::check_ssvi_arbitrage, py::arg("ssvi"),
          py::arg("k_min") = -2.5, py::arg("k_max") = 2.5, py::arg("n_points") = 201,
          py::arg("tol") = -1e-9);
    m.def("extract_dupire_from_ssvi", &volsurf::extract_dupire_from_ssvi, py::arg("ssvi"),
          py::arg("strikes"), py::arg("min_g") = 1e-8, py::arg("max_local_vol") = 5.0);

    // Dupire, Black pricing & Delta conventions
    m.def("black_call_price", &volsurf::black_call_price, py::arg("forward"), py::arg("strike"),
          py::arg("expiry"), py::arg("vol"), py::arg("discount_factor") = 1.0);
    m.def("black_put_price", &volsurf::black_put_price, py::arg("forward"), py::arg("strike"),
          py::arg("expiry"), py::arg("vol"), py::arg("discount_factor") = 1.0);
    m.def("black_implied_vol", &volsurf::black_implied_vol, py::arg("price"), py::arg("forward"),
          py::arg("strike"), py::arg("expiry"), py::arg("type") = volsurf::OptionType::Call,
          py::arg("discount_factor") = 1.0);
    m.def("delta_from_strike", &volsurf::delta_from_strike, py::arg("forward"), py::arg("strike"),
          py::arg("expiry"), py::arg("vol"), py::arg("type") = volsurf::OptionType::Call,
          py::arg("discount_factor") = 1.0);
    m.def("strike_from_delta", &volsurf::strike_from_delta, py::arg("delta"), py::arg("forward"),
          py::arg("expiry"), py::arg("vol"), py::arg("type") = volsurf::OptionType::Call,
          py::arg("discount_factor") = 1.0);
    m.def("smile_strike_from_delta", &volsurf::smile_strike_from_delta, py::arg("delta"),
          py::arg("forward"), py::arg("expiry"), py::arg("vol_fn"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_desk_smile_summary", &volsurf::compute_desk_smile_summary, py::arg("forward"),
          py::arg("expiry"), py::arg("vol_fn"), py::arg("discount_factor") = 1.0);
    m.def("extract_dupire_local_vol", &volsurf::extract_dupire_local_vol, py::arg("grid"),
          py::arg("min_g") = 1e-8, py::arg("max_local_vol") = 5.0);
    m.def("extract_dupire_from_svi", &volsurf::extract_dupire_from_svi, py::arg("expiries"),
          py::arg("forwards"), py::arg("slices"), py::arg("strikes"), py::arg("min_g") = 1e-8,
          py::arg("max_local_vol") = 5.0);
    m.def("compute_risk_neutral_density", &volsurf::compute_risk_neutral_density,
          py::arg("strikes"), py::arg("implied_vols"), py::arg("forward"), py::arg("expiry"));
    m.def("compute_svi_density_diagnostics", &volsurf::compute_svi_density_diagnostics,
          py::arg("params"), py::arg("forward"), py::arg("expiry"), py::arg("k_min") = -3.0,
          py::arg("k_max") = 3.0, py::arg("n_points") = 401);

    // Analytical & Smile-Adjusted Greeks
    m.def("compute_black_greeks", &volsurf::compute_black_greeks, py::arg("forward"),
          py::arg("strike"), py::arg("expiry"), py::arg("vol"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_sabr_smile_greeks", &volsurf::compute_sabr_smile_greeks, py::arg("forward"),
          py::arg("strike"), py::arg("expiry"), py::arg("params"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_svi_smile_greeks", &volsurf::compute_svi_smile_greeks, py::arg("forward"),
          py::arg("strike"), py::arg("expiry"), py::arg("params"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_ssvi_smile_greeks", &volsurf::compute_ssvi_smile_greeks, py::arg("forward"),
          py::arg("strike"), py::arg("expiry"), py::arg("theta"), py::arg("rho"), py::arg("eta"),
          py::arg("gamma"), py::arg("type") = volsurf::OptionType::Call,
          py::arg("discount_factor") = 1.0);
    m.def("compute_sabr_smile_greeks_strip", &volsurf::compute_sabr_smile_greeks_strip,
          py::arg("forward"), py::arg("strikes"), py::arg("expiry"), py::arg("params"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_svi_smile_greeks_strip", &volsurf::compute_svi_smile_greeks_strip,
          py::arg("forward"), py::arg("strikes"), py::arg("expiry"), py::arg("params"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);
    m.def("compute_ssvi_smile_greeks_strip", &volsurf::compute_ssvi_smile_greeks_strip,
          py::arg("forward"), py::arg("strikes"), py::arg("expiry"), py::arg("theta"),
          py::arg("rho"), py::arg("eta"), py::arg("gamma"),
          py::arg("type") = volsurf::OptionType::Call, py::arg("discount_factor") = 1.0);

    // Crank-Nicolson Dupire Forward PDE Validator
    m.def(
        "solve_dupire_forward_pde",
        [](const volsurf::DupireSurfaceResult& dupire, const std::vector<double>& forwards,
           const std::vector<double>& target_strikes, const volsurf::PdePricerConfig& config) {
            const std::vector<double> prices =
                volsurf::solve_dupire_forward_pde(dupire, forwards, target_strikes, config);
            const std::size_t nt = dupire.n_expiries();
            const std::size_t nk = target_strikes.size();
            py::array_t<double> out({static_cast<py::ssize_t>(nt), static_cast<py::ssize_t>(nk)});
            auto buf = out.mutable_unchecked<2>();
            for (std::size_t i = 0; i < nt; ++i) {
                for (std::size_t j = 0; j < nk; ++j) {
                    buf(static_cast<py::ssize_t>(i), static_cast<py::ssize_t>(j)) =
                        prices[i * nk + j];
                }
            }
            return out;
        },
        py::arg("dupire"), py::arg("forwards"), py::arg("target_strikes"),
        py::arg("config") = volsurf::PdePricerConfig{});
    m.def("validate_dupire_roundtrip", &volsurf::validate_dupire_roundtrip, py::arg("surface"),
          py::arg("dupire"), py::arg("eval_strikes") = std::vector<double>{},
          py::arg("config") = volsurf::PdePricerConfig{});
    m.def("validate_grid_dupire_roundtrip", &volsurf::validate_grid_dupire_roundtrip,
          py::arg("reference_grid"), py::arg("dupire"),
          py::arg("config") = volsurf::PdePricerConfig{});

    // Pythonic optimizer wrappers
    m.def(
        "solve_levenberg_marquardt",
        [](const py::function& py_res_fn, const py::object& py_jac_fn,
           const std::vector<double>& initial_x, const std::vector<double>& lower_bounds,
           const std::vector<double>& upper_bounds, const volsurf::LmOptions& options) {
            volsurf::ResidualFunc res_fn = [&py_res_fn](const std::vector<double>& x,
                                                        std::vector<double>& r) {
                const py::array_t<double> x_arr = vector_to_array(x);
                const auto r_arr =
                    py_res_fn(x_arr)
                        .cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                r = array_to_vector(r_arr);
            };
            volsurf::JacobianFunc jac_fn = nullptr;
            if (!py_jac_fn.is_none()) {
                const auto jac_py = py_jac_fn.cast<py::function>();
                jac_fn = [jac_py](const std::vector<double>& x, std::vector<double>& jac) {
                    const py::array_t<double> x_arr = vector_to_array(x);
                    const auto j_arr =
                        jac_py(x_arr)
                            .cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                    const py::buffer_info info = j_arr.request();
                    const auto* ptr = static_cast<const double*>(info.ptr);
                    jac.assign(ptr, ptr + static_cast<std::size_t>(info.size));
                };
            }
            return volsurf::solve_levenberg_marquardt(res_fn, jac_fn, initial_x, lower_bounds,
                                                      upper_bounds, options);
        },
        py::arg("residual_fn"), py::arg("jacobian_fn") = py::none(), py::arg("initial_x"),
        py::arg("lower_bounds") = std::vector<double>{},
        py::arg("upper_bounds") = std::vector<double>{}, py::arg("options") = volsurf::LmOptions{});

    m.def(
        "solve_lbfgs_b",
        [](const py::function& py_obj_grad, const std::vector<double>& initial_x,
           const std::vector<double>& lower_bounds, const std::vector<double>& upper_bounds,
           const volsurf::LbfgsOptions& options) {
            volsurf::ObjectiveGradFunc fn = [&py_obj_grad](const std::vector<double>& x,
                                                           std::vector<double>& g) -> double {
                const py::array_t<double> x_arr = vector_to_array(x);
                const auto tup = py_obj_grad(x_arr).cast<py::tuple>();
                if (tup.size() != 2) {
                    throw std::invalid_argument("obj_grad_fn must return (cost, grad) tuple");
                }
                const double cost = tup[0].cast<double>();
                const auto g_arr =
                    tup[1].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                g = array_to_vector(g_arr);
                return cost;
            };
            return volsurf::solve_lbfgs_b(fn, initial_x, lower_bounds, upper_bounds, options);
        },
        py::arg("obj_grad_fn"), py::arg("initial_x"),
        py::arg("lower_bounds") = std::vector<double>{},
        py::arg("upper_bounds") = std::vector<double>{},
        py::arg("options") = volsurf::LbfgsOptions{});

    // Calibration pipelines
    m.def("compute_slice_weights", &volsurf::compute_slice_weights, py::arg("slice"),
          py::arg("scheme") = volsurf::WeightingScheme::Uniform);
    m.def("calibrate_sabr_slice", &volsurf::calibrate_sabr_slice, py::arg("slice"),
          py::arg("config") = volsurf::SabrCalibrationConfig{}, py::arg("initial_guess") = nullptr);
    m.def("calibrate_svi_slice", &volsurf::calibrate_svi_slice, py::arg("slice"),
          py::arg("config") = volsurf::SviCalibrationConfig{}, py::arg("initial_guess") = nullptr);
    m.def("calibrate_sabr_surface", &volsurf::calibrate_sabr_surface, py::arg("slices"),
          py::arg("config") = volsurf::SabrCalibrationConfig{});
    m.def("calibrate_svi_surface", &volsurf::calibrate_svi_surface, py::arg("slices"),
          py::arg("config") = volsurf::SviCalibrationConfig{});
    m.def("calibrate_ssvi_surface", &volsurf::calibrate_ssvi_surface, py::arg("slices"),
          py::arg("config") = volsurf::SsviCalibrationConfig{});
    m.def("evaluate_surface_grid", &volsurf::evaluate_surface_grid, py::arg("surface"),
          py::arg("strikes"), py::arg("risk_free_rate") = 0.0, py::arg("dividend_yield") = 0.0);
    m.def("compute_surface_desk_summaries", &volsurf::compute_surface_desk_summaries,
          py::arg("surface"), py::arg("risk_free_rate") = 0.0);

    // Raw Market Data Ingestion & Put-Call Parity Bootstrapping
    py::class_<volsurf::RawOptionQuote>(m, "RawOptionQuote")
        .def(py::init<>())
        .def(py::init([](double strike, double call_bid, double call_ask, double put_bid,
                         double put_ask) {
                 return volsurf::RawOptionQuote{strike, call_bid, call_ask, put_bid, put_ask};
             }),
             py::arg("strike"), py::arg("call_bid"), py::arg("call_ask"), py::arg("put_bid"),
             py::arg("put_ask"))
        .def_readwrite("strike", &volsurf::RawOptionQuote::strike)
        .def_readwrite("call_bid", &volsurf::RawOptionQuote::call_bid)
        .def_readwrite("call_ask", &volsurf::RawOptionQuote::call_ask)
        .def_readwrite("put_bid", &volsurf::RawOptionQuote::put_bid)
        .def_readwrite("put_ask", &volsurf::RawOptionQuote::put_ask);

    py::class_<volsurf::RawOptionSlice>(m, "RawOptionSlice")
        .def(py::init<>())
        .def(py::init([](double expiry, double spot, std::vector<volsurf::RawOptionQuote> quotes) {
                 return volsurf::RawOptionSlice{expiry, spot, std::move(quotes)};
             }),
             py::arg("expiry"), py::arg("spot"),
             py::arg("quotes") = std::vector<volsurf::RawOptionQuote>{})
        .def_readwrite("expiry", &volsurf::RawOptionSlice::expiry)
        .def_readwrite("spot", &volsurf::RawOptionSlice::spot)
        .def_readwrite("quotes", &volsurf::RawOptionSlice::quotes);

    py::class_<volsurf::ParityImpliedSlice>(m, "ParityImpliedSlice")
        .def(py::init<>())
        .def_readwrite("expiry", &volsurf::ParityImpliedSlice::expiry)
        .def_readwrite("spot", &volsurf::ParityImpliedSlice::spot)
        .def_readwrite("inferred_forward", &volsurf::ParityImpliedSlice::inferred_forward)
        .def_readwrite("discount_factor", &volsurf::ParityImpliedSlice::discount_factor)
        .def_readwrite("implied_carry_rate", &volsurf::ParityImpliedSlice::implied_carry_rate)
        .def_readwrite("implied_rate", &volsurf::ParityImpliedSlice::implied_rate)
        .def_readwrite("parity_r_squared", &volsurf::ParityImpliedSlice::parity_r_squared)
        .def_readwrite("parity_rmse", &volsurf::ParityImpliedSlice::parity_rmse)
        .def_readwrite("parity_pairs_used", &volsurf::ParityImpliedSlice::parity_pairs_used)
        .def_readwrite("parity_strikes", &volsurf::ParityImpliedSlice::parity_strikes)
        .def_readwrite("parity_diffs", &volsurf::ParityImpliedSlice::parity_diffs)
        .def_readwrite("parity_residuals", &volsurf::ParityImpliedSlice::parity_residuals)
        .def_readwrite("smile", &volsurf::ParityImpliedSlice::smile);

    m.def("bootstrap_slice_from_raw_quotes", &volsurf::bootstrap_slice_from_raw_quotes,
          py::arg("raw_slice"));
    m.def("bootstrap_surface_from_raw_chain", &volsurf::bootstrap_surface_from_raw_chain,
          py::arg("raw_slices"));
    m.def("parse_raw_chain_csv_string", &volsurf::parse_raw_chain_csv_string,
          py::arg("csv_content"));
    m.def("load_raw_chain_csv", &volsurf::load_raw_chain_csv, py::arg("csv_path"));

    // Dupire Local-Volatility Monte Carlo Exotic Pricer
    py::enum_<volsurf::ExoticPayoffType>(m, "ExoticPayoffType")
        .value("DownAndOutCall", volsurf::ExoticPayoffType::DownAndOutCall)
        .value("UpAndOutPut", volsurf::ExoticPayoffType::UpAndOutPut)
        .value("DownAndInPut", volsurf::ExoticPayoffType::DownAndInPut)
        .value("UpAndInCall", volsurf::ExoticPayoffType::UpAndInCall)
        .value("ArithmeticAsianCall", volsurf::ExoticPayoffType::ArithmeticAsianCall)
        .value("ArithmeticAsianPut", volsurf::ExoticPayoffType::ArithmeticAsianPut)
        .value("ForwardStartCall", volsurf::ExoticPayoffType::ForwardStartCall)
        .value("ForwardStartPut", volsurf::ExoticPayoffType::ForwardStartPut);

    py::class_<volsurf::ExoticOptionSpec>(m, "ExoticOptionSpec")
        .def(py::init<>())
        .def_readwrite("type", &volsurf::ExoticOptionSpec::type)
        .def_readwrite("spot", &volsurf::ExoticOptionSpec::spot)
        .def_readwrite("strike", &volsurf::ExoticOptionSpec::strike)
        .def_readwrite("barrier", &volsurf::ExoticOptionSpec::barrier)
        .def_readwrite("expiry", &volsurf::ExoticOptionSpec::expiry)
        .def_readwrite("start_time", &volsurf::ExoticOptionSpec::start_time)
        .def_readwrite("forward_moneyness", &volsurf::ExoticOptionSpec::forward_moneyness)
        .def_readwrite("risk_free_rate", &volsurf::ExoticOptionSpec::risk_free_rate)
        .def_readwrite("dividend_yield", &volsurf::ExoticOptionSpec::dividend_yield);

    py::class_<volsurf::McPricerConfig>(m, "McPricerConfig")
        .def(py::init<>())
        .def_readwrite("n_paths", &volsurf::McPricerConfig::n_paths)
        .def_readwrite("steps_per_year", &volsurf::McPricerConfig::steps_per_year)
        .def_readwrite("seed", &volsurf::McPricerConfig::seed)
        .def_readwrite("num_threads", &volsurf::McPricerConfig::num_threads)
        .def_readwrite("use_antithetic", &volsurf::McPricerConfig::use_antithetic)
        .def_readwrite("use_control_variate", &volsurf::McPricerConfig::use_control_variate)
        .def_readwrite("use_brownian_bridge", &volsurf::McPricerConfig::use_brownian_bridge)
        .def_readwrite("fallback_local_vol", &volsurf::McPricerConfig::fallback_local_vol)
        .def_readwrite("max_local_vol", &volsurf::McPricerConfig::max_local_vol);

    py::class_<volsurf::ExoticMcResult>(m, "ExoticMcResult")
        .def(py::init<>())
        .def_readonly("dupire_price", &volsurf::ExoticMcResult::dupire_price)
        .def_readonly("dupire_std_error", &volsurf::ExoticMcResult::dupire_std_error)
        .def_readonly("ci_95_low", &volsurf::ExoticMcResult::ci_95_low)
        .def_readonly("ci_95_high", &volsurf::ExoticMcResult::ci_95_high)
        .def_readonly("flat_bs_price", &volsurf::ExoticMcResult::flat_bs_price)
        .def_readonly("flat_atm_vol", &volsurf::ExoticMcResult::flat_atm_vol)
        .def_readonly("skew_adjustment", &volsurf::ExoticMcResult::skew_adjustment)
        .def_readonly("knockout_or_exercise_prob",
                      &volsurf::ExoticMcResult::knockout_or_exercise_prob)
        .def_readonly("elapsed_ms", &volsurf::ExoticMcResult::elapsed_ms)
        .def_readonly("paths_simulated", &volsurf::ExoticMcResult::paths_simulated)
        .def_readonly("time_steps", &volsurf::ExoticMcResult::time_steps);

    m.def("analytical_barrier_bs", &volsurf::analytical_barrier_bs, py::arg("type"),
          py::arg("spot"), py::arg("strike"), py::arg("barrier"), py::arg("expiry"), py::arg("vol"),
          py::arg("r"), py::arg("q"));
    m.def("analytical_forward_start_bs", &volsurf::analytical_forward_start_bs, py::arg("is_call"),
          py::arg("spot"), py::arg("forward_moneyness"), py::arg("start_time"), py::arg("expiry"),
          py::arg("vol"), py::arg("r"), py::arg("q"));
    m.def("analytical_discrete_geom_asian_bs", &volsurf::analytical_discrete_geom_asian_bs,
          py::arg("is_call"), py::arg("spot"), py::arg("strike"), py::arg("expiry"),
          py::arg("n_fixings"), py::arg("vol"), py::arg("r"), py::arg("q"));
    m.def("price_exotic_mc", &volsurf::price_exotic_mc, py::arg("surface"), py::arg("dupire"),
          py::arg("spec"), py::arg("config") = volsurf::McPricerConfig{});
    m.def("price_exotic_mc_from_dupire", &volsurf::price_exotic_mc_from_dupire, py::arg("dupire"),
          py::arg("forwards"), py::arg("flat_atm_vol"), py::arg("spec"),
          py::arg("config") = volsurf::McPricerConfig{});
}
