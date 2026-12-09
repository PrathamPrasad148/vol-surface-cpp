#include "volsurf/market_data.hpp"
#include "volsurf/dupire.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace volsurf {
namespace {

inline std::string trim_copy(const std::string& s) {
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

bool try_invert_otm(double price, double forward, double strike, double expiry, OptionType type,
                    double discount_factor, double& vol_out) noexcept {
    if (!std::isfinite(price) || price <= 0.0) {
        return false;
    }
    try {
        const double v = black_implied_vol(price, forward, strike, expiry, type, discount_factor);
        if (std::isfinite(v) && v > 0.0) {
            vol_out = v;
            return true;
        }
    } catch (const std::exception&) {
        return false;
    }
    return false;
}

} // namespace

ParityImpliedSlice bootstrap_slice_from_raw_quotes(const RawOptionSlice& raw_slice) {
    if (!std::isfinite(raw_slice.expiry) || raw_slice.expiry <= 0.0 ||
        !std::isfinite(raw_slice.spot) || raw_slice.spot <= 0.0) {
        throw std::invalid_argument(
            "bootstrap_slice_from_raw_quotes: expiry and spot must be positive");
    }
    if (raw_slice.quotes.empty()) {
        throw std::invalid_argument("bootstrap_slice_from_raw_quotes: quotes cannot be empty");
    }

    std::vector<RawOptionQuote> sorted = raw_slice.quotes;
    std::sort(sorted.begin(), sorted.end(),
              [](const RawOptionQuote& a, const RawOptionQuote& b) { return a.strike < b.strike; });

    // 1. Collect valid two-sided Call/Put quote pairs for weighted Put-Call Parity regression
    std::vector<double> p_strikes;
    std::vector<double> p_diffs;
    std::vector<double> p_weights;

    for (const auto& q : sorted) {
        if (!std::isfinite(q.strike) || q.strike <= 0.0) {
            continue;
        }
        const bool call_ok = std::isfinite(q.call_bid) && std::isfinite(q.call_ask) &&
                             q.call_bid >= 0.0 && q.call_ask > q.call_bid;
        const bool put_ok = std::isfinite(q.put_bid) && std::isfinite(q.put_ask) &&
                            q.put_bid >= 0.0 && q.put_ask > q.put_bid;
        if (!call_ok || !put_ok) {
            continue;
        }
        const double c_mid = 0.5 * (q.call_bid + q.call_ask);
        const double p_mid = 0.5 * (q.put_bid + q.put_ask);
        const double total_spread = (q.call_ask - q.call_bid) + (q.put_ask - q.put_bid);
        const double w = 1.0 / std::pow(std::max(1e-4, total_spread), 2);
        p_strikes.push_back(q.strike);
        p_diffs.push_back(c_mid - p_mid);
        p_weights.push_back(w);
    }

    if (p_strikes.size() < 3) {
        throw std::invalid_argument("bootstrap_slice_from_raw_quotes: need at least 3 valid "
                                    "two-sided Call/Put strike pairs");
    }

    // 2. Weighted linear least squares: y = alpha + beta * K
    double w_sum = 0.0;
    double wk_sum = 0.0;
    double wy_sum = 0.0;
    for (std::size_t i = 0; i < p_strikes.size(); ++i) {
        w_sum += p_weights[i];
        wk_sum += p_weights[i] * p_strikes[i];
        wy_sum += p_weights[i] * p_diffs[i];
    }
    const double k_bar = wk_sum / w_sum;
    const double y_bar = wy_sum / w_sum;

    double s_kk = 0.0;
    double s_ky = 0.0;
    double s_yy = 0.0;
    for (std::size_t i = 0; i < p_strikes.size(); ++i) {
        const double dk = p_strikes[i] - k_bar;
        const double dy = p_diffs[i] - y_bar;
        s_kk += p_weights[i] * dk * dk;
        s_ky += p_weights[i] * dk * dy;
        s_yy += p_weights[i] * dy * dy;
    }

    if (!(s_kk > 1e-12)) {
        throw std::invalid_argument(
            "bootstrap_slice_from_raw_quotes: degenerate strike dispersion");
    }

    const double beta = s_ky / s_kk;
    const double alpha = y_bar - beta * k_bar;
    const double discount_factor = -beta;
    if (!std::isfinite(discount_factor) || discount_factor <= 0.0 || discount_factor > 1.5) {
        throw std::invalid_argument(
            "bootstrap_slice_from_raw_quotes: Put-Call Parity inferred invalid discount factor");
    }

    const double inferred_forward = alpha / discount_factor;
    if (!std::isfinite(inferred_forward) || inferred_forward <= 0.0) {
        throw std::invalid_argument(
            "bootstrap_slice_from_raw_quotes: Put-Call Parity inferred non-positive forward");
    }

    std::vector<double> p_residuals(p_strikes.size(), 0.0);
    double w_sse = 0.0;
    double sse = 0.0;
    for (std::size_t i = 0; i < p_strikes.size(); ++i) {
        const double resid = p_diffs[i] - (alpha + beta * p_strikes[i]);
        p_residuals[i] = resid;
        w_sse += p_weights[i] * resid * resid;
        sse += resid * resid;
    }

    const double r_squared = (s_yy > 1e-16) ? std::clamp(1.0 - w_sse / s_yy, 0.0, 1.0) : 1.0;
    const double parity_rmse = std::sqrt(sse / static_cast<double>(p_strikes.size()));

    // 3. Invert OTM Puts (K < F_T) and OTM Calls (K >= F_T) across bid, mid, ask
    SmileSlice smile;
    smile.expiry = raw_slice.expiry;
    smile.forward = inferred_forward;
    smile.discount_factor = discount_factor;

    for (const auto& q : sorted) {
        if (!std::isfinite(q.strike) || q.strike <= 0.0) {
            continue;
        }
        const bool is_put = (q.strike < inferred_forward);
        const OptionType otm_type = is_put ? OptionType::Put : OptionType::Call;
        const double bid_px = is_put ? q.put_bid : q.call_bid;
        const double ask_px = is_put ? q.put_ask : q.call_ask;
        if (!std::isfinite(bid_px) || !std::isfinite(ask_px) || bid_px < 0.0 || ask_px <= bid_px) {
            continue;
        }
        const double mid_px = 0.5 * (bid_px + ask_px);
        double mid_iv = 0.0;
        if (!try_invert_otm(mid_px, inferred_forward, q.strike, raw_slice.expiry, otm_type,
                            discount_factor, mid_iv)) {
            continue;
        }

        double bid_iv = 0.0;
        if (!try_invert_otm(bid_px, inferred_forward, q.strike, raw_slice.expiry, otm_type,
                            discount_factor, bid_iv)) {
            bid_iv = std::max(1e-4, 0.5 * mid_iv);
        }

        double ask_iv = 0.0;
        if (!try_invert_otm(ask_px, inferred_forward, q.strike, raw_slice.expiry, otm_type,
                            discount_factor, ask_iv)) {
            ask_iv = std::max(mid_iv + 1e-4, 2.0 * mid_iv - bid_iv);
        }

        bid_iv = std::clamp(bid_iv, 1e-4, mid_iv);
        ask_iv = std::max(ask_iv, mid_iv + 1e-5);

        smile.strikes.push_back(q.strike);
        smile.market_vols.push_back(mid_iv);
        smile.bid_vols.push_back(bid_iv);
        smile.ask_vols.push_back(ask_iv);
    }

    if (smile.empty()) {
        throw std::invalid_argument("bootstrap_slice_from_raw_quotes: no valid OTM quotes could be "
                                    "inverted to implied volatility");
    }

    const std::size_t n_obs = smile.size();
    smile.weights.resize(n_obs);
    for (std::size_t i = 0; i < n_obs; ++i) {
        const double iv_sp = std::max(1e-4, smile.ask_vols[i] - smile.bid_vols[i]);
        smile.weights[i] = 1.0 / (iv_sp * iv_sp);
    }
    const double mean_w = std::accumulate(smile.weights.begin(), smile.weights.end(), 0.0) /
                          static_cast<double>(n_obs);
    if (mean_w > 0.0) {
        for (double& w : smile.weights) {
            w /= mean_w;
        }
    }

    if (!smile.is_valid()) {
        throw std::runtime_error(
            "bootstrap_slice_from_raw_quotes: constructed SmileSlice failed validation");
    }

    ParityImpliedSlice out;
    out.expiry = raw_slice.expiry;
    out.spot = raw_slice.spot;
    out.inferred_forward = inferred_forward;
    out.discount_factor = discount_factor;
    out.implied_carry_rate = std::log(inferred_forward / raw_slice.spot) / raw_slice.expiry;
    out.implied_rate = -std::log(discount_factor) / raw_slice.expiry;
    out.parity_r_squared = r_squared;
    out.parity_rmse = parity_rmse;
    out.parity_pairs_used = p_strikes.size();
    out.parity_strikes = std::move(p_strikes);
    out.parity_diffs = std::move(p_diffs);
    out.parity_residuals = std::move(p_residuals);
    out.smile = std::move(smile);
    return out;
}

std::vector<ParityImpliedSlice>
bootstrap_surface_from_raw_chain(const std::vector<RawOptionSlice>& raw_slices) {
    if (raw_slices.empty()) {
        throw std::invalid_argument("bootstrap_surface_from_raw_chain: raw_slices cannot be empty");
    }
    std::vector<RawOptionSlice> sorted = raw_slices;
    std::sort(sorted.begin(), sorted.end(),
              [](const RawOptionSlice& a, const RawOptionSlice& b) { return a.expiry < b.expiry; });
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        if (sorted[i].expiry <= sorted[i - 1].expiry) {
            throw std::invalid_argument(
                "bootstrap_surface_from_raw_chain: duplicate or non-increasing expiry");
        }
    }

    std::vector<ParityImpliedSlice> result;
    result.reserve(sorted.size());
    for (const auto& s : sorted) {
        result.push_back(bootstrap_slice_from_raw_quotes(s));
    }
    return result;
}

std::vector<RawOptionSlice> parse_raw_chain_csv_string(const std::string& csv_content) {
    std::istringstream stream(csv_content);
    std::string line;
    bool header_checked = false;

    std::map<double, RawOptionSlice> by_expiry;
    std::size_t line_no = 0;

    while (std::getline(stream, line)) {
        ++line_no;
        const std::string cleaned = trim_copy(line);
        if (cleaned.empty() || cleaned[0] == '#') {
            continue;
        }
        std::istringstream row_ss(cleaned);
        std::string cell;
        std::vector<std::string> fields;
        while (std::getline(row_ss, cell, ',')) {
            fields.push_back(trim_copy(cell));
        }

        if (!header_checked) {
            header_checked = true;
            // Skip header row if non-numeric first column
            if (!fields.empty() && !fields[0].empty() &&
                std::isalpha(static_cast<unsigned char>(fields[0][0]))) {
                continue;
            }
        }

        if (fields.size() != 7) {
            throw std::invalid_argument(
                "parse_raw_chain_csv_string: expected 7 CSV columns at line " +
                std::to_string(line_no));
        }

        const double expiry = std::stod(fields[0]);
        const double spot = std::stod(fields[1]);
        const double strike = std::stod(fields[2]);
        const double call_bid = std::stod(fields[3]);
        const double call_ask = std::stod(fields[4]);
        const double put_bid = std::stod(fields[5]);
        const double put_ask = std::stod(fields[6]);

        auto& slice = by_expiry[expiry];
        if (slice.quotes.empty()) {
            slice.expiry = expiry;
            slice.spot = spot;
        }
        slice.quotes.push_back(RawOptionQuote{strike, call_bid, call_ask, put_bid, put_ask});
    }

    if (by_expiry.empty()) {
        throw std::invalid_argument("parse_raw_chain_csv_string: no option quote rows found");
    }

    std::vector<RawOptionSlice> out;
    out.reserve(by_expiry.size());
    for (auto& [exp, sl] : by_expiry) {
        (void)exp;
        std::sort(
            sl.quotes.begin(), sl.quotes.end(),
            [](const RawOptionQuote& a, const RawOptionQuote& b) { return a.strike < b.strike; });
        out.push_back(std::move(sl));
    }
    return out;
}

std::vector<RawOptionSlice> load_raw_chain_csv(const std::string& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("load_raw_chain_csv: unable to open file " + csv_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_raw_chain_csv_string(oss.str());
}

} // namespace volsurf
