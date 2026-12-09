#pragma once

#include "volsurf/types.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace volsurf {

/// Raw Call/Put bid-ask market quotes at a single strike.
struct RawOptionQuote {
    double strike{0.0};
    double call_bid{0.0};
    double call_ask{0.0};
    double put_bid{0.0};
    double put_ask{0.0};
};

/// Unprocessed single-expiry raw option chain quotes.
struct RawOptionSlice {
    double expiry{0.0};
    double spot{0.0};
    std::vector<RawOptionQuote> quotes;
};

/// Result of Put-Call Parity regression and OTM implied-vol bootstrapping for a single expiry.
struct ParityImpliedSlice {
    double expiry{0.0};
    double spot{0.0};
    double inferred_forward{0.0};
    double discount_factor{1.0};
    double implied_carry_rate{0.0};
    double implied_rate{0.0};
    double parity_r_squared{0.0};
    double parity_rmse{0.0};
    std::size_t parity_pairs_used{0};
    std::vector<double> parity_strikes;
    std::vector<double> parity_diffs;
    std::vector<double> parity_residuals;
    SmileSlice smile;
};

/// Infer forward F_T, discount factor D(T), and carry rate (r - q) via weighted Put-Call Parity
/// regression C_mid - P_mid = D(T)*F_T - D(T)*K, then invert OTM puts (K < F_T) and OTM calls
/// (K >= F_T) across bid, mid, and ask into a SmileSlice.
[[nodiscard]] ParityImpliedSlice bootstrap_slice_from_raw_quotes(const RawOptionSlice& raw_slice);

/// Sort raw expiry slices and bootstrap a multi-expiry surface of SmileSlice objects.
[[nodiscard]] std::vector<ParityImpliedSlice>
bootstrap_surface_from_raw_chain(const std::vector<RawOptionSlice>& raw_slices);

/// Parse a raw CSV payload with header `expiry,spot,strike,call_bid,call_ask,put_bid,put_ask`
/// into expiry-grouped RawOptionSlice objects sorted ascending by expiry and strike.
[[nodiscard]] std::vector<RawOptionSlice>
parse_raw_chain_csv_string(const std::string& csv_content);

/// Load and parse a raw option chain CSV file from disk.
[[nodiscard]] std::vector<RawOptionSlice> load_raw_chain_csv(const std::string& csv_path);

} // namespace volsurf
