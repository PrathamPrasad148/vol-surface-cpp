#pragma once

#include "volsurf/dupire.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace volsurf::detail {

/// Contiguous sanitized Dupire local-volatility interpolator in (t, x = ln(K / F_t)).
/// Shares sanitization, boundary clamping, and time-variance interpolation across PDE & MC pricers.
class LocalVolSurface {
public:
    LocalVolSurface(const DupireSurfaceResult& dupire, std::span<const double> forwards,
                    double fallback_vol, double max_vol)
        : expiries_(dupire.expiries), nt_(dupire.n_expiries()), nk_(dupire.n_strikes()),
          k_flat_(nt_ * nk_, 0.0), lv_flat_(nt_ * nk_, fallback_vol) {
        std::vector<double> row(nk_, std::numeric_limits<double>::quiet_NaN());
        for (std::size_t i = 0; i < nt_; ++i) {
            std::fill(row.begin(), row.end(), std::numeric_limits<double>::quiet_NaN());
            const double inv_fwd = 1.0 / forwards[i];
            for (std::size_t j = 0; j < nk_; ++j) {
                k_flat_[i * nk_ + j] = std::log(dupire.strikes[j] * inv_fwd);
                const std::size_t idx = i * nk_ + j;
                const double v = dupire.local_vols[idx];
                if (dupire.valid_mask[idx] != 0 && std::isfinite(v) && v >= 0.0) {
                    row[j] = std::min(v, max_vol);
                }
            }

            double last_valid = fallback_vol;
            bool found_first = false;
            for (std::size_t j = 0; j < nk_; ++j) {
                if (std::isfinite(row[j])) {
                    if (!found_first) {
                        for (std::size_t p = 0; p < j; ++p) {
                            row[p] = row[j];
                        }
                        found_first = true;
                    }
                    last_valid = row[j];
                } else if (found_first) {
                    row[j] = last_valid;
                }
            }
            if (!found_first) {
                std::fill(row.begin(), row.end(), fallback_vol);
            }
            std::copy(row.begin(), row.end(),
                      lv_flat_.begin() + static_cast<std::ptrdiff_t>(i * nk_));
        }

        min_k_ = std::numeric_limits<double>::infinity();
        max_k_ = -std::numeric_limits<double>::infinity();
        for (double k_val : k_flat_) {
            min_k_ = std::min(min_k_, k_val);
            max_k_ = std::max(max_k_, k_val);
        }
        if (!std::isfinite(min_k_) || !std::isfinite(max_k_)) {
            min_k_ = -0.5;
            max_k_ = 0.5;
        }
    }

    [[nodiscard]] double eval(double t, double log_moneyness) const noexcept {
        if (nt_ == 1 || t <= expiries_.front()) {
            return eval_slice(0, log_moneyness);
        }
        if (t >= expiries_.back()) {
            return eval_slice(nt_ - 1, log_moneyness);
        }
        const auto it = std::upper_bound(expiries_.begin(), expiries_.end(), t);
        const std::size_t hi = static_cast<std::size_t>(it - expiries_.begin());
        const std::size_t lo = hi - 1;
        const double alpha = (t - expiries_[lo]) / (expiries_[hi] - expiries_[lo]);
        const double v0 = eval_slice(lo, log_moneyness);
        const double v1 = eval_slice(hi, log_moneyness);
        const double var = v0 * v0 + alpha * (v1 * v1 - v0 * v0);
        return std::sqrt(std::max(0.0, var));
    }

    [[nodiscard]] double min_expiry() const noexcept { return expiries_.front(); }
    [[nodiscard]] double max_expiry() const noexcept { return expiries_.back(); }
    [[nodiscard]] double min_k() const noexcept { return min_k_; }
    [[nodiscard]] double max_k() const noexcept { return max_k_; }

private:
    [[nodiscard]] double eval_slice(std::size_t i, double x) const noexcept {
        const std::size_t offset = i * nk_;
        const double* ks = k_flat_.data() + offset;
        const double* vs = lv_flat_.data() + offset;
        if (nk_ == 1 || x <= ks[0]) {
            return vs[0];
        }
        if (x >= ks[nk_ - 1]) {
            return vs[nk_ - 1];
        }
        const auto it = std::upper_bound(ks, ks + nk_, x);
        const std::size_t hi = static_cast<std::size_t>(it - ks);
        const std::size_t lo = hi - 1;
        const double w = (x - ks[lo]) / (ks[hi] - ks[lo]);
        return vs[lo] + w * (vs[hi] - vs[lo]);
    }

    std::vector<double> expiries_;
    std::size_t nt_{0};
    std::size_t nk_{0};
    std::vector<double> k_flat_;
    std::vector<double> lv_flat_;
    double min_k_{0.0};
    double max_k_{0.0};
};

/// O(1) uniformly resampled (t, log_moneyness) -> local_variance LUT for high-throughput MC loops.
class LocalVolUniformLut {
public:
    struct TimeRowSlice {
        const double* row0{nullptr};
        const double* row1{nullptr};
        double alpha_t{0.0};
    };

    LocalVolUniformLut(const LocalVolSurface& surface, std::size_t nt_bins = 64,
                       std::size_t nk_bins = 128)
        : nt_(std::max<std::size_t>(2, nt_bins)), nk_(std::max<std::size_t>(2, nk_bins)),
          t_min_(surface.min_expiry()), t_max_(surface.max_expiry()), k_min_(surface.min_k()),
          k_max_(surface.max_k()) {
        if (!(t_max_ > t_min_)) {
            t_max_ = t_min_ + 1.0;
            nt_ = 2;
        }
        if (!(k_max_ > k_min_)) {
            k_min_ -= 0.1;
            k_max_ += 0.1;
        }
        inv_dt_ = static_cast<double>(nt_ - 1) / (t_max_ - t_min_);
        inv_dk_ = static_cast<double>(nk_ - 1) / (k_max_ - k_min_);
        max_k_pos_ = static_cast<double>(nk_ - 1);

        var_lut_.resize(nt_ * nk_);
        const double dt_lut = (t_max_ - t_min_) / static_cast<double>(nt_ - 1);
        const double dk_lut = (k_max_ - k_min_) / static_cast<double>(nk_ - 1);
        for (std::size_t it = 0; it < nt_; ++it) {
            const double t = t_min_ + static_cast<double>(it) * dt_lut;
            for (std::size_t ik = 0; ik < nk_; ++ik) {
                const double k = k_min_ + static_cast<double>(ik) * dk_lut;
                const double vol = std::max(1e-4, surface.eval(t, k));
                var_lut_[it * nk_ + ik] = vol * vol;
            }
        }
    }

    [[nodiscard]] TimeRowSlice prepare_time_row(double t) const noexcept {
        if (t <= t_min_) {
            const double* r0 = var_lut_.data();
            return {r0, r0, 0.0};
        }
        if (t >= t_max_) {
            const double* r_last = var_lut_.data() + (nt_ - 1) * nk_;
            return {r_last, r_last, 0.0};
        }
        const double pos_t = (t - t_min_) * inv_dt_;
        const std::size_t i0 = std::min(nt_ - 2, static_cast<std::size_t>(pos_t));
        const double alpha = pos_t - static_cast<double>(i0);
        const double* r0 = var_lut_.data() + i0 * nk_;
        return {r0, r0 + nk_, alpha};
    }

    [[nodiscard]] double eval_variance(const TimeRowSlice& row,
                                       double log_moneyness) const noexcept {
        const double pos = (log_moneyness - k_min_) * inv_dk_;
        if (pos <= 0.0) {
            return row.row0[0] + row.alpha_t * (row.row1[0] - row.row0[0]);
        }
        if (pos >= max_k_pos_) {
            const std::size_t last = nk_ - 1;
            return row.row0[last] + row.alpha_t * (row.row1[last] - row.row0[last]);
        }
        const std::size_t j = std::min(nk_ - 2, static_cast<std::size_t>(pos));
        const double wx = pos - static_cast<double>(j);
        const double v0 = row.row0[j] + wx * (row.row0[j + 1] - row.row0[j]);
        const double v1 = row.row1[j] + wx * (row.row1[j + 1] - row.row1[j]);
        return std::max(1e-8, v0 + row.alpha_t * (v1 - v0));
    }

private:
    std::size_t nt_{0};
    std::size_t nk_{0};
    double t_min_{0.0};
    double t_max_{1.0};
    double k_min_{-0.5};
    double k_max_{0.5};
    double inv_dt_{1.0};
    double inv_dk_{1.0};
    double max_k_pos_{1.0};
    std::vector<double> var_lut_;
};

} // namespace volsurf::detail
