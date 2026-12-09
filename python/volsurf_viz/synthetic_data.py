"""Realistic multi-tenor equity/index option chain generator with controlled noise & arbitrage stress cases."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import volsurf_cpp

from volsurf_viz.types import SyntheticOptionSurface


def generate_synthetic_surface(
    scenario: str = "Clean Equity Index (SVI)",
    seed: int = 42,
    noise_bps: float = 8.0,
    stress_intensity: float = 1.0,
    expiries: Sequence[float] = (0.08, 0.25, 0.50, 1.00, 1.50, 2.00),
    n_strikes: int = 21,
) -> SyntheticOptionSurface:
    """Generate realistic multi-expiry option chains and arbitrage stress cases.

    Parameters
    ----------
    scenario:
        One of:
        - "Clean Equity Index (SVI)"
        - "Noisy Market Quotes"
        - "Butterfly Arbitrage Stress"
        - "Calendar Arbitrage Stress"
        - "SABR Skew Surface"
    seed:
        Random seed for deterministic reproducible noise.
    noise_bps:
        Gaussian microstructure noise scale in volatility basis points (1 bp = 1e-4).
    stress_intensity:
        Multiplier >= 0 scaling injected arbitrage anomalies for stress scenarios.
    expiries:
        Sorted strictly positive option tenors in years.
    n_strikes:
        Number of strikes per expiry slice.
    """
    rng = np.random.default_rng(seed)

    if scenario == "SABR Skew Surface":
        spot = 100.0
        r = 0.04
        q = 0.01
    else:
        spot = 4500.0
        r = 0.045
        q = 0.015

    exp_list = [float(t) for t in expiries]
    forwards = [spot * float(np.exp((r - q) * t)) for t in exp_list]
    strikes = np.linspace(0.72 * spot, 1.32 * spot, n_strikes, dtype=np.float64)

    slices: list[volsurf_cpp.SmileSlice] = []
    rows: list[dict[str, float]] = []

    for idx, (t, fwd) in enumerate(zip(exp_list, forwards, strict=False)):
        if scenario == "SABR Skew Surface":
            # Realistic multi-tenor SABR surface with beta=0.7
            beta = 0.7
            atm_scale = (0.21 - 0.02 * np.exp(-t)) * (fwd ** (1.0 - beta))
            sabr = volsurf_cpp.SabrParams(
                alpha=float(atm_scale),
                beta=beta,
                rho=float(-0.48 + 0.06 * min(t, 2.0)),
                nu=float(0.55 - 0.12 * np.tanh(t)),
            )
            base_vols = volsurf_cpp.sabr_implied_vols(strikes, fwd, t, sabr)
        else:
            # Smooth SPX-like arbitrage-free equity skew backbone (SSVI-compatible)
            th = 0.036 * t + 0.0012 * (1.0 - float(np.exp(-3.0 * t)))
            rho_val = -0.52 + 0.04 * float(np.tanh(0.8 * t))
            eta_val = 1.02
            gamma_val = 0.40
            phi_val = eta_val / ((th ** gamma_val) * ((1.0 + th) ** (1.0 - gamma_val)))
            b_val = 0.5 * th * phi_val
            m_val = -rho_val / phi_val + 0.004 * t
            sigma_val = float(np.sqrt(max(1e-8, 1.0 - rho_val * rho_val))) / phi_val
            a_val = 0.5 * th * (1.0 - rho_val * rho_val)

            svi = volsurf_cpp.SviParams(
                a=float(a_val),
                b=float(b_val),
                rho=float(rho_val),
                m=float(m_val),
                sigma=float(sigma_val),
            )
            base_vols = volsurf_cpp.svi_implied_vols(strikes, fwd, t, svi)

        vols = np.array(base_vols, dtype=np.float64)
        k_log = np.log(strikes / fwd)

        # Apply controlled heteroskedastic bid-ask microstructure noise across ALL presets
        effective_noise = max(0.0, float(noise_bps)) * 1e-4
        wing_scale = 1.0 + 1.8 * np.abs(k_log)
        if effective_noise > 0.0:
            vols = vols + rng.normal(0.0, effective_noise * wing_scale, size=vols.shape)

        # Inject explicit arbitrage stress cases
        if scenario == "Butterfly Arbitrage Stress" and idx == min(2, len(exp_list) - 1):
            # Sharp localized dip at ATM-ish strike creates negative Call convexity d2C/dK2 < 0
            center = n_strikes // 2
            bump = np.zeros_like(vols)
            bump[center] = -0.045 * stress_intensity
            if center > 0:
                bump[center - 1] = 0.015 * stress_intensity
            if center + 1 < n_strikes:
                bump[center + 1] = 0.015 * stress_intensity
            vols = np.maximum(0.03, vols + bump)

        if scenario == "Calendar Arbitrage Stress" and idx == 0 and len(exp_list) > 1:
            # Elevate short-dated front slice above next maturity total variance
            vols = vols * (1.55 + 0.35 * stress_intensity)

        vols = np.clip(vols, 0.02, 2.50)

        # Realistic bid/ask half-spread widening in OTM wings (never below 3 bps)
        half_spread = np.maximum(3.0e-4, 1.5 * effective_noise) * (1.0 + 2.2 * np.abs(k_log))
        bid_vols = np.maximum(0.01, vols - half_spread)
        ask_vols = vols + half_spread

        # Weight quotes inversely to wing spread squared (tightest liquid quotes near ATM)
        inv_spread_w = 1.0 / np.square(np.maximum(1e-4, ask_vols - bid_vols))
        inv_spread_w = inv_spread_w / np.mean(inv_spread_w)
        weights = inv_spread_w.tolist()
        df = float(np.exp(-r * t))

        slices.append(
            volsurf_cpp.SmileSlice(
                expiry=t,
                forward=fwd,
                strikes=strikes,
                market_vols=vols,
                weights=weights,
                discount_factor=df,
                bid_vols=bid_vols.tolist(),
                ask_vols=ask_vols.tolist(),
            )
        )

        for k_val, k_lg, v_val, b_val, a_val, w_val in zip(
            strikes, k_log, vols, bid_vols, ask_vols, weights, strict=False
        ):
            rows.append(
                {
                    "expiry": t,
                    "forward": fwd,
                    "strike": float(k_val),
                    "log_moneyness": float(k_lg),
                    "market_vol": float(v_val),
                    "bid_iv": float(b_val),
                    "ask_iv": float(a_val),
                    "total_variance": float(v_val * v_val * t),
                    "weight": float(w_val),
                }
            )

    descriptions = {
        "Clean Equity Index (SVI)": "Arbitrage-free SPX-style multi-tenor implied volatility surface with smooth negative equity skew.",
        "Noisy Market Quotes": "Equity surface perturbed by heteroskedastic wing microstructure noise (higher variance in OTM wings).",
        "Butterfly Arbitrage Stress": "Injected mid-tenor local strike dip inducing negative risk-neutral density (g(k) < 0).",
        "Calendar Arbitrage Stress": "Short-end front-month variance spike crossing above the 3M slice (w(T1, k) > w(T2, k)).",
        "SABR Skew Surface": "CEV-backbone stochastic volatility surface generated from Hagan SABR (beta = 0.7).",
    }

    return SyntheticOptionSurface(
        scenario=scenario,
        description=descriptions.get(scenario, "Synthetic option surface"),
        spot=spot,
        risk_free_rate=r,
        dividend_yield=q,
        expiries=exp_list,
        forwards=forwards,
        strikes=strikes,
        slices=slices,
        dataframe=pd.DataFrame(rows),
    )


def default_spx_sample_chain_path() -> Path:
    """Return the bundled SPX sample raw option chain CSV path."""
    candidates = (
        Path(__file__).resolve().parent / "data" / "spx_sample_chain.csv",
        Path(__file__).resolve().parents[2] / "data" / "spx_sample_chain.csv",
        Path.cwd() / "data" / "spx_sample_chain.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[1]

def load_raw_option_chain(
    csv_path_or_text: str | Path | None = None,
    *,
    is_path: bool = True,
    scenario: str = "Real SPX Sample Chain (CSV)",
) -> SyntheticOptionSurface:
    """Parse a raw Call/Put bid-ask option chain CSV and bootstrap via C++ Put-Call Parity."""
    if csv_path_or_text is None:
        raw_slices = volsurf_cpp.load_raw_chain_csv(str(default_spx_sample_chain_path()))
    elif is_path:
        raw_slices = volsurf_cpp.load_raw_chain_csv(str(csv_path_or_text))
    else:
        raw_slices = volsurf_cpp.parse_raw_chain_csv_string(str(csv_path_or_text))

    parity_slices = volsurf_cpp.bootstrap_surface_from_raw_chain(raw_slices)
    if not parity_slices:
        raise ValueError("Raw option chain contained no valid expiry slices")

    spot = float(parity_slices[0].spot)
    expiries = [float(p.expiry) for p in parity_slices]
    forwards = [float(p.inferred_forward) for p in parity_slices]
    r = float(np.median([p.implied_rate for p in parity_slices]))
    q = float(np.median([p.implied_rate - p.implied_carry_rate for p in parity_slices]))

    k_lo = max(min(p.smile.strikes) for p in parity_slices)
    k_hi = min(max(p.smile.strikes) for p in parity_slices)
    if k_hi <= k_lo:
        k_lo = 0.80 * spot
        k_hi = 1.20 * spot
    strikes = np.linspace(k_lo, k_hi, 31, dtype=np.float64)

    slices = [p.smile for p in parity_slices]
    rows: list[dict[str, float]] = []
    for p in parity_slices:
        s = p.smile
        for k_val, v_val, b_val, a_val, w_val in zip(
            s.strikes, s.market_vols, s.bid_vols, s.ask_vols, s.weights, strict=False
        ):
            rows.append(
                {
                    "expiry": float(s.expiry),
                    "forward": float(s.forward),
                    "strike": float(k_val),
                    "log_moneyness": float(np.log(k_val / s.forward)),
                    "market_vol": float(v_val),
                    "bid_iv": float(b_val),
                    "ask_iv": float(a_val),
                    "total_variance": float(v_val * v_val * s.expiry),
                    "weight": float(w_val),
                }
            )

    raw_rows: list[dict[str, float]] = []
    for rs in raw_slices:
        for quote in rs.quotes:
            raw_rows.append(
                {
                    "expiry": float(rs.expiry),
                    "spot": float(rs.spot),
                    "strike": float(quote.strike),
                    "call_bid": float(quote.call_bid),
                    "call_ask": float(quote.call_ask),
                    "put_bid": float(quote.put_bid),
                    "put_ask": float(quote.put_ask),
                }
            )

    return SyntheticOptionSurface(
        scenario=scenario,
        description=(
            f"Bootstrapped {len(parity_slices)}-tenor raw Call/Put chain ({len(raw_rows)} quotes) "
            f"via C++ Put-Call Parity regression (r={r:.2%}, q={q:.2%})."
        ),
        spot=spot,
        risk_free_rate=r,
        dividend_yield=q,
        expiries=expiries,
        forwards=forwards,
        strikes=strikes,
        slices=slices,
        dataframe=pd.DataFrame(rows),
        parity_slices=parity_slices,
        raw_dataframe=pd.DataFrame(raw_rows),
    )
