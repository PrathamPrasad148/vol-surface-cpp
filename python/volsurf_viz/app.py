"""Thin Streamlit orchestration entrypoint for the vol-surface-cpp Quant Desk Engine."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
import streamlit as st

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
for _candidate in (_REPO_ROOT / "python", _REPO_ROOT / "build", _REPO_ROOT / "build-release"):
    if _candidate.exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import volsurf_cpp  # noqa: E402

from volsurf_viz import views  # noqa: E402
from volsurf_viz.synthetic_data import (  # noqa: E402
    default_spx_sample_chain_path,
    generate_synthetic_surface,
    load_raw_option_chain,
)
from volsurf_viz.types import OPTIMIZER_MAP, WEIGHTING_MAP, DashboardConfig, SyntheticOptionSurface  # noqa: E402


@st.cache_data(show_spinner=False)
def _cached_synthetic_table(scenario: str, seed: int, noise_bps: float, stress: float) -> dict[str, Any]:
    surf = generate_synthetic_surface(scenario=scenario, seed=seed, noise_bps=noise_bps, stress_intensity=stress)
    return {
        "scenario": surf.scenario, "description": surf.description, "spot": surf.spot,
        "r": surf.risk_free_rate, "q": surf.dividend_yield, "expiries": surf.expiries,
        "forwards": surf.forwards, "strikes": surf.strikes, "df": surf.dataframe,
    }


@st.cache_data(show_spinner=False)
def _cached_raw_csv_text(uploaded_text: str | None) -> str:
    return uploaded_text if uploaded_text is not None else default_spx_sample_chain_path().read_text(encoding="utf-8")


def _load_surface(cfg: DashboardConfig) -> SyntheticOptionSurface:
    if cfg.uploaded_csv_text is not None:
        return load_raw_option_chain(_cached_raw_csv_text(cfg.uploaded_csv_text), is_path=False, scenario=f"Uploaded CSV ({cfg.uploaded_csv_name})")
    if cfg.scenario == "Real SPX Sample Chain (CSV)":
        return load_raw_option_chain(_cached_raw_csv_text(None), is_path=False, scenario="Real SPX Sample Chain (CSV)")
    cached = _cached_synthetic_table(cfg.scenario, cfg.seed, cfg.noise_bps, cfg.stress_intensity)
    df = cached["df"]
    slices: list[volsurf_cpp.SmileSlice] = []
    for t, f in zip(cached["expiries"], cached["forwards"], strict=False):
        sub = df[df["expiry"] == t]
        s = volsurf_cpp.SmileSlice()
        s.expiry, s.forward, s.discount_factor = float(t), float(f), float(np.exp(-cached["r"] * t))
        s.strikes, s.market_vols = sub["strike"].tolist(), sub["market_vol"].tolist()
        s.bid_vols, s.ask_vols, s.weights = sub["bid_iv"].tolist(), sub["ask_iv"].tolist(), sub["weight"].tolist()
        slices.append(s)
    return SyntheticOptionSurface(
        scenario=cached["scenario"], description=cached["description"], spot=cached["spot"],
        risk_free_rate=cached["r"], dividend_yield=cached["q"], expiries=cached["expiries"],
        forwards=cached["forwards"], strikes=cached["strikes"], slices=slices, dataframe=df,
    )


def _calibrate_and_extract(
    data: SyntheticOptionSurface, cfg: DashboardConfig
) -> tuple[volsurf_cpp.MultiExpiryCalibrationResult, volsurf_cpp.SurfaceGrid, volsurf_cpp.DupireSurfaceResult]:
    opt_enum, w_enum = OPTIMIZER_MAP[cfg.optimizer_name], WEIGHTING_MAP[cfg.weighting_label]
    if cfg.model_choice.startswith("SSVI"):
        c_cfg = volsurf_cpp.SsviCalibrationConfig()
        c_cfg.optimizer, c_cfg.weighting = opt_enum, w_enum
        cal_result = volsurf_cpp.calibrate_ssvi_surface(data.slices, c_cfg)
    elif cfg.model_choice == "SVI":
        c_cfg = volsurf_cpp.SviCalibrationConfig()
        c_cfg.optimizer, c_cfg.weighting = opt_enum, w_enum
        c_cfg.enforce_butterfly_arbitrage = c_cfg.enforce_calendar_arbitrage = cfg.enforce_arb
        c_cfg.butterfly_penalty, c_cfg.calendar_penalty = cfg.bfly_pen, cfg.cal_pen
        cal_result = volsurf_cpp.calibrate_svi_surface(data.slices, c_cfg)
    else:
        c_cfg = volsurf_cpp.SabrCalibrationConfig()
        c_cfg.optimizer, c_cfg.weighting, c_cfg.beta, c_cfg.calibrate_beta = opt_enum, w_enum, cfg.sabr_beta, cfg.calibrate_beta
        cal_result = volsurf_cpp.calibrate_sabr_surface(data.slices, c_cfg)
    eval_strikes = np.linspace(float(data.strikes[0]), float(data.strikes[-1]), cfg.grid_strikes_count).tolist()
    grid = volsurf_cpp.evaluate_surface_grid(cal_result, eval_strikes, risk_free_rate=data.risk_free_rate, dividend_yield=data.dividend_yield)
    if cfg.model_choice.startswith("SSVI"):
        dupire_res = volsurf_cpp.extract_dupire_from_ssvi(cal_result.ssvi_params, eval_strikes)
    elif cfg.model_choice == "SVI":
        dupire_res = volsurf_cpp.extract_dupire_from_svi(cal_result.expiries, cal_result.forwards, cal_result.svi_slices, eval_strikes)
    else:
        dupire_res = volsurf_cpp.extract_dupire_local_vol(grid)
    return cal_result, grid, dupire_res


def _render_kpis(cal_result: volsurf_cpp.MultiExpiryCalibrationResult, arb: volsurf_cpp.ArbitrageReport) -> None:
    r1 = st.columns(3)
    r1[0].metric("Total RMSE", f"{cal_result.total_rmse * 1e4:.1f} bps", delta=f"Wtd {cal_result.weighted_rmse * 1e4:.1f} bps", delta_color="off")
    r1[1].metric("Bid-Ask Hit", f"{cal_result.bid_ask_hit_rate * 100.0:.1f}%" if cal_result.has_bid_ask else "N/A")
    r1[2].metric("Max Fit Error", f"{cal_result.max_abs_error * 1e4:.1f} bps")
    r2 = st.columns(3)
    r2[0].metric("Arbitrage", "PASS" if cal_result.arbitrage_free else "FAIL")
    r2[1].metric("Min Butterfly g(k)", f"{arb.min_g_value:.3f}")
    r2[2].metric("Solve Time", f"{cal_result.elapsed_ms:.2f} ms", delta=f"Min Δw {arb.min_calendar_diff:.4f}", delta_color="off")


def main() -> None:
    st.set_page_config(page_title="vol-surface-cpp | Quant Desk Engine", page_icon="📈", layout="wide")
    st.title("vol-surface-cpp — Quantitative Volatility Surface & Dupire PDE Engine")
    st.caption("C++20 Put-Call Parity, SABR / SVI / Global SSVI, Bartlett Greeks, Dupire PDE & xoshiro+LUT Exotic MC.")
    cfg = views.render_sidebar()
    data = _load_surface(cfg)
    st.info(data.description)
    cal_result, grid, dupire_res = _calibrate_and_extract(data, cfg)
    _render_kpis(cal_result, cal_result.arbitrage_report)
    tabs = st.tabs(
        ["Smiles", "3D Surfaces", "Arbitrage", "Greeks & Risk", "PDE Round-Trip", "Parity & Raw Chain", "Exotic MC Pricer"]
    )
    tab_renderers = [
        lambda: views.render_smiles_tab(data, cal_result, cfg.model_choice),
        lambda: views.render_surfaces_tab(cal_result, grid, dupire_res),
        lambda: views.render_arbitrage_tab(cal_result.arbitrage_report),
        lambda: views.render_greeks_tab(data, cal_result, cfg.model_choice),
        lambda: views.render_pde_tab(data, cal_result, dupire_res),
        lambda: views.render_parity_tab(data),
        lambda: views.render_exotics_tab(data, cal_result, dupire_res, cfg.seed),
    ]
    for tab, renderer in zip(tabs, tab_renderers, strict=False):
        with tab:
            renderer()


if __name__ == "__main__":
    main()
