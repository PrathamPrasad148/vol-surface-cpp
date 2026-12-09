"""Smile-Adjusted Greeks & Vol-Desk Tenor Risk-Reversal / Butterfly view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import volsurf_cpp
from volsurf_viz.charts import build_delta_hedge_figure, build_higher_order_greeks_figure
from volsurf_viz.types import SyntheticOptionSurface


def render_greeks_tab(
    data: SyntheticOptionSurface,
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    model_choice: str,
) -> None:
    """Render Sticky-Strike / Sticky-Delta / Bartlett SABR Greeks and 25D RR/BF table."""
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        g_tenor_idx = int(
            st.selectbox(
                "Greeks Expiry Tenor",
                list(range(len(data.expiries))),
                format_func=lambda i: f"T = {data.expiries[i]:.2f}Y (F = {data.forwards[i]:.1f})",
                key="greek_tenor",
            )
        )
    with g_col2:
        opt_type_str = st.radio("Option Type", ["Call", "Put"], horizontal=True, key="greek_opt_type")

    opt_type_enum = volsurf_cpp.OptionType.Call if opt_type_str == "Call" else volsurf_cpp.OptionType.Put
    g_fwd = cal_result.forwards[g_tenor_idx]
    g_exp = cal_result.expiries[g_tenor_idx]
    g_df = float(np.exp(-data.risk_free_rate * g_exp))
    g_strikes = np.linspace(float(data.strikes[0]), float(data.strikes[-1]), 61).tolist()

    if model_choice.startswith("SSVI"):
        sp = cal_result.ssvi_params
        g_strip = volsurf_cpp.compute_ssvi_smile_greeks_strip(
            g_fwd, g_strikes, g_exp, sp.theta[g_tenor_idx], sp.rho, sp.eta, sp.gamma, opt_type_enum, g_df
        )
    elif model_choice == "SVI":
        g_strip = volsurf_cpp.compute_svi_smile_greeks_strip(
            g_fwd, g_strikes, g_exp, cal_result.svi_slices[g_tenor_idx], opt_type_enum, g_df
        )
    else:
        g_strip = volsurf_cpp.compute_sabr_smile_greeks_strip(
            g_fwd, g_strikes, g_exp, cal_result.sabr_slices[g_tenor_idx], opt_type_enum, g_df
        )

    gl, gr = st.columns(2)
    with gl:
        st.plotly_chart(
            build_delta_hedge_figure(g_strikes, g_fwd, g_exp, model_choice, g_strip),
            use_container_width=True,
        )
    with gr:
        st.plotly_chart(
            build_higher_order_greeks_figure(g_strikes, g_fwd, g_exp, g_strip),
            use_container_width=True,
        )

    st.subheader("Tenor ATM / 25-Delta Risk-Reversal & Butterfly Desk Summary")
    desk_summaries = volsurf_cpp.compute_surface_desk_summaries(cal_result, data.risk_free_rate)
    desk_df = pd.DataFrame(
        [
            {
                "Expiry (Y)": s.expiry,
                "Forward": s.forward,
                "ATM Vol (%)": s.atm_vol * 100.0,
                "25D Put K": s.strike_25d_put,
                "25D Call K": s.strike_25d_call,
                "25D Put Vol (%)": s.vol_25d_put * 100.0,
                "25D Call Vol (%)": s.vol_25d_call * 100.0,
                "25D RR (bps)": s.rr_25d * 1e4,
                "25D BF (bps)": s.bf_25d * 1e4,
            }
            for s in desk_summaries
        ]
    )
    st.dataframe(desk_df, use_container_width=True)
