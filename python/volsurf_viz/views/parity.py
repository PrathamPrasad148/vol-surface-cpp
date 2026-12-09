"""Put-Call Parity regression & raw Call/Put option chain diagnostics view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from volsurf_viz.charts import build_parity_fit_figure, build_parity_residuals_figure
from volsurf_viz.types import SyntheticOptionSurface


def render_parity_tab(data: SyntheticOptionSurface) -> None:
    """Render Put-Call Parity inferred forward/carry diagnostics and raw chain quotes."""
    if not data.parity_slices:
        st.info(
            "Put-Call Parity bootstrapping diagnostics are active when using "
            "'Real SPX Sample Chain (CSV)' or an uploaded raw Call/Put CSV."
        )
        synth_fwd_df = pd.DataFrame(
            [
                {
                    "Expiry (Y)": t,
                    "Spot": data.spot,
                    "Forward": f,
                    "Implied Carry (r - q)": (float(np.log(f / data.spot) / t) if t > 0 else 0.0),
                    "Strikes": len(s.strikes),
                }
                for t, f, s in zip(data.expiries, data.forwards, data.slices)
            ]
        )
        st.dataframe(synth_fwd_df, use_container_width=True)
        return

    p_slices = data.parity_slices
    p_col1, p_col2, p_col3 = st.columns(3)
    p_col1.metric("Implied Rate r", f"{data.risk_free_rate * 100.0:.2f}%")
    p_col2.metric("Implied Div Yield q", f"{data.dividend_yield * 100.0:.2f}%")
    p_col3.metric("Min Parity R^2", f"{min(p.parity_r_squared for p in p_slices):.6f}")

    parity_summary_df = pd.DataFrame(
        [
            {
                "Expiry (Y)": p.expiry,
                "Inferred Forward": p.inferred_forward,
                "Discount Factor D(T)": p.discount_factor,
                "Implied Carry (r-q %)": p.implied_carry_rate * 100.0,
                "Implied Rate r (%)": p.implied_rate * 100.0,
                "Parity R^2": p.parity_r_squared,
                "Parity RMSE ($)": p.parity_rmse,
                "Valid Quote Pairs": p.parity_pairs_used,
            }
            for p in p_slices
        ]
    )
    st.subheader("Put-Call Parity Term Structure & Regression Diagnostics")
    st.dataframe(parity_summary_df, use_container_width=True)

    p_tenor = int(
        st.selectbox(
            "Inspect Put-Call Parity Regression Tenor",
            list(range(len(p_slices))),
            format_func=lambda i: (
                f"T = {p_slices[i].expiry:.2f}Y "
                f"(F = {p_slices[i].inferred_forward:.2f}, D = {p_slices[i].discount_factor:.5f})"
            ),
            key="parity_tenor",
        )
    )
    p_sel = p_slices[p_tenor]
    p_strikes = np.asarray(p_sel.parity_strikes, dtype=np.float64)
    p_diffs = np.asarray(p_sel.parity_diffs, dtype=np.float64)
    p_resids = np.asarray(p_sel.parity_residuals, dtype=np.float64)
    p_fitted = p_sel.discount_factor * (p_sel.inferred_forward - p_strikes)

    pl_par, pr_par = st.columns(2)
    with pl_par:
        st.plotly_chart(
            build_parity_fit_figure(p_strikes, p_diffs, p_fitted, p_sel.inferred_forward, p_sel.expiry),
            use_container_width=True,
        )
    with pr_par:
        st.plotly_chart(
            build_parity_residuals_figure(p_strikes, p_resids, p_sel.parity_rmse),
            use_container_width=True,
        )

    if data.raw_dataframe is not None:
        st.subheader("Raw Call / Put Bid-Ask Market Quotes")
        st.dataframe(data.raw_dataframe, use_container_width=True, height=280)
