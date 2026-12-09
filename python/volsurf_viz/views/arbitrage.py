"""Static Butterfly and Calendar Arbitrage heatmap tab view."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import volsurf_cpp
from volsurf_viz.charts import build_butterfly_heatmap, build_calendar_heatmap


def render_arbitrage_tab(arb: volsurf_cpp.ArbitrageReport) -> None:
    """Render static butterfly density and calendar variance arbitrage diagnostics."""
    g_2d = arb.butterfly_g_2d()
    cal_2d = arb.calendar_diff_2d()
    k_grid_arb = np.asarray(arb.log_moneyness_grid, dtype=np.float64)
    t_arb = np.asarray(arb.expiries, dtype=np.float64)

    h_left, h_right = st.columns(2)
    with h_left:
        st.plotly_chart(
            build_butterfly_heatmap(k_grid_arb, t_arb, g_2d, arb.butterfly_violation_count),
            use_container_width=True,
        )
    with h_right:
        if cal_2d.size > 0:
            st.plotly_chart(
                build_calendar_heatmap(k_grid_arb, t_arb, cal_2d, arb.min_calendar_diff),
                use_container_width=True,
            )
        else:
            st.info("Need at least two expiries for calendar arbitrage heatmap.")

    if arb.violations:
        st.warning(f"Detected {len(arb.violations)} static arbitrage violation(s) on evaluation grid.")
        viol_df = pd.DataFrame(
            [
                {
                    "Kind": v.kind,
                    "Expiry": v.expiry,
                    "Log-Moneyness": v.log_moneyness,
                    "Strike": v.strike,
                    "Severity": v.severity,
                }
                for v in arb.violations[:200]
            ]
        )
        st.dataframe(viol_df, use_container_width=True)
    else:
        st.success("Surface passed all butterfly, calendar, variance positivity, and Lee wing checks.")
