"""Crank-Nicolson Dupire Forward PDE Round-Trip validation view."""

from __future__ import annotations

import numpy as np
import streamlit as st

import volsurf_cpp
from volsurf_viz.charts import build_pde_comparison_figure, build_pde_error_heatmap
from volsurf_viz.types import SyntheticOptionSurface


def render_pde_tab(
    data: SyntheticOptionSurface,
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    dupire_res: volsurf_cpp.DupireSurfaceResult,
) -> None:
    """Render Crank-Nicolson PDE re-pricing comparison and error heatmap."""
    p_col1, p_col2 = st.columns([2, 1])
    with p_col1:
        run_pde = st.checkbox("Run Crank-Nicolson Dupire Forward PDE Round-Trip Check", value=True)
    with p_col2:
        pde_quality = st.selectbox("PDE Grid Resolution", ["Standard (301 x 120)", "Fine (451 x 180)"])

    if not run_pde:
        return

    pde_cfg = volsurf_cpp.PdePricerConfig()
    if pde_quality.startswith("Fine"):
        pde_cfg.n_space = 451
        pde_cfg.time_steps_per_year = 180
    else:
        pde_cfg.n_space = 301
        pde_cfg.time_steps_per_year = 120

    rt_strikes = np.linspace(float(data.strikes[1]), float(data.strikes[-2]), 15).tolist()
    rt_res = volsurf_cpp.validate_dupire_roundtrip(cal_result, dupire_res, rt_strikes, pde_cfg)

    pm1, pm2, pm3, pm4 = st.columns(4)
    pm1.metric("PDE Round-Trip RMSE", f"{rt_res.rmse_bps:.2f} bps")
    pm2.metric("PDE Max Abs Error", f"{rt_res.max_abs_error_bps:.2f} bps")
    pm3.metric("Valid Nodes", f"{rt_res.valid_nodes} / {rt_res.total_nodes}")
    pm4.metric("PDE Solve Time", f"{rt_res.elapsed_ms:.2f} ms")

    tgt_2d = rt_res.target_implied_vols_2d() * 100.0
    pde_2d = rt_res.pde_implied_vols_2d() * 100.0
    err_2d = rt_res.error_bps_2d()

    pde_tenor = int(
        st.selectbox(
            "Inspect Tenor Round-Trip Fit",
            list(range(len(rt_res.expiries))),
            format_func=lambda i: f"T = {rt_res.expiries[i]:.2f}Y",
            key="pde_tenor",
        )
    )
    pl, pr = st.columns(2)
    with pl:
        st.plotly_chart(
            build_pde_comparison_figure(rt_strikes, tgt_2d[pde_tenor], pde_2d[pde_tenor], rt_res.expiries[pde_tenor]),
            use_container_width=True,
        )
    with pr:
        st.plotly_chart(
            build_pde_error_heatmap(rt_strikes, rt_res.expiries, err_2d),
            use_container_width=True,
        )
