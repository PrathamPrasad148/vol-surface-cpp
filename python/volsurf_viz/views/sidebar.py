"""Sidebar control panel renderer for market scenario and calibration settings."""

from __future__ import annotations

import streamlit as st

from volsurf_viz.types import (
    MODEL_OPTIONS,
    OPTIMIZER_OPTIONS,
    SCENARIO_OPTIONS,
    WEIGHTING_OPTIONS,
    DashboardConfig,
)


def render_sidebar() -> DashboardConfig:
    """Render sidebar inputs and return an immutable DashboardConfig snapshot."""
    with st.sidebar:
        st.header("Market Scenario")
        scenario = str(st.selectbox("Option Chain Preset", list(SCENARIO_OPTIONS)))
        uploaded = st.file_uploader(
            "Upload Raw Option Chain CSV",
            type=["csv"],
            help="Columns: expiry,spot,strike,call_bid,call_ask,put_bid,put_ask",
        )
        noise_bps = float(st.slider("Market Quote Noise (bps)", 0.0, 60.0, 10.0, step=2.0))
        stress = float(st.slider("Stress Intensity", 0.2, 2.0, 1.0, step=0.1))
        seed = int(st.number_input("Random Seed", min_value=0, max_value=10000, value=42, step=1))

        st.divider()
        st.header("Calibration Model")
        model_choice = str(st.radio("Parametric Model", list(MODEL_OPTIONS), horizontal=False))
        w_label = st.selectbox("Weighting Scheme", list(WEIGHTING_OPTIONS))
        opt_name = st.selectbox("C++20 Optimizer", list(OPTIMIZER_OPTIONS))

        enforce_arb, bfly_pen, cal_pen = True, 25.0, 100.0
        sabr_beta, calibrate_beta = 0.7, False
        if model_choice == "SVI":
            enforce_arb = bool(st.checkbox("Enforce No-Arbitrage Repair (Butterfly & Calendar)", value=True))
            bfly_pen = float(st.slider("Butterfly Penalty", 1.0, 100.0, 25.0, step=5.0))
            cal_pen = float(st.slider("Calendar Penalty", 1.0, 300.0, 100.0, step=10.0))
        elif model_choice == "SABR":
            sabr_beta = float(st.slider("SABR Beta", 0.0, 1.0, 0.7, step=0.05))
            calibrate_beta = bool(st.checkbox("Jointly Calibrate Beta", value=False))

        grid_n = int(st.slider("Surface Evaluation Grid Strikes", 25, 81, 45, step=4))

    csv_txt = uploaded.getvalue().decode("utf-8") if uploaded is not None else None
    return DashboardConfig(
        scenario=scenario,
        uploaded_csv_name=getattr(uploaded, "name", None),
        uploaded_csv_text=csv_txt,
        noise_bps=noise_bps,
        stress_intensity=stress,
        seed=seed,
        model_choice=model_choice,
        weighting_label=w_label,
        optimizer_name=opt_name,
        enforce_arb=enforce_arb,
        bfly_pen=bfly_pen,
        cal_pen=cal_pen,
        sabr_beta=sabr_beta,
        calibrate_beta=calibrate_beta,
        grid_strikes_count=grid_n,
    )
