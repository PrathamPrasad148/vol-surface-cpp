"""Dupire Local-Volatility Monte Carlo Exotic Pricer tab view."""

from __future__ import annotations

import numpy as np
import streamlit as st

import volsurf_cpp
from volsurf_viz.charts import build_exotic_mc_profile_figure, build_exotic_skew_bar_figure
from volsurf_viz.types import EXOTIC_PAYOFF_MAP, SyntheticOptionSurface


def render_exotics_tab(
    data: SyntheticOptionSurface,
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    dupire_res: volsurf_cpp.DupireSurfaceResult,
    seed: int,
) -> None:
    """Render multi-threaded xoshiro+LUT Dupire Monte Carlo exotic pricer view."""
    mc_c1, mc_c2, mc_c3, mc_c4 = st.columns(4)
    with mc_c1:
        exotic_label = str(
            st.selectbox("Exotic Payoff", list(EXOTIC_PAYOFF_MAP.keys()), key="mc_payoff")
        )
        exotic_type = EXOTIC_PAYOFF_MAP[exotic_label]
    with mc_c2:
        max_exp = float(data.expiries[-1])
        slider_min = float(round(min(0.25, 0.5 * max_exp), 3))
        slider_max = float(max(round(max_exp, 3), slider_min + 0.05))
        default_exp = float(round(min(max(slider_min, 1.0), slider_max), 3))
        mc_expiry = float(
            st.slider(
                "Expiry T2 (Y)",
                min_value=slider_min,
                max_value=slider_max,
                value=default_exp,
                step=0.05,
                key="mc_expiry",
            )
        )
    with mc_c3:
        strike_pct = float(
            st.slider(
                "Strike / Kappa (% Spot)",
                min_value=75.0,
                max_value=125.0,
                value=100.0,
                step=2.5,
                key="mc_strike_pct",
            )
        )
    with mc_c4:
        n_mc_paths = int(
            st.selectbox(
                "Antithetic MC Paths",
                [10000, 25000, 50000, 100000],
                index=1,
                key="mc_paths",
            )
        )

    is_down_barrier = exotic_label.startswith("Down-and-")
    is_up_barrier = exotic_label.startswith("Up-and-")
    is_fwd_start = exotic_label.startswith("Forward-Start")

    barrier_pct = 85.0
    start_time_t1 = max(0.05, round(0.25 * mc_expiry, 2))
    if is_down_barrier:
        barrier_pct = float(
            st.slider(
                "Down Barrier (% Spot)",
                min_value=60.0,
                max_value=96.0,
                value=85.0,
                step=2.0,
                key="mc_down_barrier",
            )
        )
    elif is_up_barrier:
        barrier_pct = float(
            st.slider(
                "Up Barrier (% Spot)",
                min_value=104.0,
                max_value=145.0,
                value=118.0,
                step=2.0,
                key="mc_up_barrier",
            )
        )
    elif is_fwd_start:
        start_time_t1 = float(
            st.slider(
                "Forward Fix Start Time T1 (Y)",
                min_value=0.05,
                max_value=float(round(max(0.10, mc_expiry - 0.05), 2)),
                value=float(round(min(0.25 * mc_expiry, max(0.05, mc_expiry - 0.05)), 2)),
                step=0.05,
                key="mc_start_t1",
            )
        )

    spec = volsurf_cpp.ExoticOptionSpec()
    spec.type = exotic_type
    spec.spot = float(data.spot)
    spec.strike = float(data.spot * (strike_pct / 100.0))
    spec.barrier = float(data.spot * (barrier_pct / 100.0))
    spec.expiry = float(mc_expiry)
    spec.start_time = float(start_time_t1)
    spec.forward_moneyness = float(strike_pct / 100.0)
    spec.risk_free_rate = float(data.risk_free_rate)
    spec.dividend_yield = float(data.dividend_yield)

    mc_cfg = volsurf_cpp.McPricerConfig()
    mc_cfg.n_paths = n_mc_paths
    mc_cfg.steps_per_year = 100
    mc_cfg.seed = int(seed)

    mc_res = volsurf_cpp.price_exotic_mc(cal_result, dupire_res, spec, mc_cfg)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric(
        "Dupire LV Price",
        f"${mc_res.dupire_price:,.2f}",
        delta=f"SE ±{mc_res.dupire_std_error:.3f}",
        delta_color="off",
    )
    m_col2.metric(
        "Flat BS Price",
        f"${mc_res.flat_bs_price:,.2f}",
        delta=f"ATM {mc_res.flat_atm_vol * 100.0:.2f}%",
        delta_color="off",
    )
    m_col3.metric(
        "Skew Model Risk",
        f"{mc_res.skew_adjustment:+.2f}",
        delta=f"95% CI [{mc_res.ci_95_low:.2f}, {mc_res.ci_95_high:.2f}]",
        delta_color="off",
    )
    prob_label = "Barrier Hit Prob" if (is_down_barrier or is_up_barrier) else "Exercise Prob"
    m_col4.metric(
        prob_label,
        f"{mc_res.knockout_or_exercise_prob * 100.0:.1f}%",
        delta=f"{mc_res.elapsed_ms:.1f} ms",
        delta_color="off",
    )

    sweep_cfg = volsurf_cpp.McPricerConfig()
    sweep_cfg.n_paths = 12000
    sweep_cfg.steps_per_year = 80
    sweep_cfg.seed = int(seed)

    if is_down_barrier:
        sweep_pcts = np.linspace(65.0, 95.0, 7, dtype=np.float64)
        x_title = "Barrier Level (% Spot)"
    elif is_up_barrier:
        sweep_pcts = np.linspace(105.0, 140.0, 7, dtype=np.float64)
        x_title = "Barrier Level (% Spot)"
    else:
        sweep_pcts = np.linspace(80.0, 120.0, 7, dtype=np.float64)
        x_title = "Forward Moneyness (%)" if is_fwd_start else "Strike (% Spot)"

    sweep_dup: list[float] = []
    sweep_bs: list[float] = []
    sweep_ci_lo: list[float] = []
    sweep_ci_hi: list[float] = []

    for pct in sweep_pcts:
        sw_spec = volsurf_cpp.ExoticOptionSpec()
        sw_spec.type = exotic_type
        sw_spec.spot = spec.spot
        sw_spec.expiry = spec.expiry
        sw_spec.start_time = spec.start_time
        sw_spec.risk_free_rate = spec.risk_free_rate
        sw_spec.dividend_yield = spec.dividend_yield
        if is_down_barrier or is_up_barrier:
            sw_spec.strike = spec.strike
            sw_spec.barrier = float(spec.spot * (pct / 100.0))
        elif is_fwd_start:
            sw_spec.strike = spec.spot
            sw_spec.forward_moneyness = float(pct / 100.0)
        else:
            sw_spec.strike = float(spec.spot * (pct / 100.0))
        sw_res = volsurf_cpp.price_exotic_mc(cal_result, dupire_res, sw_spec, sweep_cfg)
        sweep_dup.append(sw_res.dupire_price)
        sweep_bs.append(sw_res.flat_bs_price)
        sweep_ci_lo.append(sw_res.ci_95_low)
        sweep_ci_hi.append(sw_res.ci_95_high)

    mc_pl, mc_pr = st.columns(2)
    with mc_pl:
        st.plotly_chart(
            build_exotic_mc_profile_figure(
                sweep_pcts,
                sweep_bs,
                sweep_dup,
                sweep_ci_lo,
                sweep_ci_hi,
                exotic_label=exotic_label,
                x_title=x_title,
            ),
            use_container_width=True,
        )
    with mc_pr:
        skew_diffs = [d - b for d, b in zip(sweep_dup, sweep_bs)]
        st.plotly_chart(
            build_exotic_skew_bar_figure(sweep_pcts, skew_diffs, x_title=x_title),
            use_container_width=True,
        )
