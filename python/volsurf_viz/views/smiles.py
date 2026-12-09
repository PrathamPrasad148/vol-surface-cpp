"""Smiles tab view: fitted smile vs. bid-ask corridor, residuals, and calibrated parameters."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import volsurf_cpp

from volsurf_viz.charts import build_residuals_figure, build_smile_figure
from volsurf_viz.types import SyntheticOptionSurface


def _build_parameter_rows(
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    model_choice: str,
) -> list[dict[str, Any]]:
    if model_choice.startswith("SSVI"):
        sp = cal_result.ssvi_params
        return [
            {
                "Expiry": t,
                "Forward": f,
                "theta": sp.theta[i],
                "rho (global)": sp.rho,
                "eta (global)": sp.eta,
                "gamma (global)": sp.gamma,
                "RMSE (bps)": sr.rmse * 1e4,
                "BA Hit (%)": sr.bid_ask_hit_rate * 100.0,
            }
            for i, (t, f, sr) in enumerate(
                zip(cal_result.expiries, cal_result.forwards, cal_result.slice_results, strict=False)
            )
        ]
    if model_choice == "SVI":
        return [
            {
                "Expiry": t,
                "Forward": f,
                "a": p.a,
                "b": p.b,
                "rho": p.rho,
                "m": p.m,
                "sigma": p.sigma,
                "RMSE (bps)": sr.rmse * 1e4,
                "BA Hit (%)": sr.bid_ask_hit_rate * 100.0,
            }
            for t, f, p, sr in zip(
                cal_result.expiries, cal_result.forwards, cal_result.svi_slices, cal_result.slice_results, strict=False
            )
        ]
    return [
        {
            "Expiry": t,
            "Forward": f,
            "alpha": p.alpha,
            "beta": p.beta,
            "rho": p.rho,
            "nu": p.nu,
            "RMSE (bps)": sr.rmse * 1e4,
            "BA Hit (%)": sr.bid_ask_hit_rate * 100.0,
        }
        for t, f, p, sr in zip(
            cal_result.expiries, cal_result.forwards, cal_result.sabr_slices, cal_result.slice_results, strict=False
        )
    ]


def render_smiles_tab(
    data: SyntheticOptionSurface,
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    model_choice: str,
) -> None:
    """Render the Smiles inspection tab."""
    col_sel, _ = st.columns([1, 3])
    with col_sel:
        tenor_idx = int(
            st.selectbox(
                "Select Expiry Tenor",
                list(range(len(data.expiries))),
                format_func=lambda i: f"T = {data.expiries[i]:.2f}Y (F = {data.forwards[i]:.1f})",
                key="smile_tenor",
            )
        )

    slice_obj = data.slices[tenor_idx]
    slice_cal = cal_result.slice_results[tenor_idx]
    fine_k = np.linspace(float(data.strikes[0]), float(data.strikes[-1]), 150, dtype=np.float64)

    if model_choice.startswith("SSVI"):
        sp = cal_result.ssvi_params
        fine_vols = volsurf_cpp.ssvi_implied_vols(
            fine_k.tolist(),
            slice_obj.forward,
            slice_obj.expiry,
            sp.theta[tenor_idx],
            sp.rho,
            sp.eta,
            sp.gamma,
        )
    elif model_choice == "SVI":
        fine_vols = volsurf_cpp.svi_implied_vols(
            fine_k.tolist(), slice_obj.forward, slice_obj.expiry, cal_result.svi_slices[tenor_idx]
        )
    else:
        fine_vols = volsurf_cpp.sabr_implied_vols(
            fine_k.tolist(), slice_obj.forward, slice_obj.expiry, cal_result.sabr_slices[tenor_idx]
        )

    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.plotly_chart(
            build_smile_figure(slice_obj, fine_k, fine_vols, cal_result.model_name),
            width="stretch",
        )
    with c_right:
        res_bps = np.asarray(slice_cal.residuals, dtype=np.float64) * 1e4
        st.plotly_chart(
            build_residuals_figure(
                slice_obj.strikes,
                res_bps,
                slice_cal.rmse * 1e4,
                slice_cal.bid_ask_hit_rate * 100.0,
            ),
            width="stretch",
        )

    st.subheader("Calibrated Parameters")
    st.dataframe(pd.DataFrame(_build_parameter_rows(cal_result, model_choice)), width="stretch")
