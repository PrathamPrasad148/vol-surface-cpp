"""3D Surfaces & Risk-Neutral Density tab view."""

from __future__ import annotations

import numpy as np
import streamlit as st

import volsurf_cpp
from volsurf_viz.charts import build_density_figure, build_surface_3d_figure


def render_surfaces_tab(
    cal_result: volsurf_cpp.MultiExpiryCalibrationResult,
    grid: volsurf_cpp.SurfaceGrid,
    dupire_res: volsurf_cpp.DupireSurfaceResult,
) -> None:
    """Render 3D implied vol, Dupire local vol, and risk-neutral probability density charts."""
    imp_2d = grid.implied_vols_2d() * 100.0
    loc_2d = dupire_res.local_vols_2d() * 100.0
    t_axis = np.asarray(grid.expiries, dtype=np.float64)
    k_axis = np.asarray(grid.strikes, dtype=np.float64)

    s_left, s_right = st.columns(2)
    with s_left:
        st.plotly_chart(
            build_surface_3d_figure(
                k_axis,
                t_axis,
                imp_2d,
                title=f"Calibrated {cal_result.model_name} Implied Volatility Surface",
                colorscale="Viridis",
                zaxis_title="Implied Vol (%)",
                colorbar_title="IV (%)",
            ),
            use_container_width=True,
        )
    with s_right:
        st.plotly_chart(
            build_surface_3d_figure(
                k_axis,
                t_axis,
                loc_2d,
                title=f"Dupire Local Volatility Surface (invalid pts: {dupire_res.invalid_points})",
                colorscale="Plasma",
                zaxis_title="Local Vol (%)",
                colorbar_title="Local Vol (%)",
            ),
            use_container_width=True,
        )

    st.subheader("Breeden-Litzenberger Risk-Neutral Probability Density")
    st.plotly_chart(
        build_density_figure(k_axis, grid.expiries, dupire_res.risk_neutral_density_2d()),
        use_container_width=True,
    )
