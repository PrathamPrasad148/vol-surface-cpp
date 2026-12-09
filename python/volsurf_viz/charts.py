"""Pure Plotly figure builders with zero Streamlit dependencies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go

import volsurf_cpp


def build_smile_figure(
    slice_obj: volsurf_cpp.SmileSlice,
    fine_strikes: npt.NDArray[np.float64],
    fine_vols: Sequence[float] | npt.NDArray[np.float64],
    model_name: str,
) -> go.Figure:
    """Plot fitted implied volatility smile overlayed on market quotes and bid-ask corridor."""
    fig = go.Figure()
    if slice_obj.has_bid_ask():
        fig.add_trace(
            go.Scatter(
                x=slice_obj.strikes,
                y=np.asarray(slice_obj.ask_vols, dtype=np.float64) * 100.0,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=slice_obj.strikes,
                y=np.asarray(slice_obj.bid_vols, dtype=np.float64) * 100.0,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.18)",
                name="Bid-Ask Corridor",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=slice_obj.strikes,
            y=np.asarray(slice_obj.market_vols, dtype=np.float64) * 100.0,
            mode="markers",
            name="Market Mid",
            marker=dict(size=7, color="#38bdf8"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fine_strikes,
            y=np.asarray(fine_vols, dtype=np.float64) * 100.0,
            mode="lines",
            name=f"Calibrated {model_name}",
            line=dict(width=2.5, color="#f97316"),
        )
    )
    fig.add_vline(x=slice_obj.forward, line_dash="dash", line_color="gray", annotation_text="Forward")
    fig.update_layout(
        title=f"Implied Volatility Smile (T = {slice_obj.expiry:.2f}Y)",
        xaxis_title="Strike",
        yaxis_title="Implied Volatility (%)",
        height=420,
        template="plotly_dark",
    )
    return fig


def build_residuals_figure(
    strikes: Sequence[float],
    residuals_bps: npt.NDArray[np.float64],
    rmse_bps: float,
    hit_rate_pct: float,
) -> go.Figure:
    """Plot bar chart of calibration implied volatility residuals in basis points."""
    fig = go.Figure(
        go.Bar(
            x=list(strikes),
            y=residuals_bps,
            marker_color=np.where(residuals_bps >= 0, "#34d399", "#f87171"),
        )
    )
    fig.update_layout(
        title=f"Fit Residuals (RMSE = {rmse_bps:.2f} bps | BA Hit = {hit_rate_pct:.0f}%)",
        xaxis_title="Strike",
        yaxis_title="Model - Market (bps)",
        height=420,
        template="plotly_dark",
    )
    return fig


def build_surface_3d_figure(
    k_axis: npt.NDArray[np.float64],
    t_axis: npt.NDArray[np.float64],
    z_pct: npt.NDArray[np.float64],
    *,
    title: str,
    colorscale: str,
    zaxis_title: str,
    colorbar_title: str,
) -> go.Figure:
    """Build a dark-themed 3D Plotly surface plot over (strike, expiry)."""
    fig = go.Figure(
        data=[
            go.Surface(
                x=k_axis,
                y=t_axis,
                z=z_pct,
                colorscale=colorscale,
                colorbar=dict(title=colorbar_title),
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(xaxis_title="Strike", yaxis_title="Expiry (Y)", zaxis_title=zaxis_title),
        height=520,
        template="plotly_dark",
    )
    return fig


def build_density_figure(
    k_axis: npt.NDArray[np.float64],
    expiries: Sequence[float],
    dens_2d: npt.NDArray[np.float64],
) -> go.Figure:
    """Plot Breeden-Litzenberger risk-neutral probability densities across expiries."""
    fig = go.Figure()
    for i, t in enumerate(expiries):
        fig.add_trace(go.Scatter(x=k_axis, y=dens_2d[i], mode="lines", name=f"T = {t:.2f}Y"))
    fig.add_hline(y=0.0, line_dash="dot", line_color="red")
    fig.update_layout(
        xaxis_title="Strike",
        yaxis_title="Risk-Neutral PDF p(K)",
        height=360,
        template="plotly_dark",
    )
    return fig


def build_butterfly_heatmap(
    k_grid_arb: npt.NDArray[np.float64],
    t_arb: npt.NDArray[np.float64],
    g_2d: npt.NDArray[np.float64],
    violation_count: int,
) -> go.Figure:
    """Plot Gatheral-Durrleman butterfly density g(T, k) heatmap."""
    fig = go.Figure(
        data=go.Heatmap(
            x=k_grid_arb,
            y=t_arb,
            z=g_2d,
            colorscale="RdBu",
            zmid=0.0,
            colorbar=dict(title="g(k)"),
        )
    )
    fig.update_layout(
        title=f"Butterfly Density Factor g(T, k) — Violations: {violation_count}",
        xaxis_title="Log-Moneyness ln(K/F)",
        yaxis_title="Expiry (Y)",
        height=430,
        template="plotly_dark",
    )
    return fig


def build_calendar_heatmap(
    k_grid_arb: npt.NDArray[np.float64],
    t_arb: npt.NDArray[np.float64],
    cal_2d: npt.NDArray[np.float64],
    min_calendar_diff: float,
) -> go.Figure:
    """Plot forward-moneyness calendar total variance increments heatmap."""
    pair_labels = [f"{t_arb[i]:.2f}→{t_arb[i + 1]:.2f}Y" for i in range(len(t_arb) - 1)]
    fig = go.Figure(
        data=go.Heatmap(
            x=k_grid_arb,
            y=pair_labels,
            z=cal_2d,
            colorscale="RdBu",
            zmid=0.0,
            colorbar=dict(title="Δw"),
        )
    )
    fig.update_layout(
        title=f"Calendar Total Variance Increment Δw (min = {min_calendar_diff:.5f})",
        xaxis_title="Log-Moneyness ln(K/F)",
        yaxis_title="Expiry Interval",
        height=430,
        template="plotly_dark",
    )
    return fig


def build_delta_hedge_figure(
    strikes: Sequence[float],
    forward: float,
    expiry: float,
    model_choice: str,
    strip: Sequence[volsurf_cpp.SmileAdjustedGreeks],
) -> go.Figure:
    """Plot sticky-strike vs. sticky-delta and SABR Bartlett hedge ratios."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=[item.sticky_strike_delta for item in strip],
            mode="lines",
            name="Sticky-Strike Delta (Black-76)",
            line=dict(width=2.0, color="#94a3b8", dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=[item.sticky_delta for item in strip],
            mode="lines",
            name="Sticky-Delta (Smile-Adjusted)",
            line=dict(width=2.5, color="#38bdf8"),
        )
    )
    if model_choice == "SABR":
        fig.add_trace(
            go.Scatter(
                x=strikes,
                y=[item.sabr_hagan_delta for item in strip],
                mode="lines",
                name="SABR Hagan Delta",
                line=dict(width=2.0, color="#fbbf24"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=strikes,
                y=[item.bartlett_delta for item in strip],
                mode="lines",
                name="Bartlett SABR Delta",
                line=dict(width=2.5, color="#f97316"),
            )
        )
    fig.add_vline(x=forward, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Sticky-Strike vs. Smile-Adjusted Hedge Ratios (T = {expiry:.2f}Y)",
        xaxis_title="Strike",
        yaxis_title="Delta",
        height=420,
        template="plotly_dark",
    )
    return fig


def build_higher_order_greeks_figure(
    strikes: Sequence[float],
    forward: float,
    expiry: float,
    strip: Sequence[volsurf_cpp.SmileAdjustedGreeks],
) -> go.Figure:
    """Plot Black-76 Vanna and Volga smile convexity profiles."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=[item.bs.vanna for item in strip],
            mode="lines",
            name="Vanna (dDelta / dVol)",
            line=dict(width=2.5, color="#a78bfa"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=[item.bs.volga / 100.0 for item in strip],
            mode="lines",
            name="Volga / 100 (dVega / dVol)",
            line=dict(width=2.5, color="#34d399"),
        )
    )
    fig.add_vline(x=forward, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Higher-Order Smile Risk: Vanna & Volga (T = {expiry:.2f}Y)",
        xaxis_title="Strike",
        yaxis_title="Sensitivity",
        height=420,
        template="plotly_dark",
    )
    return fig


def build_pde_comparison_figure(
    strikes: Sequence[float],
    target_iv_pct: npt.NDArray[np.float64],
    pde_iv_pct: npt.NDArray[np.float64],
    expiry: float,
) -> go.Figure:
    """Plot calibrated implied vol vs. Crank-Nicolson Dupire PDE implied vol slice."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=target_iv_pct,
            mode="lines+markers",
            name="Calibrated IV",
            line=dict(color="#38bdf8", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=pde_iv_pct,
            mode="lines+markers",
            name="Dupire Crank-Nicolson PDE IV",
            line=dict(color="#f97316", dash="dash", width=2.5),
        )
    )
    fig.update_layout(
        title=f"Calibrated vs. Dupire PDE Implied Vol (T = {expiry:.2f}Y)",
        xaxis_title="Strike",
        yaxis_title="Implied Volatility (%)",
        height=410,
        template="plotly_dark",
    )
    return fig


def build_pde_error_heatmap(
    strikes: Sequence[float],
    expiries: Sequence[float],
    err_2d_bps: npt.NDArray[np.float64],
) -> go.Figure:
    """Plot closed-loop PDE round-trip error heatmap in basis points."""
    fig = go.Figure(
        data=go.Heatmap(
            x=strikes,
            y=[f"{t:.2f}Y" for t in expiries],
            z=err_2d_bps,
            colorscale="RdBu",
            zmid=0.0,
            colorbar=dict(title="bps"),
        )
    )
    fig.update_layout(
        title="Closed-Loop Round-Trip Error (PDE IV - Calibrated IV, bps)",
        xaxis_title="Strike",
        yaxis_title="Expiry",
        height=410,
        template="plotly_dark",
    )
    return fig


def build_parity_fit_figure(
    strikes: npt.NDArray[np.float64],
    diffs: npt.NDArray[np.float64],
    fitted: npt.NDArray[np.float64],
    forward: float,
    expiry: float,
) -> go.Figure:
    """Plot Put-Call Parity observed differences vs. WLS regression line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=diffs,
            mode="markers",
            name="Observed (C_mid - P_mid)",
            marker=dict(size=7, color="#38bdf8"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=strikes,
            y=fitted,
            mode="lines",
            name="WLS Fit D(T)*(F - K)",
            line=dict(width=2.5, color="#f97316"),
        )
    )
    fig.add_vline(x=forward, line_dash="dot", line_color="gray")
    fig.update_layout(
        title=f"Put-Call Parity WLS Fit (T = {expiry:.2f}Y)",
        xaxis_title="Strike",
        yaxis_title="C_mid - P_mid ($)",
        height=390,
        template="plotly_dark",
    )
    return fig


def build_parity_residuals_figure(
    strikes: npt.NDArray[np.float64],
    residuals: npt.NDArray[np.float64],
    rmse: float,
) -> go.Figure:
    """Plot Put-Call Parity WLS residuals in option currency units."""
    fig = go.Figure(
        data=go.Bar(
            x=strikes,
            y=residuals,
            marker_color="#a78bfa",
            name="Parity Residual",
        )
    )
    fig.update_layout(
        title=f"Put-Call Parity Residuals (RMSE = ${rmse:.4f})",
        xaxis_title="Strike",
        yaxis_title="Observed - Fitted ($)",
        height=390,
        template="plotly_dark",
    )
    return fig


def build_exotic_mc_profile_figure(
    sweep_pcts: npt.NDArray[np.float64],
    sweep_bs: list[float],
    sweep_dup: list[float],
    sweep_ci_lo: list[float],
    sweep_ci_hi: list[float],
    *,
    exotic_label: str,
    x_title: str,
) -> go.Figure:
    """Plot Dupire local-vol MC price (with 95% CI ribbon) vs. Flat BS across barrier or strike."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_pcts,
            y=sweep_bs,
            mode="lines+markers",
            name="Flat Black-Scholes",
            line=dict(color="#94a3b8", dash="dash", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_pcts,
            y=sweep_dup,
            mode="lines+markers",
            name="Dupire Local-Vol MC",
            line=dict(color="#38bdf8", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([sweep_pcts, sweep_pcts[::-1]]),
            y=sweep_ci_hi + sweep_ci_lo[::-1],
            fill="toself",
            fillcolor="rgba(56, 189, 248, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="MC 95% CI",
        )
    )
    fig.update_layout(
        title=f"{exotic_label}: Dupire Local-Vol vs. Flat BS Profile",
        xaxis_title=x_title,
        yaxis_title="Option Price ($)",
        height=410,
        template="plotly_dark",
    )
    return fig


def build_exotic_skew_bar_figure(
    sweep_pcts: npt.NDArray[np.float64],
    skew_diffs: list[float],
    *,
    x_title: str,
) -> go.Figure:
    """Plot exotic skew model risk (Dupire Local-Vol minus Flat Black-Scholes)."""
    fig = go.Figure(
        data=go.Bar(
            x=[f"{p:.0f}%" for p in sweep_pcts],
            y=skew_diffs,
            marker_color=["#ef4444" if v < 0 else "#22c55e" for v in skew_diffs],
            name="Skew Adjustment",
        )
    )
    fig.update_layout(
        title="Skew Model Risk (Dupire Local-Vol minus Flat BS, $)",
        xaxis_title=x_title,
        yaxis_title="Price Adjustment ($)",
        height=410,
        template="plotly_dark",
    )
    return fig
