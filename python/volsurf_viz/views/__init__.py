"""Modular Streamlit dashboard tab renderers for volsurf_viz."""

from volsurf_viz.views.arbitrage import render_arbitrage_tab
from volsurf_viz.views.exotics import render_exotics_tab
from volsurf_viz.views.greeks import render_greeks_tab
from volsurf_viz.views.parity import render_parity_tab
from volsurf_viz.views.pde import render_pde_tab
from volsurf_viz.views.sidebar import render_sidebar
from volsurf_viz.views.smiles import render_smiles_tab
from volsurf_viz.views.surfaces import render_surfaces_tab

__all__ = [
    "render_arbitrage_tab",
    "render_exotics_tab",
    "render_greeks_tab",
    "render_parity_tab",
    "render_pde_tab",
    "render_sidebar",
    "render_smiles_tab",
    "render_surfaces_tab",
]
