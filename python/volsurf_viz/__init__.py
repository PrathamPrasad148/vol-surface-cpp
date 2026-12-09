"""Visualization, synthetic option-chain generator, and raw CSV loader for vol-surface-cpp."""

from volsurf_viz.synthetic_data import (
    default_spx_sample_chain_path,
    generate_synthetic_surface,
    load_raw_option_chain,
)
from volsurf_viz.types import DashboardConfig, SyntheticOptionSurface

__all__ = [
    "DashboardConfig",
    "SyntheticOptionSurface",
    "default_spx_sample_chain_path",
    "generate_synthetic_surface",
    "load_raw_option_chain",
]
__version__ = "0.2.0"
