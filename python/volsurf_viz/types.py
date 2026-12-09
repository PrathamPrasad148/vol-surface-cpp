"""Typed configuration models and data containers for the volsurf_viz package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

import volsurf_cpp

ScenarioName: TypeAlias = Literal[
    "Clean Equity Index (SVI)",
    "Real SPX Sample Chain (CSV)",
    "Noisy Market Quotes",
    "Butterfly Arbitrage Stress",
    "Calendar Arbitrage Stress",
    "SABR Skew Surface",
]

ModelName: TypeAlias = Literal[
    "SSVI (Global Arbitrage-Free)",
    "SVI",
    "SABR",
]

WeightingName: TypeAlias = Literal[
    "Uniform",
    "Vega",
    "Inverse Bid-Ask Spread",
    "Bid-Ask Corridor",
]

OptimizerName: TypeAlias = Literal[
    "Levenberg-Marquardt",
    "L-BFGS-B",
]

SCENARIO_OPTIONS: tuple[ScenarioName, ...] = (
    "Clean Equity Index (SVI)",
    "Real SPX Sample Chain (CSV)",
    "Noisy Market Quotes",
    "Butterfly Arbitrage Stress",
    "Calendar Arbitrage Stress",
    "SABR Skew Surface",
)

MODEL_OPTIONS: tuple[ModelName, ...] = (
    "SSVI (Global Arbitrage-Free)",
    "SVI",
    "SABR",
)

WEIGHTING_OPTIONS: tuple[WeightingName, ...] = (
    "Uniform",
    "Vega",
    "Inverse Bid-Ask Spread",
    "Bid-Ask Corridor",
)

OPTIMIZER_OPTIONS: tuple[OptimizerName, ...] = (
    "Levenberg-Marquardt",
    "L-BFGS-B",
)

WEIGHTING_MAP: dict[WeightingName, volsurf_cpp.WeightingScheme] = {
    "Uniform": volsurf_cpp.WeightingScheme.Uniform,
    "Vega": volsurf_cpp.WeightingScheme.VegaWeighted,
    "Inverse Bid-Ask Spread": volsurf_cpp.WeightingScheme.InverseSpreadWeighted,
    "Bid-Ask Corridor": volsurf_cpp.WeightingScheme.BidAskCorridor,
}

OPTIMIZER_MAP: dict[OptimizerName, volsurf_cpp.OptimizerType] = {
    "Levenberg-Marquardt": volsurf_cpp.OptimizerType.LevenbergMarquardt,
    "L-BFGS-B": volsurf_cpp.OptimizerType.LbfgsB,
}

EXOTIC_PAYOFF_MAP: dict[str, volsurf_cpp.ExoticPayoffType] = {
    "Down-and-Out Call": volsurf_cpp.ExoticPayoffType.DownAndOutCall,
    "Up-and-Out Put": volsurf_cpp.ExoticPayoffType.UpAndOutPut,
    "Down-and-In Put": volsurf_cpp.ExoticPayoffType.DownAndInPut,
    "Up-and-In Call": volsurf_cpp.ExoticPayoffType.UpAndInCall,
    "Arithmetic Asian Call": volsurf_cpp.ExoticPayoffType.ArithmeticAsianCall,
    "Arithmetic Asian Put": volsurf_cpp.ExoticPayoffType.ArithmeticAsianPut,
    "Forward-Start Call": volsurf_cpp.ExoticPayoffType.ForwardStartCall,
    "Forward-Start Put": volsurf_cpp.ExoticPayoffType.ForwardStartPut,
}


@dataclass
class SyntheticOptionSurface:
    """Container holding generated or bootstrapped C++ SmileSlice objects and tabular DataFrame."""

    scenario: str
    description: str
    spot: float
    risk_free_rate: float
    dividend_yield: float
    expiries: list[float]
    forwards: list[float]
    strikes: npt.NDArray[np.float64]
    slices: list[volsurf_cpp.SmileSlice]
    dataframe: pd.DataFrame
    parity_slices: list[volsurf_cpp.ParityImpliedSlice] | None = None
    raw_dataframe: pd.DataFrame | None = None


@dataclass(frozen=True)
class DashboardConfig:
    """Immutable snapshot of sidebar calibration and market data controls."""

    scenario: str = "Clean Equity Index (SVI)"
    uploaded_csv_name: str | None = None
    uploaded_csv_text: str | None = None
    noise_bps: float = 10.0
    stress_intensity: float = 1.0
    seed: int = 42
    model_choice: str = "SSVI (Global Arbitrage-Free)"
    weighting_label: WeightingName = "Uniform"
    optimizer_name: OptimizerName = "Levenberg-Marquardt"
    enforce_arb: bool = True
    bfly_pen: float = 25.0
    cal_pen: float = 100.0
    sabr_beta: float = 0.7
    calibrate_beta: bool = False
    grid_strikes_count: int = 45
