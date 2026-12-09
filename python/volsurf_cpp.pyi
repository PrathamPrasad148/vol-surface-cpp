"""PEP 561 type stubs for the volsurf_cpp C++20 pybind11 extension module."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import ClassVar, overload

import numpy as np
import numpy.typing as npt

FloatArray: type = npt.NDArray[np.float64]

class OptionType:
    Call: ClassVar[OptionType]
    Put: ClassVar[OptionType]
    def __init__(self, value: int) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class OptimizerType:
    LevenbergMarquardt: ClassVar[OptimizerType]
    LbfgsB: ClassVar[OptimizerType]
    def __init__(self, value: int) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class WeightingScheme:
    Uniform: ClassVar[WeightingScheme]
    VegaWeighted: ClassVar[WeightingScheme]
    InverseSpreadWeighted: ClassVar[WeightingScheme]
    BidAskCorridor: ClassVar[WeightingScheme]
    def __init__(self, value: int) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ExoticPayoffType:
    DownAndOutCall: ClassVar[ExoticPayoffType]
    UpAndOutPut: ClassVar[ExoticPayoffType]
    DownAndInPut: ClassVar[ExoticPayoffType]
    UpAndInCall: ClassVar[ExoticPayoffType]
    ArithmeticAsianCall: ClassVar[ExoticPayoffType]
    ArithmeticAsianPut: ClassVar[ExoticPayoffType]
    ForwardStartCall: ClassVar[ExoticPayoffType]
    ForwardStartPut: ClassVar[ExoticPayoffType]
    def __init__(self, value: int) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class OptionQuote:
    strike: float
    expiry: float
    forward: float
    market_vol: float
    bid_vol: float
    ask_vol: float
    weight: float
    type: OptionType
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        strike: float,
        expiry: float,
        forward: float,
        market_vol: float,
        bid_vol: float = 0.0,
        ask_vol: float = 0.0,
        weight: float = 1.0,
        type: OptionType = ...,
    ) -> None: ...
    def is_valid(self) -> bool: ...

class SmileSlice:
    expiry: float
    forward: float
    discount_factor: float
    strikes: list[float]
    market_vols: list[float]
    weights: list[float]
    bid_vols: list[float]
    ask_vols: list[float]
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        expiry: float,
        forward: float,
        strikes: npt.ArrayLike,
        market_vols: npt.ArrayLike,
        weights: Sequence[float] = ...,
        discount_factor: float = 1.0,
        bid_vols: Sequence[float] = ...,
        ask_vols: Sequence[float] = ...,
    ) -> None: ...
    def size(self) -> int: ...
    def has_bid_ask(self) -> bool: ...
    def is_valid(self) -> bool: ...
    @staticmethod
    def from_quotes(
        quotes: Sequence[OptionQuote], discount_factor: float = 1.0
    ) -> SmileSlice: ...

class SabrParams:
    alpha: float
    beta: float
    rho: float
    nu: float
    shift: float
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        alpha: float = 0.2,
        beta: float = 0.5,
        rho: float = -0.3,
        nu: float = 0.4,
        shift: float = 0.0,
    ) -> None: ...
    def is_valid(self) -> bool: ...
    def __repr__(self) -> str: ...

class SviParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        a: float = 0.04,
        b: float = 0.1,
        rho: float = -0.4,
        m: float = 0.0,
        sigma: float = 0.1,
    ) -> None: ...
    def min_total_variance(self) -> float: ...
    def wing_slope_bound(self) -> float: ...
    def is_valid(self) -> bool: ...
    def __repr__(self) -> str: ...

class SsviParams:
    rho: float
    eta: float
    gamma: float
    expiries: list[float]
    forwards: list[float]
    theta: list[float]
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        rho: float = -0.4,
        eta: float = 0.8,
        gamma: float = 0.4,
        expiries: Sequence[float] = ...,
        forwards: Sequence[float] = ...,
        theta: Sequence[float] = ...,
    ) -> None: ...
    def butterfly_bound_lhs(self) -> float: ...
    def satisfies_sufficient_no_arbitrage(self) -> bool: ...
    def is_valid(self) -> bool: ...
    def __repr__(self) -> str: ...

class SabrJacobian:
    @property
    def vol(self) -> float: ...
    @property
    def d_alpha(self) -> float: ...
    @property
    def d_beta(self) -> float: ...
    @property
    def d_rho(self) -> float: ...
    @property
    def d_nu(self) -> float: ...

class SviDerivatives:
    @property
    def w(self) -> float: ...
    @property
    def dw_dk(self) -> float: ...
    @property
    def d2w_dk2(self) -> float: ...
    @property
    def d_a(self) -> float: ...
    @property
    def d_b(self) -> float: ...
    @property
    def d_rho(self) -> float: ...
    @property
    def d_m(self) -> float: ...
    @property
    def d_sigma(self) -> float: ...

class SsviDerivatives:
    @property
    def w(self) -> float: ...
    @property
    def dw_dk(self) -> float: ...
    @property
    def d2w_dk2(self) -> float: ...
    @property
    def dw_dtheta(self) -> float: ...
    @property
    def d_rho(self) -> float: ...
    @property
    def d_eta(self) -> float: ...
    @property
    def d_gamma(self) -> float: ...
    @property
    def phi(self) -> float: ...
    @property
    def dphi_dtheta(self) -> float: ...

class SurfaceGrid:
    expiries: list[float]
    forwards: list[float]
    strikes: list[float]
    implied_vols: list[float]
    total_variances: list[float]
    risk_free_rate: float
    dividend_yield: float
    def __init__(self) -> None: ...
    def n_expiries(self) -> int: ...
    def n_strikes(self) -> int: ...
    def implied_vol(self, t_idx: int, k_idx: int) -> float: ...
    def total_variance(self, t_idx: int, k_idx: int) -> float: ...
    def sync_variances_from_vols(self) -> None: ...
    def is_valid(self) -> bool: ...
    def implied_vols_2d(self) -> npt.NDArray[np.float64]: ...
    def total_variances_2d(self) -> npt.NDArray[np.float64]: ...

class ArbitrageViolation:
    @property
    def kind(self) -> str: ...
    @property
    def expiry_index(self) -> int: ...
    @property
    def strike_index(self) -> int: ...
    @property
    def expiry(self) -> float: ...
    @property
    def log_moneyness(self) -> float: ...
    @property
    def strike(self) -> float: ...
    @property
    def severity(self) -> float: ...

class ArbitrageReport:
    @property
    def is_arbitrage_free(self) -> bool: ...
    @property
    def butterfly_arbitrage_free(self) -> bool: ...
    @property
    def calendar_arbitrage_free(self) -> bool: ...
    @property
    def positive_variance(self) -> bool: ...
    @property
    def lee_wing_satisfied(self) -> bool: ...
    @property
    def min_g_value(self) -> float: ...
    @property
    def min_calendar_diff(self) -> float: ...
    @property
    def min_total_variance(self) -> float: ...
    @property
    def max_wing_slope(self) -> float: ...
    @property
    def expiries(self) -> list[float]: ...
    @property
    def log_moneyness_grid(self) -> list[float]: ...
    @property
    def violations(self) -> list[ArbitrageViolation]: ...
    @property
    def butterfly_violation_count(self) -> int: ...
    @property
    def calendar_violation_count(self) -> int: ...
    def butterfly_g_2d(self) -> npt.NDArray[np.float64]: ...
    def calendar_diff_2d(self) -> npt.NDArray[np.float64]: ...

class CalibrationResult:
    @property
    def converged(self) -> bool: ...
    @property
    def has_bid_ask(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def function_evals(self) -> int: ...
    @property
    def rmse(self) -> float: ...
    @property
    def weighted_rmse(self) -> float: ...
    @property
    def max_abs_error(self) -> float: ...
    @property
    def bid_ask_hit_rate(self) -> float: ...
    @property
    def objective_value(self) -> float: ...
    @property
    def grad_norm(self) -> float: ...
    @property
    def elapsed_ms(self) -> float: ...
    @property
    def model_name(self) -> str: ...
    @property
    def status_message(self) -> str: ...
    @property
    def sabr_params(self) -> SabrParams: ...
    @property
    def svi_params(self) -> SviParams: ...
    @property
    def parameters(self) -> list[float]: ...
    @property
    def fitted_vols(self) -> list[float]: ...
    @property
    def residuals(self) -> list[float]: ...

class MultiExpiryCalibrationResult:
    @property
    def all_converged(self) -> bool: ...
    @property
    def arbitrage_free(self) -> bool: ...
    @property
    def has_bid_ask(self) -> bool: ...
    @property
    def total_iterations(self) -> int: ...
    @property
    def total_rmse(self) -> float: ...
    @property
    def weighted_rmse(self) -> float: ...
    @property
    def max_abs_error(self) -> float: ...
    @property
    def bid_ask_hit_rate(self) -> float: ...
    @property
    def elapsed_ms(self) -> float: ...
    @property
    def model_name(self) -> str: ...
    @property
    def expiries(self) -> list[float]: ...
    @property
    def forwards(self) -> list[float]: ...
    @property
    def sabr_slices(self) -> list[SabrParams]: ...
    @property
    def svi_slices(self) -> list[SviParams]: ...
    @property
    def ssvi_params(self) -> SsviParams: ...
    @property
    def slice_results(self) -> list[CalibrationResult]: ...
    @property
    def arbitrage_report(self) -> ArbitrageReport: ...

class DupireSurfaceResult:
    @property
    def expiries(self) -> list[float]: ...
    @property
    def strikes(self) -> list[float]: ...
    @property
    def invalid_points(self) -> int: ...
    @property
    def min_local_vol(self) -> float: ...
    @property
    def max_local_vol(self) -> float: ...
    @property
    def min_density(self) -> float: ...
    def n_expiries(self) -> int: ...
    def n_strikes(self) -> int: ...
    def local_vols_2d(self) -> npt.NDArray[np.float64]: ...
    def risk_neutral_density_2d(self) -> npt.NDArray[np.float64]: ...
    def butterfly_g_2d(self) -> npt.NDArray[np.float64]: ...
    def dw_dt_2d(self) -> npt.NDArray[np.float64]: ...
    def valid_mask_2d(self) -> npt.NDArray[np.uint8]: ...

class DensityDiagnostics:
    @property
    def expiry(self) -> float: ...
    @property
    def forward(self) -> float: ...
    @property
    def integral(self) -> float: ...
    @property
    def mean_strike(self) -> float: ...
    @property
    def variance(self) -> float: ...
    @property
    def min_density(self) -> float: ...
    @property
    def non_negative(self) -> bool: ...
    @property
    def strikes(self) -> list[float]: ...
    @property
    def densities(self) -> list[float]: ...

class DeskSmileSummary:
    @property
    def expiry(self) -> float: ...
    @property
    def forward(self) -> float: ...
    @property
    def atm_vol(self) -> float: ...
    @property
    def vol_25d_call(self) -> float: ...
    @property
    def vol_25d_put(self) -> float: ...
    @property
    def strike_25d_call(self) -> float: ...
    @property
    def strike_25d_put(self) -> float: ...
    @property
    def rr_25d(self) -> float: ...
    @property
    def bf_25d(self) -> float: ...

class BlackGreeks:
    @property
    def price(self) -> float: ...
    @property
    def delta(self) -> float: ...
    @property
    def gamma(self) -> float: ...
    @property
    def vega(self) -> float: ...
    @property
    def vanna(self) -> float: ...
    @property
    def volga(self) -> float: ...

class SmileAdjustedGreeks:
    @property
    def strike(self) -> float: ...
    @property
    def implied_vol(self) -> float: ...
    @property
    def bs(self) -> BlackGreeks: ...
    @property
    def dvol_dforward_sticky_delta(self) -> float: ...
    @property
    def dvol_dforward_model(self) -> float: ...
    @property
    def dvol_dalpha(self) -> float: ...
    @property
    def sticky_strike_delta(self) -> float: ...
    @property
    def sticky_delta(self) -> float: ...
    @property
    def sabr_hagan_delta(self) -> float: ...
    @property
    def bartlett_delta(self) -> float: ...

class PdePricerConfig:
    n_space: int
    time_steps_per_year: int
    min_steps_per_interval: int
    rannacher_steps: int
    x_min: float
    x_max: float
    fallback_local_vol: float
    max_local_vol: float
    def __init__(self) -> None: ...

class DupireRoundtripResult:
    @property
    def passed(self) -> bool: ...
    @property
    def expiries(self) -> list[float]: ...
    @property
    def forwards(self) -> list[float]: ...
    @property
    def strikes(self) -> list[float]: ...
    @property
    def rmse_bps(self) -> float: ...
    @property
    def max_abs_error_bps(self) -> float: ...
    @property
    def elapsed_ms(self) -> float: ...
    @property
    def valid_nodes(self) -> int: ...
    @property
    def total_nodes(self) -> int: ...
    def n_expiries(self) -> int: ...
    def n_strikes(self) -> int: ...
    def target_implied_vols_2d(self) -> npt.NDArray[np.float64]: ...
    def pde_implied_vols_2d(self) -> npt.NDArray[np.float64]: ...
    def error_bps_2d(self) -> npt.NDArray[np.float64]: ...
    def pde_prices_2d(self) -> npt.NDArray[np.float64]: ...

class LmOptions:
    max_iterations: int
    grad_tol: float
    step_tol: float
    cost_tol: float
    initial_lambda: float
    def __init__(self) -> None: ...

class LbfgsOptions:
    max_iterations: int
    history_size: int
    grad_tol: float
    step_tol: float
    cost_tol: float
    def __init__(self) -> None: ...

class OptimizationResult:
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def function_evals(self) -> int: ...
    @property
    def jacobian_evals(self) -> int: ...
    @property
    def final_cost(self) -> float: ...
    @property
    def grad_norm(self) -> float: ...
    @property
    def x(self) -> list[float]: ...
    @property
    def residuals(self) -> list[float]: ...
    @property
    def status_message(self) -> str: ...

class SabrCalibrationConfig:
    beta: float
    shift: float
    calibrate_beta: bool
    use_atm_alpha_solver: bool
    optimizer: OptimizerType
    weighting: WeightingScheme
    max_iterations: int
    tol: float
    multi_start: bool
    def __init__(self) -> None: ...

class SviCalibrationConfig:
    optimizer: OptimizerType
    weighting: WeightingScheme
    max_iterations: int
    tol: float
    multi_start: bool
    enforce_butterfly_arbitrage: bool
    butterfly_penalty: float
    enforce_calendar_arbitrage: bool
    calendar_penalty: float
    arbitrage_grid_points: int
    k_min: float
    k_max: float
    def __init__(self) -> None: ...

class SsviCalibrationConfig:
    optimizer: OptimizerType
    weighting: WeightingScheme
    max_iterations: int
    tol: float
    multi_start: bool
    arbitrage_grid_points: int
    k_min: float
    k_max: float
    def __init__(self) -> None: ...

class RawOptionQuote:
    strike: float
    call_bid: float
    call_ask: float
    put_bid: float
    put_ask: float
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        strike: float,
        call_bid: float,
        call_ask: float,
        put_bid: float,
        put_ask: float,
    ) -> None: ...

class RawOptionSlice:
    expiry: float
    spot: float
    quotes: list[RawOptionQuote]
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        expiry: float,
        spot: float,
        quotes: Sequence[RawOptionQuote] = ...,
    ) -> None: ...

class ParityImpliedSlice:
    expiry: float
    spot: float
    inferred_forward: float
    discount_factor: float
    implied_carry_rate: float
    implied_rate: float
    parity_r_squared: float
    parity_rmse: float
    parity_pairs_used: int
    parity_strikes: list[float]
    parity_diffs: list[float]
    parity_residuals: list[float]
    smile: SmileSlice
    def __init__(self) -> None: ...

class ExoticOptionSpec:
    type: ExoticPayoffType
    spot: float
    strike: float
    barrier: float
    expiry: float
    start_time: float
    forward_moneyness: float
    risk_free_rate: float
    dividend_yield: float
    def __init__(self) -> None: ...

class McPricerConfig:
    n_paths: int
    steps_per_year: int
    seed: int
    num_threads: int
    use_antithetic: bool
    use_control_variate: bool
    use_brownian_bridge: bool
    fallback_local_vol: float
    max_local_vol: float
    def __init__(self) -> None: ...

class ExoticMcResult:
    @property
    def dupire_price(self) -> float: ...
    @property
    def dupire_std_error(self) -> float: ...
    @property
    def ci_95_low(self) -> float: ...
    @property
    def ci_95_high(self) -> float: ...
    @property
    def flat_bs_price(self) -> float: ...
    @property
    def flat_atm_vol(self) -> float: ...
    @property
    def skew_adjustment(self) -> float: ...
    @property
    def knockout_or_exercise_prob(self) -> float: ...
    @property
    def elapsed_ms(self) -> float: ...
    @property
    def paths_simulated(self) -> int: ...
    @property
    def time_steps(self) -> int: ...
    def __init__(self) -> None: ...

# SABR
def sabr_implied_vol(
    strike: float, forward: float, expiry: float, params: SabrParams
) -> float: ...
def sabr_atm_vol(forward: float, expiry: float, params: SabrParams) -> float: ...
def sabr_normal_vol(
    strike: float, forward: float, expiry: float, params: SabrParams
) -> float: ...
def sabr_implied_vol_with_jacobian(
    strike: float, forward: float, expiry: float, params: SabrParams
) -> SabrJacobian: ...
def sabr_solve_alpha_from_atm(
    atm_vol: float,
    forward: float,
    expiry: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float = 0.0,
) -> float: ...
def sabr_implied_vols(
    strikes: npt.ArrayLike, forward: float, expiry: float, params: SabrParams
) -> npt.NDArray[np.float64]: ...

# SVI & Arbitrage
def svi_total_variance(log_moneyness: float, params: SviParams) -> float: ...
def svi_implied_vol(
    log_moneyness: float, expiry: float, params: SviParams
) -> float: ...
def svi_eval_with_derivatives(
    log_moneyness: float, params: SviParams
) -> SviDerivatives: ...
def svi_butterfly_g(log_moneyness: float, params: SviParams) -> float: ...
def total_variance_butterfly_g(
    log_moneyness: float, total_variance: float, dw_dk: float, d2w_dk2: float
) -> float: ...
def svi_total_variances(
    log_moneyness: npt.ArrayLike, params: SviParams
) -> npt.NDArray[np.float64]: ...
def svi_implied_vols(
    strikes: npt.ArrayLike, forward: float, expiry: float, params: SviParams
) -> npt.NDArray[np.float64]: ...
def check_butterfly_arbitrage(
    params: SviParams,
    expiry: float = 1.0,
    forward: float = 100.0,
    k_min: float = -2.5,
    k_max: float = 2.5,
    n_points: int = 201,
    tol: float = -1e-9,
) -> ArbitrageReport: ...
def check_calendar_arbitrage(
    expiries: Sequence[float],
    slices: Sequence[SviParams],
    k_min: float = -2.5,
    k_max: float = 2.5,
    n_points: int = 201,
    tol: float = -1e-9,
) -> ArbitrageReport: ...
def check_surface_arbitrage(
    expiries: Sequence[float],
    forwards: Sequence[float],
    slices: Sequence[SviParams],
    k_min: float = -2.5,
    k_max: float = 2.5,
    n_points: int = 201,
    tol: float = -1e-9,
) -> ArbitrageReport: ...
def check_grid_arbitrage(grid: SurfaceGrid, tol: float = -1e-9) -> ArbitrageReport: ...

# SSVI
def ssvi_phi(theta: float, eta: float, gamma: float) -> float: ...
def ssvi_total_variance(
    log_moneyness: float, theta: float, rho: float, eta: float, gamma: float
) -> float: ...
def ssvi_implied_vol(
    log_moneyness: float,
    expiry: float,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
) -> float: ...
def ssvi_eval_with_derivatives(
    log_moneyness: float, theta: float, rho: float, eta: float, gamma: float
) -> SsviDerivatives: ...
def ssvi_slice_to_svi(ssvi: SsviParams, expiry_idx: int) -> SviParams: ...
def ssvi_to_svi_slices(ssvi: SsviParams) -> list[SviParams]: ...
def ssvi_implied_vols(
    strikes: npt.ArrayLike,
    forward: float,
    expiry: float,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
) -> npt.NDArray[np.float64]: ...
def check_ssvi_arbitrage(
    ssvi: SsviParams,
    k_min: float = -2.5,
    k_max: float = 2.5,
    n_points: int = 201,
    tol: float = -1e-9,
) -> ArbitrageReport: ...
def extract_dupire_from_ssvi(
    ssvi: SsviParams,
    strikes: Sequence[float],
    min_g: float = 1e-8,
    max_local_vol: float = 5.0,
) -> DupireSurfaceResult: ...

# Dupire, Black & Delta Conventions
def black_call_price(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    discount_factor: float = 1.0,
) -> float: ...
def black_put_price(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    discount_factor: float = 1.0,
) -> float: ...
def black_implied_vol(
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> float: ...
def delta_from_strike(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> float: ...
def strike_from_delta(
    delta: float,
    forward: float,
    expiry: float,
    vol: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> float: ...
def smile_strike_from_delta(
    delta: float,
    forward: float,
    expiry: float,
    vol_fn: Callable[[float], float],
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> float: ...
def compute_desk_smile_summary(
    forward: float,
    expiry: float,
    vol_fn: Callable[[float], float],
    discount_factor: float = 1.0,
) -> DeskSmileSummary: ...
def extract_dupire_local_vol(
    grid: SurfaceGrid, min_g: float = 1e-8, max_local_vol: float = 5.0
) -> DupireSurfaceResult: ...
def extract_dupire_from_svi(
    expiries: Sequence[float],
    forwards: Sequence[float],
    slices: Sequence[SviParams],
    strikes: Sequence[float],
    min_g: float = 1e-8,
    max_local_vol: float = 5.0,
) -> DupireSurfaceResult: ...
def compute_risk_neutral_density(
    strikes: Sequence[float],
    implied_vols: Sequence[float],
    forward: float,
    expiry: float,
) -> DensityDiagnostics: ...
def compute_svi_density_diagnostics(
    params: SviParams,
    forward: float,
    expiry: float,
    k_min: float = -3.0,
    k_max: float = 3.0,
    n_points: int = 401,
) -> DensityDiagnostics: ...

# Greeks
def compute_black_greeks(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> BlackGreeks: ...
def compute_sabr_smile_greeks(
    forward: float,
    strike: float,
    expiry: float,
    params: SabrParams,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> SmileAdjustedGreeks: ...
def compute_svi_smile_greeks(
    forward: float,
    strike: float,
    expiry: float,
    params: SviParams,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> SmileAdjustedGreeks: ...
def compute_ssvi_smile_greeks(
    forward: float,
    strike: float,
    expiry: float,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> SmileAdjustedGreeks: ...
def compute_sabr_smile_greeks_strip(
    forward: float,
    strikes: Sequence[float],
    expiry: float,
    params: SabrParams,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> list[SmileAdjustedGreeks]: ...
def compute_svi_smile_greeks_strip(
    forward: float,
    strikes: Sequence[float],
    expiry: float,
    params: SviParams,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> list[SmileAdjustedGreeks]: ...
def compute_ssvi_smile_greeks_strip(
    forward: float,
    strikes: Sequence[float],
    expiry: float,
    theta: float,
    rho: float,
    eta: float,
    gamma: float,
    type: OptionType = ...,
    discount_factor: float = 1.0,
) -> list[SmileAdjustedGreeks]: ...

# Dupire PDE
def solve_dupire_forward_pde(
    dupire: DupireSurfaceResult,
    forwards: Sequence[float],
    target_strikes: Sequence[float],
    config: PdePricerConfig = ...,
) -> npt.NDArray[np.float64]: ...
def validate_dupire_roundtrip(
    surface: MultiExpiryCalibrationResult,
    dupire: DupireSurfaceResult,
    eval_strikes: Sequence[float] = ...,
    config: PdePricerConfig = ...,
) -> DupireRoundtripResult: ...
def validate_grid_dupire_roundtrip(
    reference_grid: SurfaceGrid,
    dupire: DupireSurfaceResult,
    config: PdePricerConfig = ...,
) -> DupireRoundtripResult: ...

# Optimizers
def solve_levenberg_marquardt(
    residual_fn: Callable[[npt.NDArray[np.float64]], npt.ArrayLike],
    jacobian_fn: Callable[[npt.NDArray[np.float64]], npt.ArrayLike] | None,
    initial_x: Sequence[float],
    lower_bounds: Sequence[float] = ...,
    upper_bounds: Sequence[float] = ...,
    options: LmOptions = ...,
) -> OptimizationResult: ...
def solve_lbfgs_b(
    obj_grad_fn: Callable[[npt.NDArray[np.float64]], tuple[float, npt.ArrayLike]],
    initial_x: Sequence[float],
    lower_bounds: Sequence[float] = ...,
    upper_bounds: Sequence[float] = ...,
    options: LbfgsOptions = ...,
) -> OptimizationResult: ...

# Calibration
def compute_slice_weights(
    slice: SmileSlice, scheme: WeightingScheme = ...
) -> list[float]: ...
def calibrate_sabr_slice(
    slice: SmileSlice,
    config: SabrCalibrationConfig = ...,
    initial_guess: SabrParams | None = None,
) -> CalibrationResult: ...
def calibrate_svi_slice(
    slice: SmileSlice,
    config: SviCalibrationConfig = ...,
    initial_guess: SviParams | None = None,
) -> CalibrationResult: ...
def calibrate_sabr_surface(
    slices: Sequence[SmileSlice], config: SabrCalibrationConfig = ...
) -> MultiExpiryCalibrationResult: ...
def calibrate_svi_surface(
    slices: Sequence[SmileSlice], config: SviCalibrationConfig = ...
) -> MultiExpiryCalibrationResult: ...
def calibrate_ssvi_surface(
    slices: Sequence[SmileSlice], config: SsviCalibrationConfig = ...
) -> MultiExpiryCalibrationResult: ...
def evaluate_surface_grid(
    surface: MultiExpiryCalibrationResult,
    strikes: Sequence[float],
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> SurfaceGrid: ...
def compute_surface_desk_summaries(
    surface: MultiExpiryCalibrationResult, risk_free_rate: float = 0.0
) -> list[DeskSmileSummary]: ...

# Raw Market Data & Put-Call Parity
def bootstrap_slice_from_raw_quotes(raw_slice: RawOptionSlice) -> ParityImpliedSlice: ...
def bootstrap_surface_from_raw_chain(
    raw_slices: Sequence[RawOptionSlice],
) -> list[ParityImpliedSlice]: ...
def parse_raw_chain_csv_string(csv_content: str) -> list[RawOptionSlice]: ...
def load_raw_chain_csv(csv_path: str) -> list[RawOptionSlice]: ...

# Exotic Monte Carlo
def analytical_barrier_bs(
    type: ExoticPayoffType,
    spot: float,
    strike: float,
    barrier: float,
    expiry: float,
    vol: float,
    r: float,
    q: float,
) -> float: ...
def analytical_forward_start_bs(
    is_call: bool,
    spot: float,
    forward_moneyness: float,
    start_time: float,
    expiry: float,
    vol: float,
    r: float,
    q: float,
) -> float: ...
def analytical_discrete_geom_asian_bs(
    is_call: bool,
    spot: float,
    strike: float,
    expiry: float,
    n_fixings: int,
    vol: float,
    r: float,
    q: float,
) -> float: ...
def price_exotic_mc(
    surface: MultiExpiryCalibrationResult,
    dupire: DupireSurfaceResult,
    spec: ExoticOptionSpec,
    config: McPricerConfig = ...,
) -> ExoticMcResult: ...
def price_exotic_mc_from_dupire(
    dupire: DupireSurfaceResult,
    forwards: Sequence[float],
    flat_atm_vol: float,
    spec: ExoticOptionSpec,
    config: McPricerConfig = ...,
) -> ExoticMcResult: ...
