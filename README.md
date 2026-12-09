# `vol-surface-cpp`

[![CI](https://github.com/PrathamPrasad148/vol-surface-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/PrathamPrasad148/vol-surface-cpp/actions/workflows/ci.yml)

A production-grade **C++20 and Python** quantitative finance library for **Raw Option Chain Put-Call Parity Bootstrapping**, **SABR, SVI & Global Arbitrage-Free SSVI Volatility Surface Calibration**, **Bid-Ask / Vega-Weighted Fitting**, **Static No-Arbitrage Validation**, **Analytical & Smile-Adjusted Bartlett Greeks**, **Crank-Nicolson Dupire Local Volatility PDE Validation**, and **Dupire Local-Volatility Monte Carlo Exotic Pricing**, exposed via `pybind11` with NumPy array views and an interactive **Streamlit** dashboard.

---

## Features & Quantitative Architecture

- **Raw Option Chain Ingestion & Put-Call Parity Bootstrapping** (`include/volsurf/market_data.hpp`, `src/market_data.cpp`)
  - Parses raw multi-tenor Call & Put bid-ask chains (`data/spx_sample_chain.csv` or uploaded CSVs) and filters valid two-sided quote pairs.
  - Infers the forward curve $F_T$, discount factor $D(T)$, and implied carry $r - q$ per expiry via inverse-spread weighted Put-Call Parity least squares, then inverts OTM puts where $K < F_T$ and OTM calls where $K \ge F_T$ across bid, mid, and ask into `SmileSlice` inputs:

    $$C_{\text{mid}}(K) - P_{\text{mid}}(K) = D(T) F_T - D(T) K$$
- **Hagan SABR Engine** (`include/volsurf/sabr.hpp`, `src/sabr.cpp`)
  - General CEV backbone $\beta \in [0, 1]$ with optional forward shift $s \ge 0$ (`shift`) for low/negative rates.
  - Smooth near-ATM asymptotics using a 5th-order Legendre-Taylor expansion of $x(z)/z$ around $z = 0$ and algebraic rationalization of $\sqrt{1 - 2\rho z + z^2} + z - \rho$ for $z < \rho$.
  - Exact $\beta = 0$ Bachelier normal SABR limit, including signed $F, K \le 0$, and Obloj/Hagan normal implied volatility for $\beta \in (0, 1]$.
  - Machine-precision forward-mode dual-number Jacobian (`Dual<4>`) with respect to $(\alpha, \beta, \rho, \nu)$, plus Hagan ATM cubic $\alpha$ solver.
- **Raw SVI & Static No-Arbitrage Validator** (`include/volsurf/svi.hpp`, `src/svi.cpp`)
  - Raw SVI total implied variance $w(k) = a + b(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2})$ with exact analytic derivatives $w'(k), w''(k)$, and parameter gradients.
  - Gatheral-Durrleman butterfly density condition $g(k) \ge 0$, variance positivity $w(k) > 0$, Lee asymptotic wing bound $b(1 + |\rho|) < 2$, and forward-moneyness calendar monotonicity $w(T_{i+1}, k) \ge w(T_i, k)$.
  - Supports both analytic SVI surfaces and arbitrary discrete `SurfaceGrid` diagnostics.
- **Global Arbitrage-Free SSVI** (`include/volsurf/ssvi.hpp`, `src/ssvi.cpp`)
  - Gatheral & Jacquier (2014) power-law SSVI surface $w(k, \theta_t)$ with mixing $\varphi(\theta) = \eta / (\theta^\gamma (1 + \theta)^{1-\gamma})$.
  - Enforces exact sufficient no-arbitrage bounds directly in the parameterization: non-decreasing ATM variances $0 < \theta_1 \le \dots \le \theta_M$ via cumulative increments, $\gamma \in (0, 0.5]$, and $\eta(1 + |\rho|) < 2$.
  - Analytic derivatives $w_k, w_{kk}, w_\theta$ and exact slice conversion to raw SVI.
- **Market Conventions, Delta Space & Weighted Calibration** (`include/volsurf/calibration.hpp`, `src/calibration/`)
  - Supports `Uniform`, `VegaWeighted`, `InverseSpreadWeighted`, and `BidAskCorridor` weighting schemes, plus Bid-Ask Hit Rate diagnostics.
  - Exact Black-76 delta inversion (`strike_from_delta`, `delta_from_strike`, `smile_strike_from_delta`) and desk summary metrics per tenor: **ATM Vol**, **25D Risk Reversal** $\text{RR}_{25} = \sigma_{25C} - \sigma_{25P}$, and **25D Butterfly** $\text{BF}_{25} = \frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$.
- **Analytical Black & Smile-Adjusted Greeks** (`include/volsurf/greeks.hpp`, `src/greeks.cpp`)
  - Analytical Black-76 Delta, Gamma, Vega, Vanna, and Volga.
  - Sticky-Strike Delta, Sticky-Delta (sticky-moneyness), Hagan SABR Delta, and **Bartlett (2006) Refined SABR Delta**:

    $$\Delta_{\text{Bartlett}} = \Delta_{\text{BS}} + \text{Vega}\left(\frac{\partial \sigma}{\partial F} + \frac{\partial \sigma}{\partial \alpha} \cdot \frac{\rho \nu}{(F + s)^\beta}\right)$$
- **Dupire Local Volatility & Crank-Nicolson Forward PDE Validator** (`include/volsurf/dupire.hpp`, `include/volsurf/pde_pricer.hpp`, `src/dupire.cpp`, `src/pde_pricer.cpp`)
  - Gatheral total-variance Dupire extraction $\sigma_{\text{loc}}^2(T, K) = \partial_T w|_k / g(T, k)$ using shape-preserving Fritsch-Carlson PCHIP time derivatives and natural cubic splines (or exact SVI/SSVI strike derivatives).
  - Breeden-Litzenberger risk-neutral density $p(T, K)$ moments and Black (1976) pricing / Newton-Brent implied volatility inversion.
  - Closed-loop **Crank-Nicolson Forward Dupire PDE solver** (with Thomas tridiagonal solver and Rannacher implicit startup damping) verifying that extracted local volatility surfaces re-price calibrated market quotes within tight basis-point tolerances (`validate_dupire_roundtrip`).
- **Dupire Local-Volatility Monte Carlo Exotic Pricer** (`include/volsurf/mc_pricer.hpp`, `src/mc_pricer.cpp`)
  - High-throughput C++20 engine with SplitMix64-seeded **`xoshiro256++`** substreams, Marsaglia polar normal sampling, an $O(1)$ pre-resampled uniform local-variance LUT (`LocalVolUniformLut`), lockstep antithetic path pairing, Chan parallel Welford variance reduction, and deterministic `std::jthread` worker batching (`num_threads`).
  - Uses Rao-Blackwellized Brownian-bridge continuous barrier monitoring and closed-form control variates (Reiner-Rubinstein barriers, Rubinstein forward-starts, discrete geometric Asians) to quantify **Skew Model Risk**, $V_{\text{Dupire}} - V_{\text{FlatBS}}$, with 95% confidence intervals (~`29.8×` faster than the initial single-threaded Box-Muller baseline).
- **Custom C++20 Optimizers & Zero-Alloc Solvers** (`include/volsurf/optimizer.hpp`, `src/optimizer.cpp`, `src/calibration/`)
  - Moré-scaled active-set projected **Levenberg-Marquardt** solver and active-set projected **Two-Loop L-BFGS-B** solver operating on `std::span` views with preallocated scratch workspaces.
- **Python Bindings & Modular Streamlit Architecture** (`python/bindings.cpp`, `python/volsurf_viz/`)
  - `volsurf_cpp` `pybind11` module exposing structs, parity bootstrapping, vectorized NumPy evaluation, zero-copy 2D NumPy views, Greeks, Dupire PDE validation, and multi-threaded Monte Carlo exotic pricing.
  - Typed `volsurf_viz` package split into `types.py`, `synthetic_data.py`, zero-Streamlit pure Plotly builders (`charts.py`), modular view renderers under `python/volsurf_viz/views/`, and a thin `@st.cache_data` entrypoint (`app.py`, <150 lines).

---

## Repository Layout

```text
vol-surface-cpp/
├── CMakeLists.txt
├── CMakePresets.json          # Cross-platform CMake configure/build/test presets (release, debug-asan)
├── .clang-format              # C++20 LLVM formatting style
├── .clang-tidy                # Quantitative C++20 static-analysis rules
├── pyproject.toml
├── README.md
├── .github/workflows/ci.yml
├── data/
│   └── spx_sample_chain.csv   # 6-tenor realistic SPX raw Call/Put bid-ask market chain (126 quotes)
├── include/volsurf/
│   ├── detail/                # Internal C++20 math (<numbers>), shared LocalVolUniformLut, & calibration helpers
│   ├── types.hpp              # OptionQuote, SmileSlice, SurfaceGrid, SabrParams, SviParams, SsviParams, WeightingScheme, CalibrationResult, ArbitrageReport
│   ├── market_data.hpp        # RawOptionQuote, ParityImpliedSlice, weighted Put-Call Parity regression & CSV loader
│   ├── sabr.hpp               # Hagan implied vol (general beta, ATM/near-ATM Taylor limit, normal beta=0 limit)
│   ├── svi.hpp                # Raw SVI total variance, analytic derivatives, butterfly & calendar arbitrage checks
│   ├── ssvi.hpp               # Global arbitrage-free power-law SSVI surface & exact derivatives
│   ├── dupire.hpp             # Dupire local volatility, risk-neutral density, delta-space conventions & desk summaries
│   ├── greeks.hpp             # Analytical Black-76 and Sticky-Strike / Sticky-Delta / Bartlett SABR Greeks
│   ├── pde_pricer.hpp         # Crank-Nicolson Dupire forward PDE solver & closed-loop round-trip validator
│   ├── mc_pricer.hpp          # Multi-threaded xoshiro256++ & LUT Dupire local-vol MC exotic pricer
│   ├── optimizer.hpp          # Custom C++20 Levenberg-Marquardt & bounded two-loop L-BFGS solvers
│   └── calibration.hpp        # Single-slice & multi-expiry weighted calibration pipelines (SABR, SVI, SSVI)
├── src/
│   ├── calibration/           # Modularized calibration pipelines (sabr, svi, ssvi, surface)
│   ├── market_data.cpp
│   ├── sabr.cpp
│   ├── svi.cpp
│   ├── ssvi.cpp
│   ├── dupire.cpp
│   ├── greeks.cpp
│   ├── pde_pricer.cpp
│   ├── mc_pricer.cpp
│   └── optimizer.cpp
├── python/
│   ├── bindings.cpp           # pybind11 module (`volsurf_cpp`) exposing structs, parity, solvers, Greeks, PDE, MC & NumPy views
│   ├── volsurf_cpp.pyi        # Complete PEP 561 type stubs for the C++ extension module
│   └── volsurf_viz/
│       ├── __init__.py
│       ├── py.typed           # PEP 561 marker for typed Python package
│       ├── types.py           # Typed dataclasses & configuration mappings
│       ├── synthetic_data.py  # Typed synthetic option chain generator & raw CSV Put-Call Parity loader
│       ├── charts.py          # Pure Plotly figure builders (zero Streamlit imports)
│       ├── views/             # Focused Streamlit view modules (smiles, surfaces, arbitrage, greeks, pde, parity, exotics)
│       └── app.py             # Thin Streamlit orchestration entrypoint (<150 lines) with @st.cache_data
├── tests/
│   ├── test_sabr_asymptotics.cpp
│   ├── test_svi_arbitrage.cpp
│   ├── test_ssvi.cpp
│   ├── test_greeks.cpp
│   ├── test_dupire_pde.cpp
│   ├── test_market_data.cpp
│   ├── test_mc_pricer.cpp
│   ├── test_optimizers.cpp
│   ├── test_dupire.cpp
│   ├── test_python_bindings.py
│   └── test_app_headless.py   # Headless parametrized UI & pure-chart pytest suite
└── benchmarks/
    └── bench_calibration.cpp
```

---

## Building & Testing

### 1. C++20 Release Build, Unit Tests & Benchmarks

```bash
cmake --preset release
cmake --build --preset release -j
ctest --preset release --output-on-failure
./build-release/bench_calibration
```

### 2. AddressSanitizer + UndefinedBehaviorSanitizer Build

```bash
cmake --preset debug-asan
cmake --build --preset debug-asan -j
ctest --preset debug-asan --output-on-failure
```

### 3. Python Package, `pytest`, and Streamlit Dashboard

```bash
python -m pip install --no-build-isolation ".[dev,viz]"
pytest tests -v
streamlit run python/volsurf_viz/app.py
```

---

## Python Quick Start

```python
import numpy as np
import volsurf_cpp
from volsurf_viz import load_raw_option_chain

# Bootstrap raw SPX Call/Put bid-ask CSV via C++ weighted Put-Call Parity regression
chain = load_raw_option_chain()

# Calibrate global arbitrage-free SSVI surface with inverse-spread weighting
cfg = volsurf_cpp.SsviCalibrationConfig()
cfg.weighting = volsurf_cpp.WeightingScheme.InverseSpreadWeighted
surface = volsurf_cpp.calibrate_ssvi_surface(chain.slices, cfg)

print(f"Arbitrage-free: {surface.arbitrage_free}, RMSE: {surface.total_rmse * 1e4:.2f} bps, "
      f"Bid-Ask Hit: {surface.bid_ask_hit_rate * 100:.1f}%")

# Extract Dupire local volatility, validate PDE round-trip, and price Down-and-Out Call via MC
strikes = np.linspace(float(chain.strikes[0]), float(chain.strikes[-1]), 45).tolist()
dupire = volsurf_cpp.extract_dupire_from_ssvi(surface.ssvi_params, strikes)
eval_strikes = np.linspace(float(chain.strikes[2]), float(chain.strikes[-3]), 15).tolist()
rt = volsurf_cpp.validate_dupire_roundtrip(surface, dupire, eval_strikes)
print(f"Dupire PDE round-trip RMSE: {rt.rmse_bps:.2f} bps ({rt.elapsed_ms:.2f} ms)")

spec = volsurf_cpp.ExoticOptionSpec()
spec.type = volsurf_cpp.ExoticPayoffType.DownAndOutCall
spec.spot = chain.spot
spec.strike = chain.spot
spec.barrier = 0.85 * chain.spot
spec.expiry = 1.0
spec.risk_free_rate = chain.risk_free_rate
spec.dividend_yield = chain.dividend_yield
mc = volsurf_cpp.price_exotic_mc(surface, dupire, spec)
print(f"Down-and-Out Call: Dupire={mc.dupire_price:.2f} ± {mc.dupire_std_error:.3f}, "
      f"Flat BS={mc.flat_bs_price:.2f}, Skew Adj={mc.skew_adjustment:+.2f}")
```

---

## Measured Benchmark Results (`Release`, Clang 22.1.8, x86_64)

| Benchmark | Throughput / Latency |
| --- | --- |
| SABR Hagan implied vol | 17.35 M evals/s (57.6 ns/eval) |
| SABR `Dual<4>` vol + Jacobian | 12.72 M evals/s (78.6 ns/eval) |
| SVI derivatives + butterfly $g(k)$ | 64.31 M evals/s (15.6 ns/eval) |
| Single-slice SABR calibration (21 strikes, LM) | 0.091 ms mean (0.113 ms p95) |
| Single-slice SABR calibration (21 strikes, L-BFGS-B) | 0.235 ms mean (0.259 ms p95) |
| Single-slice SVI calibration (21 strikes, LM) | 0.067 ms mean (0.090 ms p95) |
| Single-slice SVI calibration (21 strikes, L-BFGS-B) | 0.399 ms mean (0.432 ms p95) |
| 8×21 Clean SVI calibration + arbitrage check + Dupire | 0.634 ms mean (0.729 ms p95) |
| 8×21 Calendar-stress SVI repair + Dupire | 21.132 ms mean (22.152 ms p95) |
| 8×21 Global SSVI calibration + arbitrage check + Dupire | 0.978 ms mean (0.994 ms p95) |
| SABR Bartlett Greeks strip (21 strikes) | 0.008 ms mean (0.008 ms p95) |
| Crank-Nicolson Dupire PDE round-trip (8×15, 301×120 grid) | 1.941 ms mean (1.990 ms p95, avg RMSE 8.21 bps) |
| Put-Call Parity bootstrap (6×21 raw Call/Put chain) | 0.255 ms mean (0.298 ms p95) |
| Dupire MC Exotic (50,000 antithetic paths × 100 steps, `xoshiro256++` + LUT + `jthread`) | **19.958 ms mean** (21.243 ms p95; **29.8× speedup** vs. 594.2 ms baseline) |
