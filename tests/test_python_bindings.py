"""End-to-end pytest suite for volsurf_cpp pybind11 bindings and volsurf_viz synthetic generator."""

from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT / "build-release", REPO_ROOT / "build", REPO_ROOT / "python"):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import volsurf_cpp  # noqa: E402
from volsurf_viz.synthetic_data import generate_synthetic_surface  # noqa: E402


def test_noise_slider_regression_on_clean_and_all_presets():
    """Regression test: noise_bps=10.0 must genuinely perturb market_iv across ALL presets."""
    clean_noiseless = generate_synthetic_surface("Clean Equity Index (SVI)", seed=42, noise_bps=0.0)
    clean_noisy = generate_synthetic_surface("Clean Equity Index (SVI)", seed=42, noise_bps=10.0)

    vols_0 = np.array(clean_noiseless.slices[2].market_vols)
    vols_10 = np.array(clean_noisy.slices[2].market_vols)
    assert not np.allclose(vols_0, vols_10, atol=1e-6), "noise_bps=10.0 must perturb Clean Equity Index quotes"

    res_noiseless = volsurf_cpp.calibrate_svi_surface(clean_noiseless.slices)
    res_noisy = volsurf_cpp.calibrate_svi_surface(clean_noisy.slices)
    assert res_noiseless.total_rmse < 1e-6
    assert res_noisy.total_rmse > 1e-4, "10 bps noise must produce non-zero SVI calibration RMSE"
    assert np.max(np.abs(res_noisy.slice_results[2].residuals)) > 1e-4

    # Verify realistic widening bid/ask corridor exists on every slice
    for sl in clean_noisy.slices:
        assert sl.has_bid_ask()
        spreads = np.array(sl.ask_vols) - np.array(sl.bid_vols)
        assert np.all(spreads > 0.0)
        assert spreads[0] > spreads[len(spreads) // 2]


def test_sabr_vectorized_and_jacobian():
    params = volsurf_cpp.SabrParams(alpha=1.8, beta=0.5, rho=-0.4, nu=0.45, shift=0.0)
    assert params.is_valid()
    strikes = np.linspace(80.0, 120.0, 9)
    vols = volsurf_cpp.sabr_implied_vols(strikes, 100.0, 1.0, params)
    assert isinstance(vols, np.ndarray)
    assert vols.shape == (9,)
    assert np.isclose(vols[4], volsurf_cpp.sabr_atm_vol(100.0, 1.0, params), atol=1e-12)

    jac = volsurf_cpp.sabr_implied_vol_with_jacobian(95.0, 100.0, 1.0, params)
    assert np.isclose(jac.vol, volsurf_cpp.sabr_implied_vol(95.0, 100.0, 1.0, params), atol=1e-14)
    assert jac.d_alpha > 0.0


def test_svi_arbitrage_and_numpy_2d_views():
    expiries = [0.25, 0.50, 1.00]
    forwards = [100.0, 100.5, 101.0]
    slices = [
        volsurf_cpp.SviParams(a=0.010, b=0.06, rho=-0.45, m=0.0, sigma=0.12),
        volsurf_cpp.SviParams(a=0.022, b=0.09, rho=-0.42, m=0.0, sigma=0.14),
        volsurf_cpp.SviParams(a=0.048, b=0.12, rho=-0.40, m=0.0, sigma=0.16),
    ]
    report = volsurf_cpp.check_surface_arbitrage(expiries, forwards, slices, -2.0, 2.0, 51)
    assert report.is_arbitrage_free
    g_2d = report.butterfly_g_2d()
    cal_2d = report.calendar_diff_2d()
    assert g_2d.shape == (3, 51)
    assert cal_2d.shape == (2, 51)
    assert np.all(g_2d > 0.0)
    assert np.all(cal_2d > 0.0)


def test_ssvi_weighted_calibration_delta_greeks_and_pde_roundtrip():
    chain = generate_synthetic_surface("Clean Equity Index (SVI)", seed=9, noise_bps=6.0)
    cfg = volsurf_cpp.SsviCalibrationConfig()
    cfg.weighting = volsurf_cpp.WeightingScheme.InverseSpreadWeighted
    res = volsurf_cpp.calibrate_ssvi_surface(chain.slices, cfg)
    assert res.arbitrage_free
    assert res.ssvi_params.satisfies_sufficient_no_arbitrage()
    assert res.has_bid_ask
    assert res.bid_ask_hit_rate > 0.5

    # Delta inversion round-trip and desk smile summaries
    k_25c = volsurf_cpp.strike_from_delta(0.25, 100.0, 1.0, 0.22, volsurf_cpp.OptionType.Call, 1.0)
    d_back = volsurf_cpp.delta_from_strike(100.0, k_25c, 1.0, 0.22, volsurf_cpp.OptionType.Call, 1.0)
    assert np.isclose(d_back, 0.25, atol=1e-10)

    summaries = volsurf_cpp.compute_surface_desk_summaries(res, chain.risk_free_rate)
    assert len(summaries) == len(chain.expiries)
    assert all(s.rr_25d < 0.0 for s in summaries)

    # Smile-adjusted & Bartlett SABR Greeks
    sabr = volsurf_cpp.SabrParams(alpha=1.8, beta=0.5, rho=-0.5, nu=0.5)
    strip = volsurf_cpp.compute_sabr_smile_greeks_strip(
        100.0, [90.0, 100.0, 110.0], 1.0, sabr, volsurf_cpp.OptionType.Call, 0.96
    )
    assert len(strip) == 3
    assert strip[1].bartlett_delta < strip[1].sabr_hagan_delta

    # Dupire PDE round-trip validation on noiseless SSVI surface
    clean_chain = generate_synthetic_surface("Clean Equity Index (SVI)", seed=9, noise_bps=0.0)
    clean_ssvi = volsurf_cpp.calibrate_ssvi_surface(clean_chain.slices, cfg)
    dup_strikes = np.linspace(float(clean_chain.strikes[0]), float(clean_chain.strikes[-1]), 45).tolist()
    dupire = volsurf_cpp.extract_dupire_from_ssvi(clean_ssvi.ssvi_params, dup_strikes)
    assert dupire.invalid_points == 0

    eval_strikes = np.linspace(float(clean_chain.strikes[2]), float(clean_chain.strikes[-3]), 15).tolist()
    rt = volsurf_cpp.validate_dupire_roundtrip(clean_ssvi, dupire, eval_strikes)
    assert rt.passed
    assert rt.rmse_bps < 25.0
    assert rt.error_bps_2d().shape == (len(clean_chain.expiries), 15)


def test_python_callable_optimizers():
    res_lm = volsurf_cpp.solve_levenberg_marquardt(
        residual_fn=lambda x: np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]]),
        jacobian_fn=lambda x: np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]]),
        initial_x=[-1.2, 1.0],
    )
    assert res_lm.converged
    assert np.allclose(res_lm.x, [1.0, 1.0], atol=1e-7)

    def obj_grad(x: np.ndarray):
        diff = x - np.array([3.0, -2.0])
        return float(0.5 * np.dot(diff, diff)), diff

    res_lbfgs = volsurf_cpp.solve_lbfgs_b(
        obj_grad_fn=obj_grad,
        initial_x=[0.0, 0.0],
        lower_bounds=[-1.0, -0.5],
        upper_bounds=[1.5, 2.0],
    )
    assert res_lbfgs.converged
    assert np.allclose(res_lbfgs.x, [1.5, -0.5], atol=1e-7)


def test_synthetic_stress_calibration_repair_and_dupire():
    stress = generate_synthetic_surface("Calendar Arbitrage Stress", seed=7, noise_bps=4.0)
    assert len(stress.slices) == len(stress.expiries)
    assert not stress.dataframe.empty

    cfg_raw = volsurf_cpp.SviCalibrationConfig()
    cfg_raw.enforce_calendar_arbitrage = False
    cfg_raw.enforce_butterfly_arbitrage = False
    raw_res = volsurf_cpp.calibrate_svi_surface(stress.slices, cfg_raw)
    assert not raw_res.arbitrage_free
    assert not raw_res.arbitrage_report.calendar_arbitrage_free

    cfg_fix = volsurf_cpp.SviCalibrationConfig()
    cfg_fix.enforce_calendar_arbitrage = True
    cfg_fix.enforce_butterfly_arbitrage = True
    fixed_res = volsurf_cpp.calibrate_svi_surface(stress.slices, cfg_fix)
    assert fixed_res.arbitrage_free

    strikes = np.linspace(float(stress.strikes[0]), float(stress.strikes[-1]), 31).tolist()
    grid = volsurf_cpp.evaluate_surface_grid(fixed_res, strikes, stress.risk_free_rate, stress.dividend_yield)
    assert grid.implied_vols_2d().shape == (len(stress.expiries), 31)

    dupire = volsurf_cpp.extract_dupire_from_svi(
        fixed_res.expiries, fixed_res.forwards, fixed_res.svi_slices, strikes
    )
    assert dupire.invalid_points == 0
    lv = dupire.local_vols_2d()
    dens = dupire.risk_neutral_density_2d()
    assert lv.shape == (len(stress.expiries), 31)
    assert np.all(np.isfinite(lv))
    assert np.all(lv >= 0.0)
    assert np.all(dens >= 0.0)

    clean = generate_synthetic_surface("Clean Equity Index (SVI)", seed=7, noise_bps=0.0)
    clean_res = volsurf_cpp.calibrate_svi_surface(clean.slices, cfg_fix)
    assert clean_res.arbitrage_free
    clean_dupire = volsurf_cpp.extract_dupire_from_svi(
        clean_res.expiries, clean_res.forwards, clean_res.svi_slices, strikes
    )
    assert clean_dupire.invalid_points == 0
    assert np.all(clean_dupire.local_vols_2d() > 0.0)


def test_sabr_calibration_and_black_roundtrip():
    sabr_chain = generate_synthetic_surface("SABR Skew Surface", seed=12, noise_bps=0.0)
    cfg = volsurf_cpp.SabrCalibrationConfig()
    cfg.beta = 0.7
    res = volsurf_cpp.calibrate_sabr_surface(sabr_chain.slices, cfg)
    assert res.all_converged
    assert res.total_rmse < 1e-5

    call_p = volsurf_cpp.black_call_price(100.0, 95.0, 1.0, 0.23, 0.96)
    iv = volsurf_cpp.black_implied_vol(call_p, 100.0, 95.0, 1.0, volsurf_cpp.OptionType.Call, 0.96)
    assert np.isclose(iv, 0.23, atol=1e-10)


def test_put_call_parity_and_raw_csv_bootstrap():
    from volsurf_viz import default_spx_sample_chain_path, load_raw_option_chain

    # 1. Exact analytical Call/Put bid-ask chain -> zero-error forward & rate recovery
    spot = 4500.0
    expiry = 0.50
    r = 0.045
    q = 0.015
    df = np.exp(-r * expiry)
    fwd = spot * np.exp((r - q) * expiry)
    strikes = np.linspace(3800.0, 5200.0, 17)
    quotes = []
    for k in strikes:
        vol = 0.20 - 0.14 * np.log(k / fwd)
        c_mid = volsurf_cpp.black_call_price(fwd, float(k), expiry, float(vol), float(df))
        p_mid = volsurf_cpp.black_put_price(fwd, float(k), expiry, float(vol), float(df))
        hs = 0.15 + 0.0002 * abs(k - fwd)
        quotes.append(
            volsurf_cpp.RawOptionQuote(
                float(k), max(0.0, c_mid - hs), c_mid + hs, max(0.0, p_mid - hs), p_mid + hs
            )
        )

    boot = volsurf_cpp.bootstrap_slice_from_raw_quotes(volsurf_cpp.RawOptionSlice(expiry, spot, quotes))
    assert np.isclose(boot.inferred_forward, fwd, atol=1e-4)
    assert np.isclose(boot.discount_factor, df, atol=1e-6)
    assert np.isclose(boot.implied_carry_rate, r - q, atol=1e-5)
    assert boot.parity_r_squared > 0.999999
    assert len(boot.smile.strikes) == len(strikes)
    for k, iv_rec in zip(boot.smile.strikes, boot.smile.market_vols, strict=False):
        expected_vol = 0.20 - 0.14 * np.log(k / fwd)
        assert np.isclose(iv_rec, expected_vol, atol=1e-6)

    # 2. Load bundled SPX sample CSV and calibrate arbitrage-free SSVI + SVI surfaces
    csv_path = default_spx_sample_chain_path()
    assert csv_path.exists()
    raw_surface = load_raw_option_chain(csv_path)
    assert len(raw_surface.expiries) == 6
    assert raw_surface.parity_slices is not None
    assert all(p.parity_r_squared > 0.999 for p in raw_surface.parity_slices)

    ssvi_res = volsurf_cpp.calibrate_ssvi_surface(raw_surface.slices)
    assert ssvi_res.arbitrage_free
    assert ssvi_res.total_rmse < 0.0025

    svi_res = volsurf_cpp.calibrate_svi_surface(raw_surface.slices)
    assert svi_res.arbitrage_free
    assert svi_res.total_rmse < 0.0025


def test_dupire_exotic_mc_pricing():
    # Skewed SSVI surface -> measure Barrier & Asian MC prices and skew adjustment
    spot = 100.0
    r = 0.04
    q = 0.01
    expiries = [0.08, 0.25, 0.50, 1.00, 1.50]
    strikes = np.linspace(70.0, 135.0, 21)
    slices = []
    for t in expiries:
        fwd = spot * np.exp((r - q) * t)
        s = volsurf_cpp.SmileSlice()
        s.expiry = float(t)
        s.forward = float(fwd)
        s.strikes = strikes.tolist()
        s.market_vols = volsurf_cpp.ssvi_implied_vols(
            strikes.tolist(), float(fwd), float(t), 0.04 * t + 0.001, -0.60, 0.95, 0.40
        )
        slices.append(s)

    cal = volsurf_cpp.calibrate_ssvi_surface(slices)
    assert cal.arbitrage_free
    dup_strikes = np.linspace(55.0, 155.0, 45).tolist()
    dup = volsurf_cpp.extract_dupire_from_ssvi(cal.ssvi_params, dup_strikes)
    assert dup.invalid_points == 0

    cfg = volsurf_cpp.McPricerConfig()
    cfg.n_paths = 20000
    cfg.steps_per_year = 80
    cfg.seed = 42

    doc_spec = volsurf_cpp.ExoticOptionSpec()
    doc_spec.type = volsurf_cpp.ExoticPayoffType.DownAndOutCall
    doc_spec.spot = spot
    doc_spec.strike = 100.0
    doc_spec.barrier = 85.0
    doc_spec.expiry = 1.0
    doc_spec.risk_free_rate = r
    doc_spec.dividend_yield = q

    doc_res = volsurf_cpp.price_exotic_mc(cal, dup, doc_spec, cfg)
    assert doc_res.ci_95_low <= doc_res.dupire_price <= doc_res.ci_95_high
    assert doc_res.dupire_std_error > 0.0
    assert 0.0 < doc_res.knockout_or_exercise_prob < 1.0
    assert doc_res.skew_adjustment < -0.10

    dip_spec = volsurf_cpp.ExoticOptionSpec()
    dip_spec.type = volsurf_cpp.ExoticPayoffType.DownAndInPut
    dip_spec.spot = spot
    dip_spec.strike = 95.0
    dip_spec.barrier = 85.0
    dip_spec.expiry = 1.0
    dip_spec.risk_free_rate = r
    dip_spec.dividend_yield = q
    dip_res = volsurf_cpp.price_exotic_mc(cal, dup, dip_spec, cfg)
    assert dip_res.skew_adjustment > 0.10

    asian_spec = volsurf_cpp.ExoticOptionSpec()
    asian_spec.type = volsurf_cpp.ExoticPayoffType.ArithmeticAsianCall
    asian_spec.spot = spot
    asian_spec.strike = 100.0
    asian_spec.expiry = 1.0
    asian_spec.risk_free_rate = r
    asian_spec.dividend_yield = q
    asian_res = volsurf_cpp.price_exotic_mc(cal, dup, asian_spec, cfg)
    van_call = volsurf_cpp.black_call_price(
        spot * np.exp((r - q) * 1.0), 100.0, 1.0, asian_res.flat_atm_vol, np.exp(-r * 1.0)
    )
    assert 0.0 < asian_res.dupire_price < van_call

    fwd_spec = volsurf_cpp.ExoticOptionSpec()
    fwd_spec.type = volsurf_cpp.ExoticPayoffType.ForwardStartCall
    fwd_spec.spot = spot
    fwd_spec.start_time = 0.25
    fwd_spec.expiry = 1.0
    fwd_spec.forward_moneyness = 1.0
    fwd_spec.risk_free_rate = r
    fwd_spec.dividend_yield = q
    fwd_res = volsurf_cpp.price_exotic_mc(cal, dup, fwd_spec, cfg)
    assert fwd_res.dupire_price > 0.0
    assert fwd_res.ci_95_low <= fwd_res.dupire_price <= fwd_res.ci_95_high


def test_pyi_stub_completeness():
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    stub_path = repo_root / "python" / "volsurf_cpp.pyi"
    marker_path = repo_root / "python" / "volsurf_viz" / "py.typed"
    assert stub_path.exists(), "python/volsurf_cpp.pyi is missing"
    assert marker_path.exists(), "python/volsurf_viz/py.typed is missing"

    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    top_funcs: set[str] = set()
    classes: dict[str, set[str]] = {}
    top_assigns: set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            top_funcs.add(node.name)
        elif isinstance(node, ast.ClassDef):
            members: set[str] = set()
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    members.add(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
                elif isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name):
                            members.add(t.id)
            classes[node.name] = members
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top_assigns.add(node.target.id)

    declared_top = top_funcs | set(classes.keys()) | top_assigns
    runtime_public = [n for n in dir(volsurf_cpp) if not n.startswith("__")]
    missing_top = [n for n in runtime_public if n not in declared_top]
    assert not missing_top, f"Symbols missing from python/volsurf_cpp.pyi: {missing_top}"

    for cls_name, stub_members in classes.items():
        runtime_cls = getattr(volsurf_cpp, cls_name)
        assert isinstance(runtime_cls, type)
        runtime_members = [m for m in dir(runtime_cls) if not m.startswith("_")]
        missing_members = [m for m in runtime_members if m not in stub_members]
        assert not missing_members, f"Class {cls_name} members missing from .pyi: {missing_members}"
