"""Headless pytest verification for the modularized Streamlit dashboard & pure charts."""

from __future__ import annotations

import contextlib
import importlib
import math
import pathlib
import sys
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "python", REPO_ROOT / "build-release"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

APP_PATH = REPO_ROOT / "python" / "volsurf_viz" / "app.py"


class _FakeUploadedFile:
    def __init__(self, path: pathlib.Path) -> None:
        self.name = path.name
        self._bytes = path.read_bytes()

    def getvalue(self) -> bytes:
        return self._bytes


class _DummyColumn:
    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    def __enter__(self) -> _DummyColumn:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state["st"], name)


def _check_no_nan(obj: Any, where: str) -> None:
    if isinstance(obj, pd.DataFrame):
        num = obj.select_dtypes(include=[np.number])
        if not num.empty:
            arr = num.to_numpy(dtype=np.float64)
            assert np.all(np.isfinite(arr)), f"Non-finite DataFrame value at {where}"
        return
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.number):
            assert np.all(np.isfinite(obj)), f"Non-finite ndarray value at {where}"
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_no_nan(v, f"{where}[{i}]")
        return
    if isinstance(obj, (int, float, np.floating)):
        assert not (math.isnan(float(obj)) or math.isinf(float(obj))), f"Non-finite scalar at {where}: {obj}"


def _assert_slider_bounds(label: str, min_value: Any, max_value: Any, val: Any) -> Any:
    if min_value is not None and max_value is not None:
        assert min_value <= max_value, f"Bad slider bounds for {label}: {min_value} > {max_value}"
        assert min_value <= val <= max_value, f"Slider value {val} outside [{min_value}, {max_value}] for {label}"
    return val


def _run_app_case(overrides: dict[str, Any]) -> dict[str, Any]:
    state: dict[str, Any] = {
        "metrics": [],
        "charts": [],
        "dataframes": [],
        "tabs": [],
        "infos": [],
        "errors": [],
    }
    st = types.ModuleType("streamlit")
    state["st"] = st

    @contextlib.contextmanager
    def _noop_ctx():
        yield

    def _cache_data(*args: Any, **kwargs: Any):
        def _decorator(fn: Any) -> Any:
            return fn
        if args and callable(args[0]) and not kwargs:
            return args[0]
        return _decorator

    st.cache_data = _cache_data
    st.sidebar = _noop_ctx()
    st.set_page_config = lambda **kw: None
    st.title = lambda *a, **kw: None
    st.caption = lambda *a, **kw: None
    st.header = lambda *a, **kw: None
    st.subheader = lambda *a, **kw: None
    st.divider = lambda: None
    st.markdown = lambda *a, **kw: None
    st.write = lambda *a, **kw: None
    st.info = lambda msg, *a, **kw: state["infos"].append(str(msg))
    st.warning = lambda *a, **kw: None
    st.success = lambda *a, **kw: None
    st.error = lambda msg, *a, **kw: state["errors"].append(str(msg))

    def _metric(label: str, value: Any, delta: Any = None, **kw: Any) -> None:
        assert "..." not in str(label) and "..." not in str(value), f"Ellipsis in metric: {label}={value}"
        state["metrics"].append((label, value, delta))

    st.metric = _metric
    st.columns = lambda spec, **kw: [_DummyColumn(state) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def _tabs(names: list[str]) -> list[_DummyColumn]:
        state["tabs"] = list(names)
        return [_DummyColumn(state) for _ in names]

    st.tabs = _tabs
    st.selectbox = lambda label, options, index=0, **kw: overrides.get(label, options[index])
    st.radio = lambda label, options, index=0, **kw: overrides.get(label, options[index])
    st.slider = lambda label, min_value=None, max_value=None, value=None, **kw: _assert_slider_bounds(
        label, min_value, max_value, overrides.get(label, value)
    )
    st.number_input = lambda label, min_value=None, max_value=None, value=None, **kw: overrides.get(label, value)
    st.checkbox = lambda label, value=False, **kw: overrides.get(label, value)
    st.file_uploader = lambda label, **kw: overrides.get(label, None)

    def _dataframe(df: pd.DataFrame, **kw: Any) -> None:
        _check_no_nan(df, f"dataframe({len(state['dataframes'])})")
        state["dataframes"].append(df)

    def _plotly_chart(fig: Any, **kw: Any) -> None:
        for ti, tr in enumerate(fig.data):
            for attr in ("x", "y", "z"):
                val = getattr(tr, attr, None)
                if val is not None:
                    _check_no_nan(val, f"chart({len(state['charts'])}).trace({ti}).{attr}")
        state["charts"].append(fig)

    st.dataframe = _dataframe
    st.plotly_chart = _plotly_chart

    old_st = sys.modules.get("streamlit")

    def _purge_viz_submodules() -> None:
        for mod_name in list(sys.modules):
            if mod_name == "volsurf_viz.app" or mod_name.startswith("volsurf_viz.views"):
                sys.modules.pop(mod_name, None)
        pkg = sys.modules.get("volsurf_viz")
        if pkg is not None:
            for attr in ("app", "views"):
                if hasattr(pkg, attr):
                    delattr(pkg, attr)

    _purge_viz_submodules()
    sys.modules["streamlit"] = st
    try:
        app_mod = importlib.import_module("volsurf_viz.app")
        app_mod.main()
    finally:
        _purge_viz_submodules()
        if old_st is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = old_st

    assert not state["errors"], f"Unexpected st.error: {state['errors']}"
    assert state["tabs"] == [
        "Smiles",
        "3D Surfaces",
        "Arbitrage",
        "Greeks & Risk",
        "PDE Round-Trip",
        "Parity & Raw Chain",
        "Exotic MC Pricer",
    ]
    assert len(state["charts"]) >= 8
    assert len(state["dataframes"]) >= 2
    return state


def test_app_orchestrator_concise_and_charts_pure() -> None:
    app_lines = APP_PATH.read_text(encoding="utf-8").splitlines()
    assert len(app_lines) < 150, f"Expected app.py < 150 lines, found {len(app_lines)}"

    # charts module must import cleanly with zero Streamlit dependency
    old_st = sys.modules.pop("streamlit", None)
    try:
        charts = importlib.import_module("volsurf_viz.charts")
        assert callable(charts.build_smile_figure)
        assert callable(charts.build_exotic_mc_profile_figure)
    finally:
        if old_st is not None:
            sys.modules["streamlit"] = old_st


_SAMPLE_CSV = REPO_ROOT / "data" / "spx_sample_chain.csv"


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        (
            "real_spx_ssvi_doc",
            {
                "Option Chain Preset": "Real SPX Sample Chain (CSV)",
                "Parametric Model": "SSVI (Global Arbitrage-Free)",
                "Weighting Scheme": "Inverse Bid-Ask Spread",
                "Exotic Payoff": "Down-and-Out Call",
            },
        ),
        (
            "uploaded_csv_svi_uop",
            {
                "Upload Raw Option Chain CSV": _FakeUploadedFile(_SAMPLE_CSV),
                "Parametric Model": "SVI",
                "Weighting Scheme": "Vega",
                "Exotic Payoff": "Up-and-Out Put",
            },
        ),
        (
            "clean_svi_fwdstart",
            {
                "Option Chain Preset": "Clean Equity Index (SVI)",
                "Parametric Model": "SVI",
                "Weighting Scheme": "Uniform",
                "Exotic Payoff": "Forward-Start Call",
            },
        ),
        (
            "cal_stress_svi_asian",
            {
                "Option Chain Preset": "Calendar Arbitrage Stress",
                "Parametric Model": "SVI",
                "Weighting Scheme": "Bid-Ask Corridor",
                "Exotic Payoff": "Arithmetic Asian Call",
            },
        ),
        (
            "bfly_stress_ssvi_dip",
            {
                "Option Chain Preset": "Butterfly Arbitrage Stress",
                "Parametric Model": "SSVI (Global Arbitrage-Free)",
                "Exotic Payoff": "Down-and-In Put",
            },
        ),
        (
            "noisy_sabr_uic",
            {
                "Option Chain Preset": "Noisy Market Quotes",
                "Parametric Model": "SABR",
                "Exotic Payoff": "Up-and-In Call",
            },
        ),
        (
            "sabr_skew_asian_put",
            {
                "Option Chain Preset": "SABR Skew Surface",
                "Parametric Model": "SABR",
                "Exotic Payoff": "Arithmetic Asian Put",
            },
        ),
    ],
)
def test_app_headless_all_presets_and_tabs(label: str, overrides: dict[str, Any]) -> None:
    _ = label
    res = _run_app_case(overrides)
    assert len(res["metrics"]) >= 14
