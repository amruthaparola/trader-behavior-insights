"""Integration tests: the one-command pipeline runs, is deterministic, and is JSON-clean."""

import json

import numpy as np
import pytest

from sentiment_quant import config, run_analysis, stats_tests


def test_to_jsonable_handles_numpy_and_nonfinite():
    out = run_analysis.to_jsonable({"a": np.float64(1.23456789), "b": np.int64(3), "c": np.inf, "d": [np.nan]})
    assert out == {"a": 1.234568, "b": 3, "c": None, "d": [None]}
    json.dumps(out)  # must not raise


def test_bootstrap_is_reproducible_with_fixed_seed():
    num, den = np.arange(1, 50, dtype=float), np.full(49, 10.0)
    a = stats_tests.cluster_bootstrap_ratio(num, den, n_boot=500)
    b = stats_tests.cluster_bootstrap_ratio(num, den, n_boot=500)
    assert a == b


@pytest.fixture(scope="module")
def results():
    return run_analysis.run()


def test_pipeline_writes_all_outputs(results):
    saved = json.loads(config.RESULTS_JSON.read_text())
    assert saved == results
    expected = {"data", "win_rate", "naive_trade_level_tests", "design_effect", "regime_bootstrap_ci",
                "global_tests", "pairwise_significant_holm", "risk", "models", "backtest"}
    assert expected <= set(saved)
    assert len(list(config.FIGURES_DIR.glob("0*.png"))) == 6


def test_headline_numbers_are_internally_consistent(results):
    d = results["data"]
    assert d["net_pnl_usd"] == pytest.approx(d["gross_pnl_usd"] - d["fees_usd"], abs=1)
    assert results["risk"]["n_traders"] == d["n_accounts"]
    for regime, wr in results["win_rate"].items():
        assert wr["win_rate_closes_only"] > wr["win_rate_all_fills"], regime
