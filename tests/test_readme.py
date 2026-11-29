"""The README may only quote numbers that the pipeline produces.

Each check formats a value from reports/results.json the way the README writes
it and asserts that exact text appears. If the analysis changes, this test fails
until the README is updated, so prose can never drift from the code.
"""

import json

import pytest

from sentiment_quant import config

README = (config.PROJECT_ROOT / "README.md").read_text()


@pytest.fixture(scope="module")
def r():
    if not config.RESULTS_JSON.exists():
        pytest.skip("run `python -m sentiment_quant run` first")
    return json.loads(config.RESULTS_JSON.read_text())


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def expected_snippets(r):
    d, risk, bt = r["data"], r["risk"], r["backtest"]
    de = r["design_effect"]
    wr = r["win_rate"]
    closes = [wr[k]["win_rate_closes_only"] for k in wr]
    shares = list(r["close_share_by_regime"].values())
    ts = r["models"]["time_series"]
    is_, oos = bt["sharpe"]["in-sample 2018-22"], bt["sharpe"]["out-of-sample 2023-25"]
    deffs = [v["design_effect"] for v in de.values()]
    ratios = [v["se_ratio"] for v in de.values()]
    return [
        # data
        f"{d['n_fills']:,} fills", f"{d['n_accounts']} accounts", f"{d['n_coins']} coins",
        f"{d['n_trading_days_utc']} UTC days", f"**{d['n_trading_days_utc']} days**",
        f"{d['n_closing_fills']:,} trades",
        # 3.1
        f"**{pct(min(closes))[:-1]}–{pct(max(closes))}**",
        f"({pct(min(shares))} to {pct(max(shares))})",
        # 3.2
        f"**{min(ratios):.0f}–{max(ratios):.0f}× larger**",
        f"design effects of {min(deffs):.0f}–{max(deffs):.0f}",
        f"{de['Neutral']['n_trades']:,} Neutral-regime trades",
        f"about **{de['Neutral']['effective_n']:.0f} independent observations**",
        f"just {de['Extreme Fear']['n_days']} trading days",
        # 3.3
        f"p = {r['global_tests']['sentiment']['kruskal_p_asymptotic']:.4f}",
        f"**p = {r['global_tests']['sentiment']['circular_shift_p']:.2f}**",
        f"({pct(r['regime_persistence'])} of trading days",
        f"Two of ten pairwise" if len(r["pairwise_significant_holm"]) == 2 else "MISMATCH pairwise",
        # 3.4
        f"**${d['net_pnl_usd'] / 1e6:.2f}M**", f"fees were {pct(risk['fee_share_of_gross_pnl'], 1)} of gross",
        f"**{risk['book']['sharpe']:.2f} ± {risk['book']['sharpe_se']:.2f}**",
        f"{risk['n_traders_positive_sharpe']} of {risk['n_traders']} traders",
        f"hit rate of {pct(risk['book']['hit_rate'])}", f"payoff ratio of **{risk['book']['payoff_ratio']:.2f}**",
        f"**${risk['book']['cvar95']:,.0f}**", f"VaR of ${risk['book']['var95']:,.0f}",
        f"about {risk['book']['cvar95'] / risk['book']['var95']:.0f}×",
        f"skew is {risk['book']['skew']:.1f}", f"excess kurtosis {risk['book']['excess_kurtosis']:.0f}",
        # 3.5
        *[f"| {v['coef']:.1f} | {v['se_ols']:.1f} | {v['se_hac']:.1f} | {v['p_hac']:.2f} |" for v in ts.values()],
        f"(p = {r['models']['regime_dummies_joint_p']:.2f})",
        f"R² = **{100 * r['models']['out_of_sample']['r2_oos']:.1f}%**".replace("-", "−"),
        f"over {r['models']['out_of_sample']['n_forecasts']} days",
        f"+{r['models']['panel']['account FE | cluster account+date']['coef']:.0f} bps per 10 points, "
        f"p = {r['models']['panel']['account FE | cluster account+date']['p_cluster']:.3f}",
        # 3.6
        f"| Buy & hold | {is_['Buy & hold']:.2f} | **{oos['Buy & hold']:.2f}** |",
        f"| Contrarian: long in Fear | {is_['Contrarian: long in Fear']:.2f} | {oos['Contrarian: long in Fear']:.2f} |".replace("-", "−"),
        f"| Momentum: long in Greed | **{is_['Momentum: long in Greed']:.2f}** | {oos['Momentum: long in Greed']:.2f} |",
        f"| Long Fear / short Greed | {is_['Long Fear / short Greed']:.2f} | {oos['Long Fear / short Greed']:.2f} |".replace("-", "−"),
        f"picks k = {bt['threshold_best_k_in_sample']}",
        f"(−{abs(bt['threshold_best_k_oos_sharpe']):.2f})",
        f"**−{abs(bt['threshold_rank_corr_is_oos']):.2f}**",
        f"p = {bt['timing_test_p']['Momentum: long in Greed']['full_p']:.3f}",
        f"pay {bt['cost_bps']:.0f} bps",
    ]


def test_every_quoted_number_matches_results(r):
    missing = [s for s in expected_snippets(r) if s not in README]
    assert not missing, "README out of date with results.json:\n  " + "\n  ".join(missing)
