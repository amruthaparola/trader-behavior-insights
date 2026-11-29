"""One command that regenerates every number, table and figure in the report.

    python -m sentiment_quant run

Outputs
    reports/results.json      headline numbers (the README quotes only these)
    reports/tables/*.csv      full tables behind each section
    reports/figures/*.png     figures 01-06

Every random step uses config.RANDOM_SEED, so two runs give identical outputs.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import backtest as bt
from . import config, data, figures
from . import metrics as mt
from . import models as md
from . import stats_tests as st

TABLES_DIR = config.REPORTS_DIR / "tables"


def to_jsonable(obj):
    """Recursively convert numpy / pandas scalars and NaN/inf into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return None if not np.isfinite(x) else round(x, 6)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def _save_table(df: pd.DataFrame, name: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES_DIR / f"{name}.csv")


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:5.1f}s] {msg}")


def run() -> dict:
    t0 = time.time()
    ds = data.load_dataset()
    t = ds.trades
    _log("data loaded", t0)
    results: dict = {
        "data": {
            "n_fills": len(t),
            "n_closing_fills": len(ds.closes),
            "n_accounts": t["account"].nunique(),
            "n_coins": t["coin"].nunique(),
            "n_trading_days_utc": t["date"].nunique(),
            "first_day": t["date"].min(),
            "last_day": t["date"].max(),
            "n_account_days": len(ds.account_day),
            "gross_pnl_usd": t["closed_pnl"].sum(),
            "fees_usd": t["fee"].sum(),
            "net_pnl_usd": t["net_pnl"].sum(),
        }
    }

    # ---- Step 2: sample correction -------------------------------------------------
    wr = data.win_rate_comparison(t)
    _save_table(wr, "win_rate_correction")
    results["win_rate"] = wr[["win_rate_all_fills", "win_rate_closes_only"]].to_dict("index")
    results["close_share_by_regime"] = (wr["n_closes"] / wr["n_fills"]).to_dict()
    md_sorted = ds.market_day.sort_values("date")["sentiment"].astype(str)
    results["regime_persistence"] = float((md_sorted == md_sorted.shift()).iloc[1:].mean())
    figures.win_rate_correction(wr)

    # ---- Step 3: inference -----------------------------------------------------------
    results["naive_trade_level_tests"] = st.naive_trade_level_tests(ds.closes)
    design = st.design_effect_table(ds.closes)
    boot = st.regime_bootstrap_table(ds.closes)
    _save_table(design, "design_effect")
    _save_table(boot, "regime_bootstrap_ci")
    results["design_effect"] = design[["n_trades", "n_days", "se_ratio", "design_effect", "effective_n"]].to_dict("index")
    results["regime_bootstrap_ci"] = boot.to_dict("index")
    figures.regime_ci(design, boot)

    results["global_tests"] = {
        label: st.global_tests(ds.market_day, label_col=label) for label in ("sentiment", "sentiment_lag1")
    }
    m = ds.market_day.sort_values("date")
    y, codes = m["ret_on_volume"].to_numpy(), m["sentiment"].cat.codes.to_numpy()
    figures.null_distributions(
        st.permutation_pvalue(y, codes, return_null=True), st.circular_shift_pvalue(y, codes, return_null=True)
    )
    pw = st.pairwise_regime_tests(ds.market_day)
    _save_table(pw, "pairwise_regime_tests")
    results["pairwise_significant_holm"] = pw.index[pw["significant_5pct_holm"]].tolist()
    _log("step 3 inference done", t0)

    # ---- Step 4: risk ------------------------------------------------------------------
    reg = mt.regime_risk_table(ds.account_day, ds.closes, ds.sentiment)
    board = mt.trader_leaderboard(ds.account_day, ds.closes)
    fees = mt.fee_impact(ds.account_day)
    _save_table(reg, "regime_risk")
    _save_table(board, "trader_leaderboard")
    _save_table(fees, "fee_impact")
    book = reg.loc["All days"]
    results["risk"] = {
        "book": book[["sharpe", "sharpe_se", "sortino", "max_drawdown", "var95", "cvar95", "skew",
                      "excess_kurtosis", "hit_rate", "payoff_ratio", "profit_factor"]].to_dict(),
        "sharpe_by_regime": reg["sharpe"].drop("All days").to_dict(),
        "fee_share_of_gross_pnl": results["data"]["fees_usd"] / results["data"]["gross_pnl_usd"],
        "n_traders_positive_sharpe": int((board["sharpe"] > 0).sum()),
        "n_traders": len(board),
    }
    figures.trader_sharpes(board)
    _log("step 4 risk done", t0)

    # ---- Step 5: predictive models -------------------------------------------------------
    ts = md.time_series_models(ds.market_day)
    regd = md.regime_dummy_model(ds.market_day)
    panel = md.panel_models(ds.account_day)
    change = md.change_direction_model(ds.market_day)
    oos = md.out_of_sample_r2(ds.market_day)
    for df, name in ((ts, "ts_models"), (regd, "regime_dummy_model"), (panel, "panel_models"),
                     (change, "change_direction_model"), (md.transition_table(ds.market_day), "transitions")):
        _save_table(df, name)
    results["models"] = {
        "time_series": ts[["coef", "se_ols", "se_hac", "p_hac"]].to_dict("index"),
        "regime_dummies_joint_p": regd.attrs["joint_p"],
        "panel": panel[["coef", "se_cluster", "p_cluster"]].to_dict("index"),
        "change_direction": change.to_dict("index"),
        "out_of_sample": oos,
    }
    _log("step 5 models done", t0)

    # ---- Step 6: backtest ----------------------------------------------------------------
    frame = bt.load_frame()
    rules = bt.evaluate_rules(frame)
    costs = bt.cost_sensitivity(frame)
    search = bt.threshold_search(frame)
    _save_table(rules, "backtest_rules")
    _save_table(costs, "backtest_cost_sensitivity")
    _save_table(search, "backtest_threshold_search")
    oos_mask = (frame["date"] >= bt.TEST_START).to_numpy()
    timing = {}
    for name, rule in bt.RULES.items():
        if name == "Buy & hold":
            continue
        pos = rule(frame)
        timing[name] = {
            "full_p": bt.timing_test(pos, frame["ret"])["p"],
            "oos_p": bt.timing_test(pos[oos_mask], frame.loc[oos_mask, "ret"])["p"],
        }
    best_k = search.attrs["best_k_in_sample"]
    results["backtest"] = {
        "period": [frame["date"].min(), frame["date"].max()],
        "test_start": bt.TEST_START,
        "cost_bps": bt.COST_BPS,
        "sharpe": {
            period: rules.loc[period, "sharpe"].to_dict() for period in rules.index.get_level_values(0).unique()
        },
        "max_dd": {
            period: rules.loc[period, "max_dd"].to_dict() for period in rules.index.get_level_values(0).unique()
        },
        "threshold_best_k_in_sample": best_k,
        "threshold_best_k_oos_sharpe": search.loc[best_k, "oos_sharpe"],
        "threshold_rank_corr_is_oos": search.attrs["rank_corr_is_oos"],
        "timing_test_p": timing,
    }
    figures.threshold_overfit(search)
    bt.plot_equity(frame)
    _log("step 6 backtest done", t0)

    results = to_jsonable(results)
    config.RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n")
    _log(f"wrote {config.RESULTS_JSON.relative_to(config.PROJECT_ROOT)}, "
         f"{len(list(TABLES_DIR.glob('*.csv')))} tables, "
         f"{len(list(config.FIGURES_DIR.glob('*.png')))} figures", t0)
    return results
