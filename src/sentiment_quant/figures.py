"""Report figures. One function per figure; each returns the saved path.

Style: recessive grid/axes, thin marks, direct labels, the reference categorical
palette in fixed order (blue first), and muted grey for baselines / naive values.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, BASE = "#2b2b28", "#6b6a63", "#e4e3dd", "#a9a8a1"


def _style(ax, title: str | None = None, subtitle: str | None = None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9)


def _save(fig, name: str):
    path = config.FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def win_rate_correction(table: pd.DataFrame):
    """Grouped bars: notebook win rate (all fills) vs closing trades only."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(table))
    w = 0.38
    naive = 100 * table["win_rate_all_fills"]
    fixed = 100 * table["win_rate_closes_only"]
    ax.bar(x - w / 2 - 0.01, naive, w, color=BASE, label="All fills (original notebook)")
    ax.bar(x + w / 2 + 0.01, fixed, w, color=BLUE, label="Closing trades only (corrected)")
    for xi, v in zip(x, fixed):
        ax.text(xi + w / 2, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=9)
    for xi, v in zip(x, naive):
        ax.text(xi - w / 2, v + 1.5, f"{v:.0f}%", ha="center", color=MUTED, fontsize=9)
    ax.set_xticks(x, table.index)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win rate (%)", color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2)
    _style(ax, "Opening fills (PnL always 0) halved the reported win rate",
           "Win rate by same-day sentiment regime; ~50% of fills open a position and cannot win yet")
    ax.set_ylim(0, 110)
    return _save(fig, "01_win_rate_correction.png")


def regime_ci(design: pd.DataFrame, boot: pd.DataFrame):
    """Win rate per regime with a naive (iid) 95% CI vs a day-cluster bootstrap CI."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(boot))
    est = 100 * boot["win_rate"]
    iid = 100 * 1.96 * design["se_iid"]
    lo = 100 * boot["win_rate_ci_low"]
    hi = 100 * boot["win_rate_ci_high"]
    ax.errorbar(x - 0.12, est, yerr=iid, fmt="o", color=BASE, ms=6, capsize=0, lw=2, label="i.i.d. trades 95% CI")
    ax.errorbar(x + 0.12, est, yerr=[est - lo, hi - est], fmt="o", color=BLUE, ms=6, capsize=0, lw=2,
                label="Day-cluster bootstrap 95% CI")
    for xi, (_, r) in zip(x, design.iterrows()):
        ax.text(xi + 0.2, 100 * boot["win_rate_ci_low"].iloc[xi] - 1.2,
                f"{r['n_days']:.0f} days\n≈{r['effective_n']:.0f} eff. trades", color=MUTED, fontsize=8, va="top")
    ax.set_xticks(x, boot.index)
    ax.set_ylabel("Win rate of closing trades (%)", color=MUTED)
    ax.set_ylim(60, 100)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    _style(ax, "Treating 105k trades as independent hides most of the uncertainty",
           "Trades on the same day move together: cluster CIs are 7–17× wider than i.i.d. ones")
    return _save(fig, "02_regime_ci_naive_vs_cluster.png")


def null_distributions(perm: dict, circ: dict):
    """Kruskal-Wallis H: observed vs i.i.d. permutation null vs circular-shift null."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, res, name, color in (
        (axes[0], perm, "Shuffle labels across days (i.i.d.)", BASE),
        (axes[1], circ, "Rotate the sentiment series (keeps autocorrelation)", BLUE),
    ):
        bins = np.linspace(0, max(res["null"].max(), res["H"]) * 1.05, 40)
        ax.hist(res["null"], bins=bins, color=color, edgecolor="white", linewidth=0.6)
        ax.axvline(res["H"], color=ORANGE, lw=2)
        p_txt = "p < 0.001" if res["p"] < 0.001 else f"p = {res['p']:.3f}"
        ax.text(res["H"], ax.get_ylim()[1] * 0.92, f"  observed H = {res['H']:.1f}  \n  {p_txt}  ",
                color=INK, fontsize=9, va="top", ha="left" if res["H"] < bins[-1] * 0.7 else "right")
        ax.set_xlabel("Kruskal–Wallis H under the null", color=MUTED)
        _style(ax, name)
    axes[0].set_ylabel("Count", color=MUTED)
    fig.suptitle("With the right null, the regime effect on daily PnL is unremarkable (p ≈ 0.47)",
                 x=0.06, ha="left", color=INK, fontsize=12, y=1.04)
    return _save(fig, "03_null_distributions.png")


def trader_sharpes(board: pd.DataFrame):
    """Per-trader Sharpe with ±1.96 SE, sorted. Realised-PnL caveat in the subtitle."""
    b = board.sort_values("sharpe")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = np.arange(len(b))
    ax.errorbar(b["sharpe"], y, xerr=1.96 * b["sharpe_se"], fmt="o", color=BLUE, ms=4, lw=1.4, capsize=0)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, b.index, fontsize=8)
    ax.set_xlabel("Annualised Sharpe of daily net PnL (±1.96 SE)", color=MUTED)
    _style(ax, "28 of 32 traders show positive Sharpe on realised PnL",
           "Realised PnL hides open losing positions, so these Sharpes are upper bounds")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    return _save(fig, "04_trader_sharpes.png")


def threshold_overfit(search: pd.DataFrame):
    """In-sample vs out-of-sample Sharpe for each threshold k."""
    s = search.dropna()
    best = search.attrs["best_k_in_sample"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(s["is_sharpe"], s["oos_sharpe"], s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    b = s.loc[best]
    ax.scatter([b["is_sharpe"]], [b["oos_sharpe"]], s=110, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=4)
    for k, r in s.iterrows():
        ax.annotate(f"k={k}", (r["is_sharpe"], r["oos_sharpe"]), xytext=(6, 4), textcoords="offset points",
                    fontsize=8, color=INK if k == best else MUTED)
    ax.annotate("picked in-sample", (b["is_sharpe"], b["oos_sharpe"]), xytext=(10, -16),
                textcoords="offset points", fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("In-sample Sharpe (2018–22)", color=MUTED)
    ax.set_ylabel("Out-of-sample Sharpe (2023–25)", color=MUTED)
    _style(ax, "Tuning the threshold on the past picked the worst future rule",
           f"Rule: long BTC when yesterday's index < k. Rank corr(IS, OOS) = {search.attrs['rank_corr_is_oos']:.2f}")
    ax.grid(axis="x", color=GRID, lw=0.8)
    return _save(fig, "05_threshold_overfit.png")
