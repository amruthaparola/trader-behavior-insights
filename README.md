# Does Market Sentiment Drive Trader Performance?

**A dependence-aware statistical study of 211k crypto perpetual-futures trades against the Bitcoin Fear & Greed index, with a sentiment-signal backtest on BTC.**

`Python` · `pandas` · `statsmodels` · `scipy` · cluster bootstrap · permutation tests · HAC / clustered SEs · panel fixed effects · walk-forward evaluation · backtesting

---

## TL;DR

An earlier exploratory analysis of this data concluded that sentiment is *"a statistically significant trading signal"* (p < 10⁻⁶). Re-doing the analysis with the right sample, the right time alignment, and the right unit of inference overturns that:

| | Naive analysis | Corrected analysis |
|---|---|---|
| Win rate | ~40% (opening fills counted as non-wins) | **78–89%** on closing trades |
| Sample size behind "sentiment" | 104,730 trades treated as independent | **476 days**; design effects of **48–294** |
| Regime effect on daily PnL | p < 0.001 (i.i.d. shuffle) | **p = 0.47** (circular-shift null that keeps autocorrelation) |
| Does yesterday's sentiment predict today's PnL? | not tested | **No**: HAC p = 0.68, out-of-sample R² = **−1.5%** |
| BTC timing rule, 2023–25 held-out test | n/a | No rule beats buy & hold (Sharpe **1.78**); in-sample tuning picks the *worst* rule |

**Bottom line:** once dependence and look-ahead are handled, the Fear & Greed index neither explains nor predicts these traders' performance, and it does not time BTC robustly. The interesting result is *why* the naive analysis was fooled.

---

## 1. Question and data

**Question.** Does Bitcoin market sentiment (Fear ↔ Greed) affect, or predict, the profitability of active crypto traders, and can it be traded directly?

| Dataset | Coverage | Notes |
|---|---|---|
| Hyperliquid trade fills (`csv_files/historical_data.csv`) | 211,181 fills, 32 accounts, 245 coins, 476 UTC days (Apr 2023 – May 2025) | `Closed PnL` is realised PnL, reported only on fills that close a position |
| Bitcoin Fear & Greed index (`csv_files/fear_greed_index.csv`) | Daily, Feb 2018 – May 2025 | 0 (extreme fear) to 100 (extreme greed), five labelled regimes |
| BTC/USDT daily candles (`csv_files/btc_usd_daily.csv`) | 2,648 days, Feb 2018 – May 2025 | Binance public API, downloaded by `python -m sentiment_quant prices` |

## 2. Method

Each step fixes a specific weakness of the original exploratory notebook ([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb), kept with correction notes).

| Step | Module | What it does | Why it matters |
|---|---|---|---|
| Sample | [`data.py`](src/sentiment_quant/data.py) | Closing trades only; IST → UTC dates; same-day **and lagged** sentiment; account-day and market-day panels | Opening fills have PnL ≡ 0; the index is a UTC series; prediction needs information known *before* the day |
| Inference | [`stats_tests.py`](src/sentiment_quant/stats_tests.py) | Day-cluster bootstrap, design effects, Kruskal–Wallis, permutation and **circular-shift** tests, Holm-corrected pairwise tests, Cliff's δ | Trades within a day are dependent; returns are fat-tailed; regimes and PnL are both persistent series |
| Risk | [`metrics.py`](src/sentiment_quant/metrics.py) | Sharpe with standard error and Probabilistic Sharpe Ratio, Sortino, max drawdown, VaR / CVaR, payoff ratio, profit factor | Win rate alone says nothing about profitability; skew and fat tails make Sharpe uncertain |
| Prediction | [`models.py`](src/sentiment_quant/models.py) | Lagged-sentiment regressions with Newey–West SEs; panel with account fixed effects and two-way clustered SEs; expanding-window out-of-sample R² | In-sample association ≠ forecasting power |
| Trading | [`backtest.py`](src/sentiment_quant/backtest.py) | Sentiment rules on BTC with costs, 2018–22 in-sample / 2023–25 held-out split, threshold tuning, circular-shift timing test | The economic question: is there money in it after costs and without hindsight? |

All analysis runs from one command and is covered by 44 tests, including no-look-ahead checks and tests on simulated data with known answers.

## 3. Findings

### 3.1 Half the "losing" trades were trades that hadn't finished yet

About 50% of fills *open* a position and always report `Closed PnL = 0`. Counting them as non-wins put the win rate near 40%; on closing trades it is 78–89%. Because the share of opening fills varies by regime (45% to 53%), the naive regime ranking was partly an artefact of trade mix.

![Win rate correction](reports/figures/01_win_rate_correction.png)

### 3.2 105k trades carry the information of a few hundred

Sentiment is a daily variable and trades on the same day share the same market move, so they are far from independent. A day-cluster bootstrap gives standard errors **7–17× larger** than the textbook binomial formula (design effects of 48–294). The 17,977 Neutral-regime trades are worth about **61 independent observations**, and the Extreme Fear regime rests on just 14 trading days.

![Naive vs cluster confidence intervals](reports/figures/02_regime_ci_naive_vs_cluster.png)

### 3.3 With the right null hypothesis, the regime effect disappears

At one observation per day, Kruskal–Wallis gives p = 0.0003, and shuffling regime labels across days agrees. But sentiment regimes persist (73% of trading days share the previous day's label) and trader PnL drifts slowly, so two unrelated persistent series will often look associated. A **circular-shift test** rotates the sentiment series against PnL, preserving the autocorrelation of both while breaking their alignment. Under that null the observed statistic is unremarkable: **p = 0.47**. Two of ten pairwise contrasts survive Holm correction, but only under the i.i.d.-days assumption that this test rejects.

![Null distributions](reports/figures/03_null_distributions.png)

### 3.4 A Sharpe of 4.65 that you shouldn't believe

The combined book earned **$10.05M** net (fees were 2.4% of gross) with an annualised Sharpe of **4.65 ± 0.41**, and 28 of 32 traders have positive Sharpe. This is almost certainly overstated:

- **Realised-PnL accounting.** PnL is booked only when positions close, so open losing positions are invisible. A hit rate of 82% with a payoff ratio of **0.97** (and some accounts at 100% hit rate) is the signature of taking profits fast and letting losers run.
- **Fat tails.** On the worst 5% of days the average loss (CVaR95) is **$25,616**, about 55× the 5% VaR of $463; daily skew is 5.5 and excess kurtosis 44.
- **Selection.** The 32 accounts were chosen by the dataset's provider, not sampled at random.

A true Sharpe needs mark-to-market equity, which this data doesn't provide.

![Trader Sharpes](reports/figures/04_trader_sharpes.png)

### 3.5 Yesterday's sentiment does not predict today's PnL

| Model (daily, 475 obs) | Coef. (bps per 10 index pts) | OLS SE | Newey–West SE | p |
|---|---|---|---|---|
| Sentiment only | 4.3 | 6.7 | 10.6 | 0.68 |
| + lagged return | 2.9 | 6.5 | 8.5 | 0.73 |
| + time trend | 8.6 | 7.0 | 11.0 | 0.44 |
| + quarter fixed effects | 2.7 | 8.6 | 9.1 | 0.77 |

Regime dummies are jointly insignificant (p = 0.30). An expanding-window forecast does **worse than the historical mean** out of sample (R² = −1.5% over 285 days). In the account-day panel with account fixed effects there is a weak positive association (+66 bps per 10 points, p = 0.046 with two-way clustering), but it is one test among many, rests on 32 clusters, and does not carry over to the book level.

### 3.6 Sentiment rules don't beat buy & hold on BTC

Rules use **yesterday's** index (no look-ahead), pay 10 bps per unit of turnover, are designed on 2018–22 and evaluated once on 2023–25.

| Rule | Sharpe, in-sample 2018–22 | Sharpe, held-out 2023–25 |
|---|---|---|
| Buy & hold | 0.54 | **1.78** |
| Contrarian: long in Fear | −0.18 | 1.47 |
| Momentum: long in Greed | **1.32** | 0.84 |
| Long Fear / short Greed | −0.96 | 0.05 |

- The in-sample winner (momentum) falls below buy & hold out of sample; the in-sample loser (contrarian) does relatively well. Rankings flipping between periods is a sign of no stable relationship.
- Tuning the threshold *k* in "long when yesterday's index < k" on in-sample data picks k = 15, which has the **worst** out-of-sample Sharpe (−0.77). Across all *k*, the rank correlation between in-sample and out-of-sample Sharpe is **−0.66**.
- The only rule that beats random timing with the same exposure (momentum, full sample, p = 0.029) does not survive a correction for testing four rules, and fails out of sample.

![Threshold overfitting](reports/figures/05_threshold_overfit.png)

![Backtest equity curves](reports/figures/06_backtest_equity.png)

## 4. Limitations and next steps

- **No mark-to-market.** With position-level prices, rebuild daily equity per trader and recompute Sharpe and drawdowns properly.
- **32 hand-picked accounts.** Conclusions are about these traders, not traders in general.
- **One asset, ~7 years, one index.** A broader test would use cross-asset sentiment measures (funding rates, options skew, social volume) and more coins.
- **Short history for trader-level work.** Two years of trades with regimes clustered in time leaves little power to separate sentiment from time effects.

## 5. Reproduce

Requires Python 3.9+.

```bash
make setup     # venv + pinned dependencies + editable install
make all       # 44 tests, then regenerate every table, figure and results.json (~7 s)
```

Or step by step with the CLI:

```bash
python -m sentiment_quant data       # dataset summary and win-rate correction
python -m sentiment_quant stats      # dependence-aware hypothesis tests
python -m sentiment_quant risk       # risk metrics by regime and trader
python -m sentiment_quant models     # predictive regressions, out-of-sample R²
python -m sentiment_quant backtest   # BTC sentiment strategies
python -m sentiment_quant run        # everything -> reports/
```

Every number in this README is read from [`reports/results.json`](reports/results.json); full tables are in [`reports/tables/`](reports/tables/). All random procedures use a fixed seed, so reruns are byte-identical.

## 6. Repository layout

```text
├── src/sentiment_quant/     analysis package (data, stats_tests, metrics, models, backtest, figures, run_analysis)
├── tests/                   44 unit + integration tests
├── notebooks/01_eda.ipynb   original exploratory notebook, with correction notes
├── reports/                 results.json, tables/, figures/ (all generated)
├── csv_files/               raw data
├── outputs/                 figures from the original exploratory notebook
├── ds_report.pdf            original exploratory report
├── requirements.txt         pinned dependencies
└── Makefile                 setup / test / results
```

---

*Built as an upskilling project in the move from a PhD in mathematics to quantitative research: the emphasis is on getting the inference right, not on finding a signal.*
