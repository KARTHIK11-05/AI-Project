# Feature influence study (D91)

Which features go with later price moves, and by how much. Isolated research for the owner's final-training design (D50): it trains nothing the live system or the model registry uses. Every figure below is an association measured on past data, not proof that a feature causes a move, and not a live track record (D80).

- Prices: the frozen research lake (D81), as of 2026-11-25, digest `728cb3593c96fc9b`.
- Period: 2012-01-06 to 2024-12-24 (sample dates); no feature or forward return uses a day after 2024-12-31, so the holdout from 2025-01-01 stays untouched (rule 8).
- Rows: 19,200 (one per stock every 5 trading days, after a year of history).
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`. No event table is used.
- Survivorship: the universe holds only companies listed today; companies delisted since 2011 are missing, so results are optimistic, most of all for small caps.

Two questions are kept apart, because every stock shares the market's move: **picking** (on a given date, which stocks do better than the others) and **timing** (when a given stock does better than usual). Features that are the same for every stock on a date (NIFTY's own return, volatility and trend) cannot help picking by construction; they are measured for timing only.

## Stocks

258 NSE stocks had clean prices from the first trading day of 2011 to 2024-12-31 and passed funnel stage 1 in 2011 (median 20-day traded value at least Rs 1 crore, volume at least 50,000, price at least Rs 10). They were split into thirds by 2011 median daily traded value, and 10 drawn from each at random (seed 42). Only what was known in 2011 decided, so later winners are not favoured.

| Tier | Ticker | Name | 2011 median traded value (Rs crore) |
| --- | --- | --- | ---: |
| large | ASIANPAINT.NS | Asian Paints Limited | 14.67 |
| large | AUROPHARMA.NS | Aurobindo Pharma Limited | 14.25 |
| large | AXISBANK.NS | Axis Bank Limited | 186.52 |
| large | BPCL.NS | Bharat Petroleum Corporation Limited | 13.77 |
| large | HDIL.NS | Housing Development and Infrastructure Limited | 75.84 |
| large | JUBLFOOD.NS | Jubilant Foodworks Limited | 68.40 |
| large | NTPC.NS | NTPC Limited | 20.51 |
| large | PETRONET.NS | Petronet LNG Limited | 13.82 |
| large | SHRIRAMFIN.NS | Shriram Finance Limited | 23.03 |
| large | UNITDSPR.NS | United Spirits Limited | 25.76 |
| mid | COLPAL.NS | Colgate Palmolive (India) Limited | 3.35 |
| mid | GVPIL.NS | GE Power India Limited | 3.85 |
| mid | IGL.NS | Indraprastha Gas Limited | 6.67 |
| mid | INDHOTEL.NS | The Indian Hotels Company Limited | 5.13 |
| mid | IOC.NS | Indian Oil Corporation Limited | 7.30 |
| mid | M&MFIN.NS | Mahindra & Mahindra Financial Services Limited | 2.82 |
| mid | NCC.NS | NCC Limited | 4.26 |
| mid | SCI.NS | Shipping Corporation Of India Limited | 2.37 |
| mid | TATACHEM.NS | Tata Chemicals Limited | 4.60 |
| mid | TVSMOTOR.NS | TVS Motor Company Limited | 7.38 |
| small | BAJAJELEC.NS | Bajaj Electricals Limited | 1.01 |
| small | CESC.NS | CESC Limited | 2.10 |
| small | EIDPARRY.NS | EID Parry India Limited | 0.83 |
| small | GSFC.NS | Gujarat State Fertilizers & Chemicals Limited | 1.73 |
| small | IIFL.NS | IIFL Finance Limited | 2.29 |
| small | MARICO.NS | Marico Limited | 1.83 |
| small | OMAXE.NS | Omaxe Limited | 1.75 |
| small | PIDILITIND.NS | Pidilite Industries Limited | 0.74 |
| small | TIMKEN.NS | Timken India Limited | 1.56 |
| small | TTKHLTCARE.NS | TTK Healthcare Limited | 1.36 |

## Why these features

- **5 trading days ahead.**
  - Weightage for picking stocks (return over NIFTY): trend 30.4%, volatility 25.9%, volume 24.7%. The model's skill on unseen years: rank correlation +0.025 (folds from +0.002 to +0.051).
  - Weightage for the return itself (picking and market timing together): market 48.7%, trend 24.1%, volume 18.8%. The model's skill on unseen years: rank correlation +0.026 (folds from -0.014 to +0.059).
  - In the top 10 for picking in every size tier: none.
  - Picking, rank correlations beyond chance and steady: `close_ema_12` -0.050, `close_sma_10` -0.050, `ret_5` -0.048, `rsi_7` -0.046, `plus_di_14` -0.045.
  - Timing, rank correlations beyond chance and steady: `nifty_above_sma_200` -0.058, `close_ema_12` -0.035, `close_sma_10` -0.035, `ret_5` -0.033, `rsi_7` -0.031.
- **20 trading days ahead.**
  - Weightage for picking stocks (return over NIFTY): trend 29.6%, volatility 23.4%, past returns 14.9%. The model's skill on unseen years: rank correlation +0.043 (folds from +0.002 to +0.065).
  - Weightage for the return itself (picking and market timing together): market 66.8%, volatility 13.3%, past returns 8.6%. The model's skill on unseen years: rank correlation +0.029 (folds from -0.033 to +0.100).
  - In the top 10 for picking in every size tier: none.
  - Picking, rank correlations beyond chance and steady: `plus_di_14` -0.031, `rel_ret_20` -0.028, `ret_20` -0.028, `close_ema_26` -0.028, `ret_5` -0.027.
  - Timing, rank correlations beyond chance and steady: `nifty_above_sma_200` -0.095, `realized_vol_60` +0.044, `atr_pct_14` +0.043.
- **60 trading days ahead.**
  - Weightage for picking stocks (return over NIFTY): no reliable signal (the model's rank correlation on unseen years was positive in fewer than 3 of 4 folds, mean +0.020), so no weightage is given.
  - Weightage for the return itself (picking and market timing together): market 79.5%, trend 11.6%, price position 7.7%. The model's skill on unseen years: rank correlation +0.098 (folds from -0.013 to +0.236).
  - In the top 10 for picking in every size tier: none.
  - Picking, rank correlations beyond chance and steady: none.
  - Timing, rank correlations beyond chance and steady: `atr_pct_14` +0.081, `atr_pct_7` +0.071, `garch_vol_20` +0.060, `realized_vol_20` +0.050, `bb_width_20_2` +0.047.

Read with care: the models' rank correlations with later returns are small (averaging +0.046 for return, +0.023 for excess), so the weightages show which features carried the little signal there is, not that any feature predicts price moves well. Rank correlations of a few hundredths are usual for daily stock data. A rank correlation counts here only when it lies beyond every one of 40 chance baselines built from the same data; even so, a feature with no real link passes about 5% of the time, so among 69 features a few pass by chance in each list. A steady sign across years or stocks is asked as well. An earlier version measured timing within single years: on random walks, which no feature can predict, that gave slow features such as the price against its 200-day average correlations near -0.4, so it was replaced.

## Weightage by family

Permutation importance on unseen years (harness folds 1-4, rule 7): shuffling a whole family and measuring how much the model's ranking of forward returns gets worse, floored at zero and scaled to 100% per column. Family figures are more reliable than single features, because related features (a 20-day return and price against the 20-day average) share credit. A column of dashes: the model's rank correlation was positive in fewer than 3 of the 4 folds, so it found no reliable signal to share out.

**Picking: return over NIFTY.** The common market move is taken out.

| Family | 5d all | 5d large | 5d mid | 5d small | 20d all | 20d large | 20d mid | 20d small | 60d all | 60d large | 60d mid | 60d small |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| past returns | 5.8% | - | - | 0.0% | 14.9% | - | 12.8% | 20.5% | - | 0.0% | 37.3% | - |
| trend | 30.4% | - | - | 41.1% | 29.6% | - | 18.0% | 12.8% | - | 58.1% | 0.0% | - |
| oscillators | 4.8% | - | - | 16.3% | 3.0% | - | 4.6% | 0.0% | - | 6.3% | 0.0% | - |
| volume | 24.7% | - | - | 20.5% | 13.7% | - | 25.6% | 7.5% | - | 0.4% | 38.9% | - |
| volatility | 25.9% | - | - | 6.5% | 23.4% | - | 12.8% | 43.3% | - | 0.0% | 0.0% | - |
| price position | 4.1% | - | - | 6.8% | 0.0% | - | 0.0% | 12.0% | - | 0.0% | 16.5% | - |
| candle shape | 0.0% | - | - | 0.0% | 2.3% | - | 11.6% | 3.9% | - | 1.0% | 7.3% | - |
| market | 4.4% | - | - | 8.7% | 13.0% | - | 14.6% | 0.0% | - | 34.2% | 0.0% | - |

**The return itself.** Picking and market timing together.

| Family | 5d all | 5d large | 5d mid | 5d small | 20d all | 20d large | 20d mid | 20d small | 60d all | 60d large | 60d mid | 60d small |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| past returns | 3.4% | 7.7% | 0.4% | 0.0% | 8.6% | 0.0% | - | 19.2% | 0.0% | 7.6% | - | - |
| trend | 24.1% | 13.6% | 23.0% | 47.2% | 7.7% | 0.0% | - | 0.0% | 11.6% | 11.5% | - | - |
| oscillators | 0.0% | 0.0% | 9.0% | 8.8% | 2.5% | 2.1% | - | 9.5% | 0.0% | 1.9% | - | - |
| volume | 18.8% | 15.6% | 34.9% | 4.6% | 1.1% | 14.5% | - | 12.7% | 0.0% | 0.0% | - | - |
| volatility | 5.0% | 30.1% | 0.0% | 6.1% | 13.3% | 19.4% | - | 16.7% | 0.7% | 1.4% | - | - |
| price position | 0.0% | 0.0% | 4.0% | 1.9% | 0.0% | 0.6% | - | 11.5% | 7.7% | 10.2% | - | - |
| candle shape | 0.0% | 13.4% | 1.6% | 7.5% | 0.0% | 0.0% | - | 0.0% | 0.5% | 3.4% | - | - |
| market | 48.7% | 19.6% | 27.1% | 23.9% | 66.8% | 63.5% | - | 30.5% | 79.5% | 64.1% | - | - |

Model skill: rank correlation between the model's prediction and the actual forward return on each fold's unseen years. Near zero means little signal; weightage then rests on small differences.

| Target | Horizon | Group | fold1 | fold2 | fold3 | fold4 | Mean |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| return | 5d | all | +0.017 | +0.059 | -0.014 | +0.043 | +0.026 |
| return | 5d | large | -0.012 | +0.085 | +0.018 | +0.016 | +0.027 |
| return | 5d | mid | +0.029 | +0.045 | -0.024 | +0.054 | +0.026 |
| return | 5d | small | +0.006 | +0.051 | +0.016 | +0.062 | +0.034 |
| return | 20d | all | +0.024 | +0.100 | +0.026 | -0.033 | +0.029 |
| return | 20d | large | +0.045 | +0.038 | +0.112 | -0.125 | +0.017 |
| return | 20d | mid | -0.018 | +0.147 | +0.052 | -0.027 | +0.039 |
| return | 20d | small | +0.017 | +0.080 | +0.131 | -0.005 | +0.056 |
| return | 60d | all | +0.090 | +0.236 | +0.079 | -0.013 | +0.098 |
| return | 60d | large | +0.100 | +0.213 | +0.123 | -0.093 | +0.086 |
| return | 60d | mid | -0.013 | +0.315 | +0.080 | -0.018 | +0.091 |
| return | 60d | small | -0.026 | +0.144 | +0.078 | -0.101 | +0.024 |
| excess | 5d | all | +0.002 | +0.035 | +0.012 | +0.051 | +0.025 |
| excess | 5d | large | -0.049 | +0.014 | +0.068 | -0.012 | +0.005 |
| excess | 5d | mid | +0.025 | -0.015 | +0.011 | -0.007 | +0.004 |
| excess | 5d | small | -0.001 | +0.050 | +0.016 | +0.083 | +0.037 |
| excess | 20d | all | +0.002 | +0.065 | +0.060 | +0.044 | +0.043 |
| excess | 20d | large | +0.066 | -0.014 | +0.149 | -0.047 | +0.039 |
| excess | 20d | mid | +0.004 | +0.121 | -0.023 | +0.009 | +0.028 |
| excess | 20d | small | -0.010 | +0.043 | +0.051 | +0.053 | +0.034 |
| excess | 60d | all | -0.016 | +0.108 | -0.003 | -0.010 | +0.020 |
| excess | 60d | large | +0.069 | +0.030 | +0.028 | -0.043 | +0.021 |
| excess | 60d | mid | -0.050 | +0.099 | +0.031 | +0.017 | +0.024 |
| excess | 60d | small | -0.024 | -0.001 | +0.080 | -0.092 | -0.009 |

## 5 trading days ahead

Top features by weightage for picking (return over NIFTY), all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `nifty_vol_20` | market | 10.8% | - | - | - |
| `log_traded_value_20` | volume | 8.8% | - | - | 3 |
| `garch_vol_20` | volatility | 7.2% | - | - | 17 |
| `stoch_d_14_3` | oscillators | 6.4% | - | - | 7 |
| `close_sma_50` | trend | 5.0% | - | - | 6 |
| `macd_hist_12_26_9` | trend | 4.1% | - | - | - |
| `ret_5` | past returns | 4.0% | - | - | 19 |
| `sma_slope_20_5` | trend | 3.4% | - | - | 26 |
| `atr_pct_7` | volatility | 3.4% | - | - | 23 |
| `plus_di_14` | trend | 3.3% | - | - | 16 |
| `cmf_20` | volume | 3.1% | - | - | 13 |
| `rel_ret_20` | market | 3.0% | - | - | 2 |
| `nifty_vol_60` | market | 3.0% | - | - | - |
| `range_pos_60` | price position | 2.9% | - | - | - |
| `ret_1` | past returns | 2.7% | - | - | 35 |

Top features by weightage for the return itself, all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `nifty_vol_60` | market | 18.6% | 1 | 1 | 1 |
| `nifty_ret_60` | market | 12.4% | - | 7 | 23 |
| `nifty_ret_20` | market | 9.5% | - | 3 | 2 |
| `nifty_vol_20` | market | 5.9% | 2 | 5 | 25 |
| `cmf_20` | volume | 5.1% | 16 | 2 | 16 |
| `log_traded_value_20` | volume | 4.4% | 4 | 8 | 11 |
| `ret_5` | past returns | 3.7% | - | 40 | 24 |
| `garch_vol_20` | volatility | 3.2% | 3 | - | 28 |
| `sma_ratio_20_50` | trend | 3.1% | 23 | 12 | 12 |
| `er_10` | trend | 2.9% | 40 | 22 | - |
| `close_sma_50` | trend | 2.6% | 17 | 14 | 9 |
| `realized_vol_20` | volatility | 2.4% | 5 | - | 34 |
| `close_ema_12` | trend | 2.3% | 12 | 20 | 5 |
| `macd_line_12_26` | trend | 1.9% | 15 | - | 29 |
| `ret_120` | past returns | 1.9% | 31 | - | - |

Picking: rank correlation across stocks on each date, averaged per month. Chance range: the lowest and highest of the baselines with stocks' returns re-paired. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Months | Years same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `close_ema_12` | trend | -0.050 | -0.010 to +0.014 | yes | 156 | 100.0% |
| `close_sma_10` | trend | -0.050 | -0.009 to +0.017 | yes | 156 | 92.3% |
| `ret_5` | past returns | -0.048 | -0.013 to +0.015 | yes | 156 | 84.6% |
| `rsi_7` | oscillators | -0.046 | -0.010 to +0.014 | yes | 156 | 92.3% |
| `plus_di_14` | trend | -0.045 | -0.014 to +0.021 | yes | 156 | 100.0% |
| `close_ema_26` | trend | -0.045 | -0.014 to +0.015 | yes | 156 | 100.0% |
| `bb_pctb_20_2` | oscillators | -0.044 | -0.013 to +0.013 | yes | 156 | 100.0% |
| `zscore_20` | oscillators | -0.044 | -0.013 to +0.013 | yes | 156 | 100.0% |
| `close_sma_20` | trend | -0.042 | -0.013 to +0.015 | yes | 156 | 100.0% |
| `ret_10` | past returns | -0.041 | -0.014 to +0.014 | yes | 156 | 84.6% |
| `rsi_14` | oscillators | -0.038 | -0.014 to +0.014 | yes | 156 | 92.3% |
| `stoch_k_14` | oscillators | -0.038 | -0.016 to +0.020 | yes | 156 | 84.6% |
| `willr_14` | oscillators | -0.038 | -0.016 to +0.020 | yes | 156 | 84.6% |
| `macd_hist_12_26_9` | trend | -0.037 | -0.013 to +0.019 | yes | 156 | 76.9% |
| `garch_vol_20` | volatility | -0.037 | -0.026 to +0.028 | yes | 144 | 83.3% |

Timing: each stock against its own later return over the whole period, averaged over stocks. Chance range: the lowest and highest of the baselines with all stocks' returns slid together by at least a year. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Stocks | Stocks same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `nifty_above_sma_200` | market | -0.058 | -0.043 to +0.047 | yes | 30 | 100.0% |
| `close_ema_12` | trend | -0.035 | -0.031 to +0.019 | yes | 30 | 80.0% |
| `close_sma_10` | trend | -0.035 | -0.025 to +0.014 | yes | 30 | 83.3% |
| `ret_5` | past returns | -0.033 | -0.020 to +0.014 | yes | 30 | 83.3% |
| `rsi_7` | oscillators | -0.031 | -0.030 to +0.020 | yes | 30 | 80.0% |
| `stoch_k_14` | oscillators | -0.027 | -0.021 to +0.015 | yes | 30 | 76.7% |
| `willr_14` | oscillators | -0.027 | -0.021 to +0.015 | yes | 30 | 76.7% |
| `stoch_d_14_3` | oscillators | -0.027 | -0.026 to +0.018 | yes | 30 | 73.3% |
| `ret_10` | past returns | -0.025 | -0.022 to +0.023 | yes | 30 | 86.7% |
| `ret_60` | past returns | -0.039 | -0.042 to +0.021 | no | 30 | 86.7% |
| `close_sma_100` | trend | -0.038 | -0.045 to +0.020 | no | 30 | 83.3% |
| `dist_high_250` | price position | -0.037 | -0.037 to +0.033 | no | 30 | 76.7% |
| `close_ema_26` | trend | -0.036 | -0.042 to +0.020 | no | 30 | 80.0% |
| `close_sma_50` | trend | -0.035 | -0.047 to +0.024 | no | 30 | 80.0% |
| `nifty_vol_60` | market | +0.034 | -0.044 to +0.038 | no | 30 | 80.0% |


## 20 trading days ahead

Top features by weightage for picking (return over NIFTY), all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `realized_vol_20` | volatility | 8.9% | - | 17 | 18 |
| `log_traded_value_20` | volume | 8.5% | - | 3 | 1 |
| `nifty_vol_60` | market | 7.7% | - | - | - |
| `cmf_20` | volume | 7.2% | - | - | 20 |
| `ret_250` | past returns | 6.9% | - | 18 | 16 |
| `realized_vol_60` | volatility | 6.6% | - | 4 | 2 |
| `garch_vol_20` | volatility | 4.9% | - | - | 4 |
| `close_sma_200` | trend | 4.3% | - | - | - |
| `sma_ratio_20_50` | trend | 3.8% | - | 8 | 6 |
| `sma_ratio_50_200` | trend | 3.7% | - | - | 27 |
| `rsi_7` | oscillators | 3.2% | - | - | 28 |
| `ret_120` | past returns | 2.9% | - | 2 | 11 |
| `rel_ret_20` | market | 2.9% | - | 19 | 7 |
| `upper_wick_pct` | candle shape | 2.3% | - | - | 19 |
| `corr_nifty_250` | market | 2.0% | - | - | - |

Top features by weightage for the return itself, all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `nifty_ret_60` | market | 21.8% | 7 | - | 3 |
| `realized_vol_60` | volatility | 10.4% | - | - | 33 |
| `cmf_20` | volume | 9.0% | 5 | - | 4 |
| `corr_nifty_250` | market | 6.2% | 2 | - | - |
| `minus_di_14` | trend | 4.5% | 9 | - | - |
| `ret_120` | past returns | 4.1% | - | - | 11 |
| `nifty_vol_60` | market | 3.9% | - | - | 1 |
| `sma_ratio_20_50` | trend | 3.4% | 4 | - | 16 |
| `rsi_7` | oscillators | 3.0% | 26 | - | 20 |
| `range_pos_250` | price position | 2.5% | 16 | - | 13 |
| `macd_signal_12_26_9` | trend | 2.5% | - | - | 36 |
| `nifty_vol_20` | market | 2.4% | 3 | - | 27 |
| `plus_di_14` | trend | 2.2% | - | - | - |
| `stoch_d_14_3` | oscillators | 2.2% | 10 | - | 9 |
| `bb_width_20_2` | volatility | 1.9% | 22 | - | - |

Picking: rank correlation across stocks on each date, averaged per month. Chance range: the lowest and highest of the baselines with stocks' returns re-paired. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Months | Years same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `plus_di_14` | trend | -0.031 | -0.024 to +0.027 | yes | 155 | 76.9% |
| `rel_ret_20` | market | -0.028 | -0.021 to +0.033 | yes | 155 | 69.2% |
| `ret_20` | past returns | -0.028 | -0.021 to +0.033 | yes | 155 | 69.2% |
| `close_ema_26` | trend | -0.028 | -0.022 to +0.030 | yes | 155 | 69.2% |
| `ret_5` | past returns | -0.027 | -0.015 to +0.019 | yes | 155 | 92.3% |
| `close_sma_50` | trend | -0.027 | -0.023 to +0.033 | yes | 155 | 69.2% |
| `close_ema_12` | trend | -0.026 | -0.023 to +0.027 | yes | 155 | 76.9% |
| `ret_10` | past returns | -0.026 | -0.017 to +0.020 | yes | 155 | 84.6% |
| `close_sma_20` | trend | -0.025 | -0.024 to +0.031 | yes | 155 | 76.9% |
| `sma_slope_20_5` | trend | -0.024 | -0.020 to +0.034 | yes | 155 | 69.2% |
| `close_sma_10` | trend | -0.022 | -0.019 to +0.022 | yes | 155 | 92.3% |
| `bb_pctb_20_2` | oscillators | -0.022 | -0.022 to +0.027 | yes | 155 | 76.9% |
| `zscore_20` | oscillators | -0.022 | -0.022 to +0.027 | yes | 155 | 76.9% |
| `breakout_20` | price position | -0.022 | -0.014 to +0.023 | yes | 144 | 61.5% |
| `aroon_up_25` | trend | -0.021 | -0.016 to +0.032 | yes | 155 | 69.2% |

Timing: each stock against its own later return over the whole period, averaged over stocks. Chance range: the lowest and highest of the baselines with all stocks' returns slid together by at least a year. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Stocks | Stocks same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `nifty_above_sma_200` | market | -0.095 | -0.067 to +0.074 | yes | 30 | 93.3% |
| `realized_vol_60` | volatility | +0.044 | -0.057 to +0.032 | yes | 30 | 70.0% |
| `atr_pct_14` | volatility | +0.043 | -0.047 to +0.043 | yes | 30 | 73.3% |
| `nifty_vol_60` | market | +0.065 | -0.067 to +0.069 | no | 30 | 80.0% |
| `sma_ratio_20_50` | trend | -0.055 | -0.091 to +0.055 | no | 30 | 80.0% |
| `sma_slope_50_10` | trend | -0.050 | -0.081 to +0.049 | no | 30 | 73.3% |
| `nifty_ret_60` | market | -0.049 | -0.081 to +0.065 | no | 30 | 90.0% |
| `close_sma_100` | trend | -0.049 | -0.094 to +0.046 | no | 30 | 73.3% |
| `ret_60` | past returns | -0.048 | -0.081 to +0.050 | no | 30 | 83.3% |
| `macd_signal_12_26_9` | trend | -0.048 | -0.089 to +0.058 | no | 30 | 83.3% |
| `dist_high_250` | price position | -0.045 | -0.078 to +0.062 | no | 30 | 60.0% |
| `close_sma_50` | trend | -0.041 | -0.085 to +0.057 | no | 30 | 80.0% |
| `macd_line_12_26` | trend | -0.039 | -0.083 to +0.058 | no | 30 | 83.3% |
| `ret_250` | past returns | -0.038 | -0.068 to +0.082 | no | 30 | 80.0% |
| `range_pos_60` | price position | -0.038 | -0.074 to +0.048 | no | 30 | 63.3% |


## 60 trading days ahead

Top features by weightage for picking (return over NIFTY), all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| no reliable signal | | |  |  |  |

Top features by weightage for the return itself, all stocks, with each one's place in each tier (only features that improved the model).

| Feature | Family | Weightage | large rank | mid rank | small rank |
| --- | --- | ---: | ---: | ---: | ---: |
| `nifty_ret_60` | market | 29.4% | 4 | - | - |
| `nifty_vol_20` | market | 13.8% | 1 | - | - |
| `nifty_vol_60` | market | 11.5% | 6 | - | - |
| `beta_250` | market | 9.6% | 5 | - | - |
| `nifty_ret_20` | market | 4.3% | 10 | - | - |
| `sma_ratio_50_200` | trend | 3.1% | 20 | - | - |
| `dist_low_250` | price position | 3.1% | 3 | - | - |
| `rel_ret_60` | market | 2.4% | - | - | - |
| `close_sma_200` | trend | 2.0% | - | - | - |
| `sma_ratio_20_50` | trend | 2.0% | 16 | - | - |
| `range_pos_60` | price position | 1.8% | 31 | - | - |
| `garch_vol_20` | volatility | 1.7% | - | - | - |
| `range_pos_250` | price position | 1.6% | - | - | - |
| `cmf_20` | volume | 1.4% | 37 | - | - |
| `ret_60` | past returns | 1.4% | - | - | - |

Picking: rank correlation across stocks on each date, averaged per month. Chance range: the lowest and highest of the baselines with stocks' returns re-paired. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Months | Years same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `dist_low_250` | price position | +0.042 | -0.032 to +0.058 | no | 153 | 61.5% |
| `sma_ratio_50_200` | trend | +0.038 | -0.052 to +0.055 | no | 153 | 76.9% |
| `range_pos_250` | price position | +0.035 | -0.032 to +0.081 | no | 153 | 69.2% |
| `ret_250` | past returns | +0.034 | -0.044 to +0.069 | no | 153 | 76.9% |
| `corr_nifty_250` | market | -0.032 | -0.076 to +0.071 | no | 153 | 69.2% |
| `close_sma_200` | trend | +0.032 | -0.042 to +0.066 | no | 153 | 53.8% |
| `dist_high_250` | price position | +0.032 | -0.038 to +0.073 | no | 153 | 76.9% |
| `garch_vol_20` | volatility | -0.029 | -0.046 to +0.046 | no | 141 | 41.7% |
| `ret_120` | past returns | +0.029 | -0.049 to +0.055 | no | 153 | 46.2% |
| `mfi_14` | volume | +0.027 | -0.026 to +0.034 | no | 153 | 69.2% |
| `obv_ratio_20` | volume | +0.023 | -0.035 to +0.037 | no | 153 | 69.2% |
| `realized_vol_60` | volatility | -0.021 | -0.064 to +0.041 | no | 153 | 46.2% |
| `realized_vol_20` | volatility | -0.020 | -0.049 to +0.030 | no | 153 | 53.8% |
| `beta_250` | market | -0.018 | -0.049 to +0.044 | no | 153 | 61.5% |
| `atr_pct_14` | volatility | -0.017 | -0.063 to +0.026 | no | 153 | 46.2% |

Timing: each stock against its own later return over the whole period, averaged over stocks. Chance range: the lowest and highest of the baselines with all stocks' returns slid together by at least a year. Top 15, those beyond chance first, all stocks.

| Feature | Family | Mean | Chance range | Beyond chance | Stocks | Stocks same sign |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `atr_pct_14` | volatility | +0.081 | -0.085 to +0.074 | yes | 30 | 70.0% |
| `atr_pct_7` | volatility | +0.071 | -0.082 to +0.064 | yes | 30 | 73.3% |
| `garch_vol_20` | volatility | +0.060 | -0.085 to +0.060 | yes | 30 | 73.3% |
| `realized_vol_20` | volatility | +0.050 | -0.081 to +0.045 | yes | 30 | 73.3% |
| `bb_width_20_2` | volatility | +0.047 | -0.068 to +0.040 | yes | 30 | 66.7% |
| `nifty_above_sma_200` | market | -0.100 | -0.127 to +0.113 | no | 30 | 90.0% |
| `nifty_ret_60` | market | -0.075 | -0.139 to +0.109 | no | 30 | 90.0% |
| `nifty_vol_60` | market | +0.074 | -0.123 to +0.096 | no | 30 | 83.3% |
| `nifty_vol_20` | market | +0.067 | -0.094 to +0.096 | no | 30 | 86.7% |
| `beta_250` | market | -0.062 | -0.078 to +0.048 | no | 30 | 60.0% |
| `realized_vol_60` | volatility | +0.056 | -0.096 to +0.068 | no | 30 | 70.0% |
| `dist_high_250` | price position | -0.054 | -0.118 to +0.117 | no | 30 | 63.3% |
| `ret_250` | past returns | -0.048 | -0.112 to +0.161 | no | 30 | 73.3% |
| `close_sma_50` | trend | -0.046 | -0.108 to +0.048 | no | 30 | 73.3% |
| `range_pos_60` | price position | -0.046 | -0.094 to +0.059 | no | 30 | 66.7% |

## Fundamentals (side study)

Free sources give no fundamentals history back to 2011, so fundamentals cannot enter the main study (D9). This side study uses Yahoo's annual statements (fetched 2026-12-02): revised figures, not as first published, each taken as known 60 days after the year end (SEBI's deadline for annual results). They cover 2022-05-30 to 2024-12-24 only: 2,390 rows on 30 stocks. Picking rank correlation only (across the stocks on each date), all stocks together; no model and no weightage. Weak evidence: few years, revised data. The strongest technical features over the same rows are shown for comparison.

5 days ahead:

| Feature | Family | Mean | Chance range | Beyond chance | Months |
| --- | --- | ---: | --- | --- | ---: |
| `f_book_to_price` | fundamentals | +0.050 | -0.050 to +0.050 | yes | 19 |
| `f_debt_to_equity` | fundamentals | +0.040 | -0.044 to +0.062 | no | 19 |
| `f_earnings_yield` | fundamentals | +0.039 | -0.032 to +0.067 | no | 19 |
| `f_revenue_growth` | fundamentals | +0.024 | -0.059 to +0.075 | no | 7 |
| `f_roe` | fundamentals | -0.023 | -0.072 to +0.063 | no | 19 |
| `f_net_margin` | fundamentals | -0.009 | -0.042 to +0.037 | no | 19 |
| `f_earnings_growth` | fundamentals | +0.006 | -0.079 to +0.077 | no | 7 |
| `bb_pctb_20_2` | oscillators | -0.053 | -0.039 to +0.054 | yes | 19 |
| `zscore_20` | oscillators | -0.053 | -0.039 to +0.054 | yes | 19 |
| `range_pos_250` | price position | +0.047 | -0.055 to +0.040 | yes | 19 |
| `plus_di_14` | trend | -0.047 | -0.046 to +0.063 | yes | 19 |
| `close_sma_20` | trend | -0.047 | -0.049 to +0.050 | no | 19 |

20 days ahead:

| Feature | Family | Mean | Chance range | Beyond chance | Months |
| --- | --- | ---: | --- | --- | ---: |
| `f_book_to_price` | fundamentals | +0.104 | -0.064 to +0.108 | no | 18 |
| `f_debt_to_equity` | fundamentals | +0.089 | -0.065 to +0.101 | no | 18 |
| `f_earnings_yield` | fundamentals | +0.078 | -0.062 to +0.121 | no | 18 |
| `f_roe` | fundamentals | -0.064 | -0.110 to +0.107 | no | 18 |
| `f_revenue_growth` | fundamentals | +0.060 | -0.128 to +0.126 | no | 6 |
| `f_net_margin` | fundamentals | -0.025 | -0.082 to +0.064 | no | 18 |
| `f_earnings_growth` | fundamentals | -0.007 | -0.111 to +0.167 | no | 6 |
| `range_pos_250` | price position | +0.070 | -0.069 to +0.079 | no | 18 |
| `sma_ratio_50_200` | trend | +0.058 | -0.069 to +0.083 | no | 18 |
| `dist_high_250` | price position | +0.057 | -0.066 to +0.076 | no | 18 |
| `ret_250` | past returns | +0.056 | -0.086 to +0.083 | no | 18 |
| `dist_low_250` | price position | +0.054 | -0.084 to +0.106 | no | 18 |

60 days ahead:

| Feature | Family | Mean | Chance range | Beyond chance | Months |
| --- | --- | ---: | --- | --- | ---: |
| `f_revenue_growth` | fundamentals | +0.172 | -0.190 to +0.214 | no | 4 |
| `f_debt_to_equity` | fundamentals | +0.163 | -0.172 to +0.173 | no | 16 |
| `f_book_to_price` | fundamentals | +0.160 | -0.101 to +0.157 | yes | 16 |
| `f_net_margin` | fundamentals | -0.142 | -0.145 to +0.117 | no | 16 |
| `f_roe` | fundamentals | -0.141 | -0.189 to +0.184 | no | 16 |
| `f_earnings_growth` | fundamentals | +0.062 | -0.227 to +0.295 | no | 4 |
| `f_earnings_yield` | fundamentals | +0.062 | -0.083 to +0.179 | no | 16 |
| `dist_low_250` | price position | +0.114 | -0.150 to +0.118 | no | 16 |
| `sma_ratio_50_200` | trend | +0.097 | -0.116 to +0.149 | no | 16 |
| `realized_vol_60` | volatility | +0.095 | -0.204 to +0.140 | no | 16 |
| `garch_vol_20` | volatility | +0.092 | -0.187 to +0.124 | no | 16 |
| `ret_250` | past returns | +0.087 | -0.127 to +0.124 | no | 16 |

## Method

- Forward return over h trading days: close h days after the sample date over the close on it; h in 5, 20, 60. The excess return subtracts NIFTY's return over the same days. Features use prices up to the sample date only (rule 5).
- Picking: on each sample date with at least 8 stocks, the rank correlation of the feature with the forward return across them; dates averaged per calendar month. Chance baseline: 40 draws in which each stock's returns are paired with another stock's features on the same dates. Steady: the yearly mean kept the overall sign in at least 60% of years.
- Timing: for each stock, the rank correlation of the feature with its own forward return over the whole period; averaged over stocks. Chance baseline: 40 draws in which all stocks' returns are slid together by the same share of their dates, at least a year's worth, against their features, keeping the series' autocorrelation and the market moves stocks share. Steady: at least 60% of stocks keep the overall sign.
- Beyond chance: the figure lies outside the lowest and highest baseline draws.
- Weightage: an XGBoost regressor (the bake-off's default shape) fitted per fold on the percentile rank of the return, or of the excess return; on the fold's test years each feature, and each family, shuffled 5 times; the mean drop in rank correlation, averaged over folds, floored at zero and scaled to 100%; shown only where the model's rank correlation was positive in at least 3 folds.
- Market family (added for this study): the stock's return less NIFTY's, NIFTY's own return and volatility over 20, 60 days, beta and correlation with NIFTY over 250 days, NIFTY above its 200-day average.
