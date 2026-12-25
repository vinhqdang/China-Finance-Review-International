# Revision plan (fixed before any analysis below was run)

**Status.** Added after peer-review comments. All analyses here are exploratory/post hoc; `docs/research_design.md` remains the original design and its results stay reported. The sign of some items in A2 already follows from published cell means, so they are not blind. All results are reported whatever their sign.

**Primary family (P), the only family used for headline multiple-testing claims:** *overnight carry-over*, three outcomes: C1, C2 (A3) and C3 (A4), 2026 matched sample.

**Common rules.** Data, groups, `prep()`, `h3_events()` and Model A as in `code/05_analysis.py`; clustering by stock and date; seed 20260706. ON = close-to-open, ID = open-to-close log return ×100. DDD = (MT−MC)−(GT−GC). Resampling p = (1+#)/(1+B). Scripts `code/09_…` onwards; outputs to `results/rev_*.csv`. Existing data and results files are not overwritten.

## A1. Sample flow — `rev_sample_flow.csv`
By group × period: stocks and stock-days; limit closes; events; calendar room to t+5; complete five-day window; valid ON(t+1). Counts already checked for MT:

| | Pre | Post |
|---|--:|--:|
| Stock-days | 11,960 | 17,314 |
| Events | 2,700 | 2,201 |
| …calendar room to t+5 | 2,418 | 2,074 |
| …all five bars present | 2,354 | 2,019 |
| Limit closes, all / complete window | 2,671 / 2,328 | 632 / 538 |
| Non-limit events, complete window | 26 | 1,481 |

The published 21.5%/12.5% event shares are 2,418/11,224 and 2,074/16,599: a different numerator from the 2,354/2,019 quoted beside them (64 and 55 events lack a bar). Stocks: 153 → 152 (600735 has under 40 matching days) → 149 (three have no post-reform days). The 45,002 days are all main-board ST days, January 2025–3 July 2026.

## A2. Decomposition — `rev_decomposition.csv`, `rev_limit_close_ddd.csv`
Sample: complete-window events, valid ON(t+1), ex-date events excluded (limit status undefined). Outcome `y_on_w`; raw as check. L = close at the applicable limit, N = other; p = share L.
- V1: composition Δp(μL0−μN0); within Σ p_g1 Δμ_g.
- V2: composition Δp(μL1−μN1); within Σ p_g0 Δμ_g.
- V3: average of the two.

Compute per group, then combine as DDD. **V2 is the lead version**: its composition term does not use μN0, which enters the within term with weight of about 1%. V1, the referee's formula, gives that cell a weight of about 73%. μN0 rests on 26 events (23–24 after ex-dates), all moves of 4.90–5.05%, so it says nothing about the 5–10% moves seen later. This is accounting, not mediation. Inference: stock bootstrap within group, B = 1,999, percentile intervals; draws with an empty cell are dropped and counted. Sums use raw means and will differ from the regression estimate (−1.35).
Also: Model A on L events only (GT has 42 pre, 47 post; label as thin).

## A3. Unconditional carry-over — `rev_carryover.csv`
All stock-days with a bar on the next trading day, same period, t+1 not an ex-date (MT: 11,773 / 17,133).
- **C1** = 1(event)·sign(r_t)·ON(t+1), zero on non-event days.
- **C2** = sign(r_t)·ON(t+1), no threshold.

ON is winsorised at 1/99% first; raw as check. Model A. Checks: excluding 10 April–3 July; stocks warned since January; C1 on the t+5 sample; up and down separately; 2025 placebo. C1 combines frequency and conditional size by construction.

## A4. Variance decomposition — `rev_variance_parts.csv`, `rev_vr_acf.csv`
ON_t = r_t − ID_t (correct on ex-dates). Per stock-period, at least 40 days: V_ON, V_ID, 2Cov.
- **C3** = V_ON/(V_ON+V_ID).
- Secondary: ln V_ON, ln V_ID, 2Cov/(V_ON+V_ID), ln V_CC.
- VR(k) = Var(k)/(k·Var(1)), k = 2, 3, 5, 10, 20; autocorrelations at lags 1, 2, 5, 10.

Regression: outcome on ST×Main×Post with stock, board×period and status×period effects, clustered by stock. The ln VR effect equals β_k−β_1 from existing H2 estimates when samples match; use this as a code check. Repeat for 2025.

## A5. Event studies and sensitivity — `rev_event_monthly.csv`, `rev_event_monthly_vcov.csv`, `rev_honest.csv`, `rev_fig_event_*.png`
Monthly DDD coefficients, reference June (including 1–3 July), for `y_on_w`, C1, C2, |r|, range, RV, limit close; plot 95% intervals. Joint pre-trend tests with both one-way and two-way (eigenvalue-clipped) covariances. Test directly mean(Jul–Aug) = mean(Sep–Dec).
Sensitivity (Rambachan and Roth, 2023): the authors' R package `HonestDiD` 0.2.6 installs on R 4.3.3 from the Posit snapshot of 1 March 2025 (`CVXR` 1.0.15) and ran on synthetic input; the current release does not. The Python port `honestdid` 0.1.1 with numpy 2.3.5 agreed closely and serves as a cross-check.
Inputs: 5 pre and 6 post coefficients, stock-clustered covariance (positive semidefinite). Targets: July–December mean, and July alone. Relative magnitudes M̄ = 0, 0.25, 0.5, 1, 1.5, 2; smoothness M = 0 to 0.5×SE(target) in five steps. Report the breakdown M̄. Widen the grid if an interval touches its bound.

## A6. Placebos — `rev_placebo_2024.csv`, `rev_consultation_2025.csv`
**2024.** 2 January–24 December, pseudo-event 8 July, freeze 5 July, matching to 9 April, controls never ST since 1 January 2023. The Tencent endpoint with end date 2024-12-24 returned 640 bars, including for stocks delisted in 2024. Rebuild the universe and ST spells from the full stock list: current files omit stocks without 2025–26 bars. Store in `data/raw/bars_2024/`. Expect about 94 main and 25 growth ST stocks. Outcomes: C1–C3, `y_on_w`, |r|, range, limit close, ln Var(k). Not a clean year either: delisting rules tightened in April 2024 and the market surged in late September; also report ending 20 September.
**27 June 2025 consultation.** Day 0 = 30 June (release hour unverified; 27 June as check). 2025 panel, 20 days before to 10 after; DDD for days 0–4 and 5–10; outcomes signed r, |r|, range, limit close, C2. Re-estimate the 2025 placebo without 27 June–18 July.

## A7. Exchange, controls, balance — `rev_exchange.csv`, `rev_controls.csv`, `rev_ebal.csv`, `rev_balance.csv`
Outcomes: `y_on_w`, C1, C2, range.
- Shanghai main vs STAR (68 vs 12 ST stocks) and Shenzhen main vs ChiNext (84 vs 46). Shanghai p-values from A10 permutations.
- Model A plus pre-reform mean ln float value and ln price, each × Post (existing definition).
- Entropy balancing on the full eligible pool: MC to MT and GC to GT, means of the four matching variables plus variances of size and price; constant stock weights. If any |SMD| exceeds 0.01, use means only and say so.
- Balance before matching, after matching, after weighting: means, SMD, variance ratios, share outside common support, effective sample size, match distances.

## A8. H2 inference — `rev_h2_blockboot.csv`, `rev_h2_minobs.csv`
Draw circular blocks of 20 window-start dates within period, common to all stocks and k; recompute variances; B = 999. Report time-only and two-way (independent exponential stock weights times date blocks, conservative). Block lengths 10 and 30 as checks. With about six blocks per period, intervals at k = 20 are rough.
**Contrast:** [(β1−βk)2026 − (β1−βk)2025], k = 10, 20, sharing stock weights across years, dates independent.
Minimum days 40, 60, 80, same stocks at all k. By stock-day counts MT falls from 150 to 76 and 69, GT from 53 to 31 and 30, so the cohort changes too. Non-overlapping windows averaged over all offsets, k = 5, 10.

## A9. Earnings forecasts — `rev_earnings.csv`, `rev_earnings_counts.csv`
**Feasible only without the growth boards**: no GT stock has a usable July 2026 forecast. CNInfo category `category_yjygjxz_szsh`; stocks with a usable day 0 in the panel:

| | Jan 2025 | Jul 2025 | Jan 2026 | Jul 2026 |
|---|--:|--:|--:|--:|
| MT | 56 | 111 | 67 | 125 |
| MC | 436 | 399 | 485 | 458 |

Titles containing 预告/预亏/预盈/预增/预减/预计, excluding 修正/更正/补充/快报/取消/提示 and inquiry replies (问询函); first per stock-season. About 89% carry only a date (00:00): day 0 = first trading day on or after it. Stamps from 15:00: next trading day. Other stamps are dropped. July events before the (pseudo-)reform date are dropped.
Estimator: y = β ST×July×2026 with ST×year, ST×season and date fixed effects, clustered by stock and date. Check: stock×year effects, identified only from stocks with both seasons (MT: 43 in 2025, 53 in 2026).
Outcomes: **sign(r_0)·ON(+1)** (lead); limit close on day 0; |ON_0|; |ID_0|; |r_0|/Σ|r_0..r_3|. No return threshold selects events. Limits: timing is independent of the price limit, but January covers annual and July half-year results; ST composition differs; differential after-hours effects remain; day-0 sign is itself an outcome. Supporting evidence.

## A10. Multiplicity, permutation, zeros — `rev_holm.csv`, `rev_permutation.csv`, `rev_liquidity.csv`
- Holm within P; separately within H1 (3), H2 slopes (2), H3 (3), H4 (1), H5 (5). Show raw and adjusted p; other checks are unadjusted.
- Permutation: the existing statistic is off-centre because fixed MC−GC changes are not removed from permuted labels. Subtract the same-board control mean change from each ST stock, then permute board labels within exchange, B = 9,999. Call it a falsification exercise.
- Amihud: 9,062 zero-return days are lost to the log. Report a zero-return indicator, and Poisson regression of winsorised Amihud keeping zeros. No inverse hyperbolic sine: its estimate depends on units.
- Locked day = high = low = limit price, separate from zero range.

## Referee points judged wrong or not worth doing
- **Log/arithmetic mix-up:** code already classifies events with simple returns; only the text needs correcting.
- **Partial five-day windows, crossing the reform, zeros for missing:** none occur. Next-day and five-day N match because both use the complete-window sample; overnight N is lower because of ex-dates.
- **RV may include overnight:** it does not (first bar from its open); state the formula.
- **Symmetric decomposition as the fix for 26 events:** it still gives that cell about 37% weight; hence V2.
- **100-day minimum:** almost the same stocks as 80.
- **2023 placebo:** status history starts in January 2023 and main-board trading rules changed that April.
- **Many pseudo-dates:** overlapping windows are not independent placebos.
- **After-hours volume:** no source identified; exchange splits cannot separate a differential ST effect, so claims must be softened to the reform package.
- **Equivalence tests:** bounds chosen now would be post hoc; report confidence intervals.
- **Romano–Wolf:** Holm suffices for three primary outcomes.
