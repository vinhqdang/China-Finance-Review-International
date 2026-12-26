# Fourth revision plan (fixed before any analysis below was run)

**Status.** Post hoc. The annual log variance-ratio (VR) effects of the full, without-spring and warned-since-January samples were known (`rev3_logvr.csv`), so the size of the differences between samples was known; their sampling uncertainty was not. Everything else below was unknown. All results are reported whatever their sign. Definitions, matching and seed (20260706) as in `code/18_years_all.py` and `code/22_years_sensitivity.py`. Placebo years 2021-2025.

## D1. Direct comparison of samples (paired bootstrap)
For each year the full sample and each restricted sample are recomputed in the same bootstrap draw: the same exponential stock weights (drawn on the stocks of the full sample) and the same circular blocks of 20 dates. For the sample without spring the blocks are drawn on the full pre-event calendar and spring rows are missing. B = 1,999; years are independent. Statistic: restricted minus full log VR effect, k = 2, 3, 5, 10, 20, by year, and its mean over the five placebo years.
- Interval: estimate +/- 1.96 bootstrap standard errors (primary); percentile interval as a check.
- Second test: t test on the five annual differences (4 df), which allows for variation between years.
- **Reading.** For k = 10 and warned since January, a difference between the samples is called established only if both reject zero at 5%. If only one does, or neither, the attenuation is described as a pattern in the estimates. The 50% threshold of the third plan is no longer used as evidence.

## D2. Length of the return history
Newly warned stocks have shorter pre-event histories, so the attenuation could reflect the estimator, not the stocks.
- **Minimum observations** per period of 40 (baseline), 60, 80, 100, full sample and warned since January. A high minimum also removes newly warned stocks, so by itself it cannot separate the two explanations.
- **Equal windows.** Each stock keeps the last n valid pre-event returns and the first n valid post-event returns, n = min(valid pre, valid post), n >= 40. k-day windows are formed from consecutive trading days, as before.
- **Short histories imposed on continuously warned stocks.** In the warned-since-January sample, the pre-event history of every warned stock (MT and GT) is cut to begin on an entry date drawn at random from the entry dates of the newly warned stocks of the same year (MT and GT pooled). 200 random assignments, averaged. If length or calendar position drove the decline, these stocks should now show the full-sample decline; if not, they should stay near the warned-since-January estimate.
- **Estimator bias.** Returns of each stock are replaced by independent draws, with replacement, from its own demeaned daily returns (both periods pooled), keeping the actual pattern of missing days. The true log VR effect is then zero. 500 replications; the mean simulated effect is the bias of the estimator for each year, sample and k, and is subtracted from the estimate.
- For each version: annual estimates, placebo mean, t test of the mean (4 df), number of placebo years with the sign of 2026, historical prediction test for 2026.

## D3. Wider Holm family
Holm adjustment of the 15 historical prediction p-values (five outcomes in three samples) taken together, as a sensitivity check.

## D4. No other new estimation
Intraday range is added to Table 3 from existing results.
