# Third revision plan (fixed before any analysis below was run)

**Status.** Post hoc. All estimates of the second round were known, and so was a leave-one-year-out calculation from rounded coefficients for limit closes, overnight, C1 and C1_up. Everything else below was unknown. All results are reported whatever their sign. Definitions, clustering and seed (20260706) as in `code/18_years_all.py`. Placebo years 2021-2025. DDD = (MT-MC)-(GT-GC).

## C1. Preferred event sample everywhere
The preferred overnight outcome is `y_on_all_w`: every event with a valid next open in the same period, winsorised at 1/99 on that sample. It replaces `y_on_w` in the decomposition, the Holm families, HonestDiD and the within-2026 robustness table. The five-day sample is kept in one comparison table.
- Report N by group and period (events, stocks, dates) for this regression, every year.
- Decomposition: same code as `17_decomposition_fe.py` on the preferred sample. No separate ex-date filter is needed because an ex-date makes the overnight return missing. B = 1,999.
- Robustness, 2026: baseline; excluding events whose day t or t+1 falls between 10 April and 3 July; all unmatched controls; MT against MC; MT against GT; no status change in the year; not winsorised; warned since January; size and price controls; Shanghai; Shenzhen; entropy balancing; permutation of the board label within exchange.

## C2. Historical comparison
The statistic t = (b_2026 - m)/(s*sqrt(1+1/J)) is described as a model-based historical prediction test. It is exact only if annual estimates are independent draws from one normal distribution.
- **Leave one placebo year out**, full precision, 3 df, for limit_close, y_on_all_w, C1, C1_up, C1_dn, C2, range_w, abs_ret_w, and for log VR at k = 5, 10, 20.
- **Unequal precision.** Random-effects model b_y = mu + u_y + e_y with Var(e_y) = se_y^2. tau^2 by REML; Paule-Mandel as a check. Prediction statistic (b_2026 - mu_hat)/sqrt(tau2 + Var(mu_hat) + se_2026^2), against t with J-1 df, and with J-2 df as a more conservative version. With five years tau^2 is poorly estimated; this is a sensitivity analysis.
- Samples: full, without spring, warned since January.

## C3. Multiplicity for the historical comparison
Holm on the between-year p-values, in the family fixed in the second plan for the cross-year contrasts (overnight, C1, C2, limit_close, range_w), with `y_on_all_w` replacing `y_on_w`; separately for each of the three samples, and for the two directional tests. Raw and adjusted p-values are both shown. No outcome is relabelled primary: the first revision plan named C1, C2 and C3 as the primary family, not limit closes. The text says what changes after adjustment.

## C4. Classification
Two separate questions replace the three categories: does the movement recur (at least four of five placebo years with the sign of 2026, and placebo mean different from zero at 5%), and is 2026 unusual (between-year test, raw and adjusted). The rule that labelled 2024 a "year-specific shock" when it did not differ significantly from 2026 is withdrawn, because a failure to reject is not evidence of similarity. Its withdrawal is disclosed. 2024 is discussed descriptively.

## C5. HonestDiD
Relative magnitudes as before, with `y_on_all_w` replacing `y_on_w`.
- Grid widened (doubling) until both end points are at least two grid steps inside the search region, at every Mbar and for every outcome. Report the final region, step size, and end points again with twice as many points. If an end point cannot be bracketed, write it as an inequality.
- Covariance clustered by stock (as before) and by stock and date. If the two-way matrix is not positive semidefinite, negative eigenvalues are set to zero and this is reported.

## C6. Sample construction and time since the warning
Before the event a warned stock enters only once it carries the warning; membership is then frozen. The recurring pattern may therefore reflect entry into the sample.
- **Variance ratios** by horizon on the stocks warned since January and without spring, every year, with the reading rule and between-year tests. If the placebo mean at k = 10 is less than half its full-sample value, or no longer differs from zero at 5%, in the warned-since-January sample, sample entry is a leading explanation; otherwise it is not.
- **Warning age**: trading days since the start of the current continuous warning spell (gaps of four calendar days or fewer merged). Bins 0-20, 21-40, 41-60, 61-120, over 120. Spells already open at the start of the announcement search are over 120.
  (a) Mean limit_close and y_on_all_w of MT stocks by bin, before and after the event date, by year.
  (b) DDD for limit_close, y_on_all_w, C1 with age-bin by board indicators for warned stocks added, every year; the change in the placebo mean and in 2026, with recurring and between-year tests.

## C7. Composition by exchange
- Number of warned stocks by board (Shanghai main, Shenzhen main, STAR, ChiNext) and year.
- **Shenzhen main board against ChiNext**: single-year, pooled and between-year estimates for limit_close, y_on_all_w, C1, C1_up, C1_dn, C2, range_w, abs_ret_w, with leave-one-out.

## C8. Bootstrap
Log variance ratios and the decomposition use B = 1,999.

## Reading of the headline after these checks
Limit closes are called unusual in 2026 only with both raw and adjusted p-values stated. The overnight result is called distinct from history in the full sample only if the between-year test rejects at 5%. No claim of asymmetry.
