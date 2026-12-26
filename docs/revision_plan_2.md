# Second revision plan (fixed before any analysis below was run)

**Status.** Post hoc. The 2024, 2025 and 2026 estimates, including the upward/downward split, were known when this was written. The 2021-2023 estimates were not. All results are reported whatever their sign. Definitions follow `code/05_analysis.py`, `09_decomposition.py` and `14_years.py`; clustering by stock and date; seed 20260706. DDD = (MT-MC)-(GT-GC).

## B1. More placebo years: 2021, 2022, 2023
- Same construction as 2024 (`11_placebo2024.py`), for each year Y: sample first to 24 December trading day; pseudo-event the Monday falling on 6-12 July (12 July 2021, 11 July 2022, 10 July 2023; the rule also gives the dates used for 2024-2026); freeze on the last trading day before; matching window to 9 April; controls never ST since 1 January of Y-1. True limits throughout (main ST 5%, other main 10%, growth 20%).
- Bars end on 24 December Y, from the full stock list including delisted codes. ST status from announcements dated on or before that day, with the announcement search extended back to 1 January Y-1.
- Validation as for 2024: main ST closes beyond the rounded 5% limit; share of |simple return| > 5.5%; status counts at freeze.
- **Inclusion rule:** a year is used if closes beyond the rounded limit are under 0.5% of main ST days and at least 15 growth-board ST stocks are in the panel. A year that fails is reported as failed.
- Outcomes: y_on_w, C1, C2, C1_up, C1_dn, C2_up, C2_dn, limit_close, range_w, abs_ret_w; log Var(k), k = 1, 2, 3, 5, 10, 20.
- Output `rev2_years.csv`: each year alone; 2026 minus each year; 2026 minus the mean of all included placebo years (pooled model, stock-by-year effects). Variants: full, without spring, warned since January.
- **Without spring** now removes 10 April to the last trading day *before* the event date, as in the original design, in every year.

**Between-year uncertainty.** Clustered errors ignore variation between years. With J placebo estimates b_j, mean m and standard deviation s, report t = (b_2026 - m)/(s*sqrt(1+1/J)) on J-1 degrees of freedom, and the rank of 2026 among all years. This is the test that decides whether 2026 is unusual.

**Reading rule, fixed now.**
- *Recurring calendar pattern* for an outcome: at least four of the five placebo years share the sign of the 2026 estimate and their mean differs from zero at 5% (t on J-1 df). If fewer than five years qualify, all but one must share the sign.
- *Year-specific shock*: 2024 is similar to 2026 but the condition above fails.
- *Reform-specific*: the between-year t-test rejects at 5%.
More than one, or none, may apply. The title and abstract follow this rule.

## B2. Directional asymmetry
Outcome A = C1_up - C1_dn on the same stock-days (C1_up, C1_dn both signed as carry-over), and the C2 analogue. Same models and contrasts as B1, in the full, without-spring and warned samples, plus Shanghai and Shenzhen separately. The asymmetry is claimed only if A, 2026 minus placebo mean, is significant at 5% in the full sample under both clustered and between-year inference.

## B3. Sensitivity to non-parallel trends
Relative magnitudes, HonestDiD 0.2.6, monthly coefficients, June reference, five leads and six lags, target the July-December mean. (a) Within 2026: tabulate robust intervals at Mbar = 0, 0.25, 0.5, 1, 1.5. (b) Cross-year: monthly coefficients of 2026 minus the mean of the included placebo years, with covariance from the pooled model clustered by stock (year blocks share stocks). Outcomes: y_on_w, C1, C2, C1_up, limit_close.

## B4. Decomposition on the regression scale
Let W be the post-period mean of y for the event's group and class (limit close or other). The regression of y on the triple interaction with full fixed effects equals the sum of the same regressions for W (composition, ordering V2) and y-W (within). Pre-period means give V1. Both on the exact decomposition sample, with y_on_w; also the simple average of the two orderings. Intervals from a stock bootstrap, B = 499, recomputing W in each draw. Report beside the raw-mean versions and beside the regression on the full event sample.

## B5. Sample
- Attrition table for MT: stock-days; less days without five following trading days in the period; events; complete windows; valid overnight return.
- Overnight outcome on **all** events with a valid next open, not requiring five-day windows: 2026 and all placebo years. This becomes the main event-day sample if it differs from the old one only by those events; the old sample is then the check.

## B6. Variance
- log VR(k) effects and pointwise and joint (max-t) 95% intervals, all years, from a bootstrap of 20-date blocks with stock weights; B = 499.
- Overnight, intraday, 2 x covariance and close-to-close variance in **levels** (they add up), and the share V_ON/(V_ON+V_ID).

## B7. Multiplicity
Holm within: cross-year contrasts on the full sample (y_on_w, C1, C2, limit_close, range_w); directional tests (A for C1 and C2); earnings outcomes (5). One table of raw and adjusted p-values.

## Not done
- *Controls for days since designation*: designation timing is itself concentrated in spring and collinear with the pattern of interest; the warned-since-January sample addresses it.
- *Order-book measures*: no data. Text no longer claims that investors could not trade.
