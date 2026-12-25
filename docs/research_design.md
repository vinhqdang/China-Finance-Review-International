# Research design (fixed before any outcome was analysed)

Working title: Does a wider price limit create volatility or bring it forward? Evidence from China's 2026 reform of risk-warning stocks

## Setting
On 6 July 2026 the Shanghai and Shenzhen exchanges widened the daily price limit of main-board risk-warning (ST and *ST) stocks from 5% to 10%. Consultation 27 June 2025 and 10 April 2026; final rules 24 April 2026. ST stocks on ChiNext and STAR kept their 20% limit. On the same day after-hours fixed-price trading was extended to main-board stocks (ST and non-ST; ChiNext/STAR already had it), so a simple before/after or main-ST versus ChiNext/STAR-ST contrast is confounded and a triple difference is needed.

## Groups (status frozen at the close of 3 July 2026)
- MT main-board ST; MC main-board never ST since 1 Jan 2025
- GT ChiNext/STAR ST; GC ChiNext/STAR never ST since 1 Jan 2025
Beijing exchange and B shares excluded. MC and GC enter as 5:1 nearest-neighbour matches (without replacement, within MAIN/GROWTH, Mahalanobis distance on pre-period means of log float market value, log price, log turnover, log high-low range). Matching window: 5 Jan to 9 Apr 2026.
ST stock-days before the event count only when the stock was already ST that day. Days in a delisting-arrangement period (name contains 退) are dropped. Stocks delisted later remain until their last day. Status is not updated after 3 July (intention to treat).

## Sample windows
Main: 5 Jan 2026 to 24 Dec 2026. Post = date >= 6 July 2026. Placebo year: 6 Jan 2025 to 24 Dec 2025, pseudo-event 7 July 2025, status frozen 4 July 2025.

## Hypotheses and tests
Model A: y_it = b (ST_i x Main_i x Post_t) + stock FE + Main x date FE + ST x date FE + e; SE clustered by stock and date.
- H1 Short-horizon volatility rises: |ret|, ln(H/L), 30-minute realised volatility.
- H2 Timing versus creation: stock-by-period log variance of overlapping k-day returns, k = 1,2,3,5,10,20. Timing predicts the triple difference decays towards zero in k; creation predicts it stays. Stock-level bootstrap for the k=1 minus k=10 and k=20 contrast.
- H3 Delayed price discovery: event = |close-to-close return| >= 4.9%, same criterion for every group and period. Outcome: sign x next overnight return, sign x next-day return, sign x cumulative return t+1..t+5. Timing predicts less continuation after the reform for MT.
- H4 Magnet at the old limit: 30-minute bars, first bar of the day whose close is 3.0-4.5% from the previous close; outcome = |move| reaches 4.9% later that day. A magnet at 5% predicts a fall for MT relative to other groups.
- H5 Trading interference and liquidity: log turnover, log Amihud, zero-range (locked) days, share of days touching or closing at the applicable limit.
Heterogeneity: *ST versus ST; terciles of pre-period limit frequency; up versus down.

## Validity
Weekly event study; placebo year 2025; drop 10 Apr to 3 July 2026 (anticipation); full unmatched controls; MT versus MC and MT versus GT double differences; permutation of the Main label among ST stocks (1,000 draws); clean window excluding stocks whose ST status changed within the period. All pre-specified results are reported whatever their sign or significance; anything added later is labelled exploratory.
