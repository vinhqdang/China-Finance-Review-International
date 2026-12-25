# Implementation notes

All scripts live in `code/`, run from the repo root, cache raw responses in `data/raw/` (git-ignored), and write processed data to `data/` and tables (CSV) to `results/`. Requests: at most 6 concurrent, retry with back-off, resumable. No fabricated or imputed values: a failed download is logged to `data/failed.csv`.

Sources
1. Stock list incl. delisted: http://www.cninfo.com.cn/new/data/szse_stock.json (code, orgId; category A股).
   Main: 600,601,603,605,000,001,002,003. Growth: 300,301,302,688,689.
2. ST announcements: POST http://www.cninfo.com.cn/new/hisAnnouncement/query, category=category_tbclts_szsh, column=szse (returns both exchanges), pageSize 30, tabName=fulltext. announcementTime is ms epoch (use Asia/Shanghai date). `secName` is the name AT THE TIME of the announcement. Query in windows of at most one month, 2023-01 to 2026-12, because paging may cap; compare rows with totalAnnouncement.
3. Daily bars: https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param=sh600519,day,2024-12-01,2026-12-25,640,   (last field empty = raw, `qfq` = forward adjusted; result keys `day` / `qfqday`). It returns the last 640 bars up to the end date. Row: date, open, close, high, low, volume (lots), {event dict, non-empty on ex-dates}, turnover %, amount (10k CNY), ...
4. 30-minute bars: https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData?symbol=sz002005&scale=30&ma=no&datalen=1970 (max 1970, about Dec 2025 onwards; raw prices). Only for the matched sample. Keep to 4 concurrent and stop/back off on HTTP 456.

ST spells
Build per code a dated status timeline from secName (ST, *ST, 退, or none; strip XD/XR/DR/N prefixes) and titles. Status change announcements ("实施...风险警示", "撤销...风险警示" with 停牌/停复牌) are published on the suspension day D; the new status applies from the first trading bar after D. secName at D is still the old name. Titles that are progress reports, "可能被实施", "申请撤销" or "提示性" are not changes. Where secName before and after disagree but no change title exists, date the change at the first bar after the last old-name announcement and flag it. For codes with an ambiguous timeline query the full announcement list for that stock (no category) to pin the name change.
Validation, to be written to results/st_validation.csv: (a) before 6 July 2026 on main-board ST days, share of days with |ret| > 5.5% (should be near 0) and share of hits exactly at round(prev*1.05,2)/round(prev*0.95,2); (b) for non-ST main-board days share with |ret| > 10.5% (new listings excluded: drop first 60 bars after listing); (c) the number of main-board ST stocks on 3 July 2026 against press counts of 150-157 (69-70 Shanghai, 81-84 Shenzhen).

Panel
prev close = previous raw close; on ex-dates use the qfq return and set the limit variables to missing. Limit price = round-half-up(prev*(1±L), 2); L = 5% for MT before 6 July 2026, 10% after; 10% MC; 20% growth. ret in log points x100; range = 100*ln(H/L). Amihud = |ret %| / amount in million CNY, log(1e-6 floor avoided: drop zero-amount days). Winsorise continuous outcomes at 1/99% within year for regressions; report unwinsorised as a check.
Float market value = amount/turnover.

Regressions: pyfixest feols. Save every table with coef, se, t, p, N, clusters.
