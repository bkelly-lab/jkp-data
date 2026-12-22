# DHS behavioral factors: methodology

`gen_dhs_data` (src/jkp/data/aux_functions.py) builds the two behavioral factors
of Daniel, Hirshleifer and Sun for every country, monthly and daily: FIN, the
long-horizon financing factor, which buys low and sells high share issuers, and
PEAD, the short-horizon post-earnings-announcement drift factor, which buys
stocks with high and sells stocks with low returns around their latest earnings
announcement. This note lists the rules the code follows: first those taken
from the authors' paper and their SAS code (see References), then the rules
where we depart from that code, and then the implementation choices we made in
applying it to this data set and to countries outside the US.

The factors are built from JKP, the Jensen, Kelly and Pedersen data set this
repository produces. `world_msf` and `world_dsf` are its monthly and daily stock
files, `world_data_prelim` its monthly characteristics before the accounting
merge, and column names such as `be_x` (book equity), `csho_gr1` (growth in
split-adjusted shares outstanding), `eqnpo_60m` (60-month net equity payout) and
`abr` (earnings announcement return, defined under "PEAD signal" below) are its
characteristics.

## References

- Daniel, Hirshleifer and Sun (2020), "Short- and long-horizon behavioral
  factors", Review of Financial Studies 33(4), 1673-1736.
- The authors' SAS code (Lin Sun, version of March 2026), which the rules below
  follow where the paper leaves a choice open.

## Output

Two files in `interim/`, one row per country and period, returns as decimals:

| File | Key | Columns |
|---|---|---|
| `dhs_factors_monthly.parquet` | `excntry`, `eom` | `fin_dhs`, `pead_dhs` |
| `dhs_factors_daily.parquet` | `excntry`, `date` | `fin_dhs`, `pead_dhs` |

`fin_dhs` is the average return of the two low-issuance portfolios minus that of
the two high-issuance ones, (SL + BL)/2 - (SH + BH)/2, where S and B are small
and big stocks and L and H low and high issuance. `pead_dhs` is high minus low
announcement return, (SH + BH)/2 - (SL + BL)/2. The files do not hold the market
factor of the authors' three-factor model.

## Structure

One code path serves every country. The functions appear in build order in
aux_functions.py:

1. `build_announcement_dates` and `compute_announcement_returns`, pipeline steps
   run from main.py before `gen_dhs_data`, write
   `interim/announcement_return.parquet`, which holds JKP's `abr`
   characteristic. `compute_announcement_returns` links the announcements to
   securities (`link_announcements_to_securities`), computes `abr` per
   announcement (`compute_abr_by_announcement`) and carries it forward by month.
   The HXZ q-factors (documentation/hxz_factors.md) use the same announcement
   dates.
2. `build_dhs_panel` builds the monthly stock panel.
3. `compute_dhs_issuance_characteristics` builds the two FIN signals from the
   reports (`select_dhs_reports`), their link to securities
   (`link_dhs_reports_to_securities`) and IR (`compute_dhs_ir`), and
   `compute_dhs_pead_signal` the PEAD signal, the `abr` of the month before the
   holding month.
4. `assign_dhs_fin_portfolios` and `assign_dhs_pead_portfolios` form the FIN and
   PEAD portfolios.
5. `build_dhs_return_data` holds them with their returns and weights each month;
   the shared `build_daily_return_data` gives their daily rows.
6. `compute_dhs_factor_returns` turns the 12 portfolio returns (6 per factor)
   into the two factors, monthly and daily.

The stock universe, the size median, the breakpoint and portfolio-assignment
helpers, the value-weighted portfolio returns and the daily return data are
shared with the Fama-French builder (documentation/ff_factors.md); the financial
screen (`is_financial`) and the Compustat Global fallback
(`global_filer_fallback`) with the HXZ builder.

## Rules from Daniel, Hirshleifer and Sun

- **Sort:** each factor sorts stocks independently into 2 size groups and 3
  signal groups, 6 portfolios. FIN is sorted each June and held from July to
  June; PEAD is sorted at the end of every month and held the next month.
- **Size:** a stock is big when its ME (price times shares outstanding) is above
  the size median, small otherwise. FIN uses the June ME, PEAD the ME at the end
  of the previous month. A stock without that ME is not sorted, as in the
  Fama-French and HXZ builders.
- **Size median, US:** the Fama-French builder's: the median ME of NYSE
  companies, each company's ME summed over its share classes, with financial
  firms included and the Fama-French breakpoint screens applied (SIC 6799 and
  NAICS 5259 and 523910 excluded, a price on the month's last trading day
  required). Each share class is compared with this median by its own ME. The
  authors' code also takes the size median from French's NYSE ME breakpoints.
- **Signal breakpoints, US:** NS, IR and abr breakpoints come from a different
  pool than the size median: NYSE share classes that are not financial firms and
  have an ME (so a price on the month's last trading day; see stale prices
  below), without the Fama-French SIC and NAICS screens. The authors' code
  likewise drops SIC 6000-6999 before it sets the NYSE breakpoints.
- **FIN signals:** two measures of share issuance, for the sort of June t.
  - NS, net share issuance: log(1 + `csho_gr1`), the log change in
    split-adjusted shares outstanding over the fiscal year ending in calendar
    year t-1. A stock with NS of exactly zero has no NS. Among the stocks in the
    breakpoint pool, low issuance is NS at or below the median of the negative
    values and high issuance NS above the 70th percentile of the positive values
    (`DHS_NS_NEG_BREAKPOINT`, `DHS_NS_POS_BREAKPOINT`); the rest is middle.
  - IR, composite issuance: minus JKP's `eqnpo_60m` in June t, so that high IR
    means high issuance. `eqnpo_60m` is the five-year change in log market
    equity not explained by the stock's returns. Low at or below the pool's 20th
    percentile, high above its 80th (`DHS_QUINTILE_BREAKPOINTS`).
  - Book equity screen: NS is null when `be_x` of fiscal year t-2 is missing or
    negative, IR when `be_x` of fiscal year t-1 is.
  - A stock is high issuance when one signal is high and the other high or
    missing, low likewise, and middle otherwise. A stock with neither signal is
    not sorted.
- **PEAD signal:** `abr` at the end of the previous month: the stock's return
  minus its country's value-weighted market return, summed from two days before
  to one day after its latest earnings announcement (Compustat `rdq` in the
  US), from at least `ABR_MIN_DAYS` (2) daily returns. An announcement whose
  window ends after its month end gives no value. Low at or below the pool's
  20th percentile, high above its 80th (`DHS_QUINTILE_BREAKPOINTS`). A stock has
  no signal when the holding month is more than 6 months after the end of the
  announced fiscal quarter.
- **US sample for IR:** a return in each of the 60 calendar months up to the
  June.
- **Breakpoints, US:** NYSE stocks.
- **Exclusions:** financial firms (US: SIC 6000-6999), and stock-months without
  a return or a positive ME (we apply the ME screen at formation; see below).
- **Weights:** value weights, ME at the end of month t-1, rebalanced monthly.

## Departures from the authors' code

The first five rules remove information that is not known when the portfolio
is formed. The others carry the latest fiscal period instead of the latest
announcement, count a shared announcement window once, and extend the authors'
weekday calendar to markets with other trading weeks.

- **Breakpoint stocks at formation, every country.** The authors take the
  breakpoint stocks (NYSE in the US) from the rows of the first month the
  portfolio is held: July for FIN, the holding month for PEAD. A stock that
  leaves NYSE during July, or has no July return because it delisted at the end
  of June, is therefore left out of breakpoints that were set at the end of
  June. We take the breakpoint stocks from the formation month's rows: June for
  FIN, the previous month for PEAD, with their exchange, financial status and
  signal then.
- **Financial screen at formation, every country.** The authors drop a stock in
  each holding month in which it is financial. FIN drops the stocks that were
  financial in the June of formation, by the industry code of the stock's latest
  `world_msf` month up to that June (a stock whose code is missing that month
  counts as non-financial; the holding month's code is used when the stock has
  no such month); PEAD drops those that were financial at the end of the previous month.
- **ME screen at formation, every country.** The authors keep a stock-month
  only if it has a return and a positive ME at the end of that month, and take
  the weight from the previous kept month. A stock that delists during month t,
  and so has no price at the end of t, loses its month-t return, delisting
  return included; a stock with no return in t-1 loses its weight in t. We
  require a positive ME at the end of month t-1, which sets the weight, and keep
  the month-t return of every stock held.
- **US IR without the next report.** The authors also require the stock's
  Compustat report for the fiscal year ending in calendar year t, which is
  usually filed the following spring, so firms that delist before then drop out
  of the June t sort. We require only the report of fiscal year t-1, which
  supplies the book equity of the IR screen.
- **Age of `abr` from what is known at formation.** The authors measure the age
  of the signal from the latest announcement up to the end of the holding
  month, so an announcement during the holding month can keep a stock in PEAD.
  We use only announcements made by the end of the previous month.
- **Latest fiscal period.** The authors' code carries the stock's latest
  announcement, whatever its fiscal period, and of two announcements in one
  month keeps one, chosen by row order. We carry the announcement of the latest
  fiscal period announced so far, as JKP's accounting characteristics do, so a
  later announcement of an earlier period does not replace it.
- **Several quarters announced on the same day.** The announcement counts once
  and its age runs from the latest quarter end. The authors' code joins the
  window's returns once per quarter, which multiplies both their count and
  their sum. Their check of 2 to 4 returns then drops the announcement, or keeps
  it at a multiple of its value. In the US, 1,803 announcements cover several
  quarters and have at least 2 returns (against 1.93 million covering one); their
  code drops 1,795 of them and keeps 8, each at twice its value.
- **`abr` window days.** The authors count weekdays. We count the days of each
  country's calendar: the days of the week on which it has a market return in
  more than half of the year's weeks (`ABR_REGULAR_DAY_SHARE`, 0.5), holidays
  included, plus any other day with a market return. For a Monday-to-Friday
  market these are the weekdays; a Sunday-to-Thursday market counts those days.
  The calendar has 766,070 country-days at 0.5; a share of 0.3 adds 7,494 and
  a share of 0.7 removes 5,965.

Two rules of the authors' code are kept where we considered changing them: the
size median is the NYSE company-level median, while each share class is sorted
by its own ME; and an announcement without an `abr` (too few returns, or a
window that ends after its month) is ignored, so the stock keeps its previous
announcement's value until that value's age limit.

## Implementation choices

- **Universe:** the Fama-French builder's universe (`load_factor_universe`): in the
  US, CRSP CIZ common shares of US companies on NYSE, AMEX and NASDAQ;
  elsewhere, JKP's main sample. A stock is in the sample for a month if it was
  in the sample at the start or the end of that month, so a stock that leaves its
  exchange during the month keeps that month's return. A month's return is held
  only when the stock was in the sample at the start of the month
  (`in_sample_at_start`); a month in the sample only at its end serves the sorts.
- **Unit:** the security (in the US the share class, CRSP permno), sorted and
  weighted by its own ME. In the US, a Compustat report reaches the securities
  that carry its gvkey in `world_msf` at its fiscal year end.
- **Start:** `DHS_FIRST_YEAR`, the first year of the panel in every country and,
  in the US, of the Compustat fiscal years and the 60 months of IR returns. The
  default, 1925, precedes CRSP's first month, so it keeps JKP's full history. Set to 1966, it reproduces the
  authors' data, whose CRSP download starts then, so the first US IR is in June
  1971; our comparisons with the authors use 1966.
- **Returns:** JKP's `world_msf` and `world_dsf`, so US returns include CRSP's
  delisting return. Outside the US, a monthly return that covers more than one
  calendar month is not used.
- **Stale prices, US:** a monthly row whose CRSP price is from before the month's
  last trading day keeps its return but has no ME, as in the Fama-French and HXZ
  factors. It does not set breakpoints, a FIN stock whose June price is stale is
  not sorted that year, and the stock has no weight, so no PEAD sort, the next
  month. The authors' code uses CRSP's ME without a check on the price date.
- **Financial firms outside the US:** the first classification present: NAICS
  sectors 52 and 53, else SIC 6000-6999, else GICS sectors 40 and 60. A stock
  with no code counts as non-financial.
- **Breakpoints outside the US:** each country's own, set by JKP's small, large
  and mega stocks (`size_grp`). Micro and nano caps are sorted but do not set
  breakpoints. The size median is the Fama-French builder's over these stocks,
  financial firms included; the NS, IR and abr breakpoints leave financial firms
  out.
- **Signals outside the US:** NS from the report of fiscal year t-1 of the
  stock's company: the gvkey on the stock's June t row, as in the Fama-French
  and HXZ sorts, else the gvkey on its row in the fiscal year-end month; IR is `eqnpo_60m` in June without the 60-return
  requirement. A report announced after June 30 of year t, the earliest
  Compustat or IBES date for its fiscal period (as for the HXZ Roe outside the
  US and the Fama-French sorts), is not known at the June t sort. An earlier
  record of the same calendar year that was public by June, as after a change of
  fiscal year end, takes its place, as in the Fama-French sorts; without one,
  the stock has neither signal that year. A report without an announcement date counts as known, as the June t /
  fiscal year t-1 convention assumes. In the US the convention is kept as the
  authors apply it: 0.1% of sorted US stock-years have a report announced after
  June 30, against 2.4% outside the US. `abr` uses, for each fiscal period, the
  earliest of the IBES announcement date (`anndats`) of quarterly, semiannual and
  annual reports and the Compustat North America `rdq` (which covers Canada), the
  same dates as the HXZ Roe outside the US; a semiannual report's value lasts until 9
  months after its period end and an annual one's until 15
  (`ABR_MAX_AGE_MONTHS`), so that the value stays available until the next
  report is due. A Compustat report's periodicity is its `rp` (Q quarterly, SA
  semiannual), and when both sources give the same date the longer limit
  applies.
- **US securities without CRSP data:** not in the DHS panel, so never sorted,
  but they get signals under the US rules. Where a US rule gives a signal no
  value and the firm's report under the rules outside the US is from Compustat
  Global (a firm filing outside North America), the security takes the signal
  under the rules outside the US. CRSP securities take only the US rules.
- **Announcement dates, every country:** a date more than 12 months after the
  period end (`ANNOUNCEMENT_MAX_LAG_MONTHS`) counts as no date, in `abr` and in
  the FIN rule above, as in the Fama-French and HXZ factors. Such dates come
  almost all from IBES and often fall after the firm had already announced a
  later period. A date in the month of the period end or before it also counts
  as no date. A comment in the authors' code requires the date to be after the
  period end, but the code applies no such filter.
- **Gaps in daily returns, every country:** a daily return more than
  `ABR_MAX_RET_LAG_DAYS` (5) days after the stock's previous return covers days
  outside the `abr` window and is not used.
- **Minimums, every country, the US included:** at least
  `FACTOR_MIN_STOCKS_BP` (10) stocks in the breakpoint pool to set a breakpoint
  and `FACTOR_MIN_STOCKS_PF` (3) stocks for a portfolio return. A factor is null
  in a month in which any of the four portfolios that enter it is null.
- **Daily factors** hold the monthly portfolios (`build_daily_return_data`, as
  in the Fama-French builder). A stock held in month t is held on every trading
  day of its country that month, at its monthly weight grown by its daily
  returns since the start of the month, and earns 0 on a day without a return.
  The daily portfolio returns therefore compound to the monthly ones, except
  where a held stock has no daily returns for part of the month.
