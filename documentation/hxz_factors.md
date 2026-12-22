# HXZ q-factors: methodology

`gen_hxz_data` (src/jkp/data/aux_functions.py) builds the size, investment and
profitability factors of the q-factor model of Hou, Xue and Zhang for every
country, monthly and daily. This note lists the rules the code follows: first
those taken from Hou, Xue and Zhang, then the implementation choices we made in
applying them to this data set and to countries outside the US.

The factors are built from JKP, the Jensen, Kelly and Pedersen data set this
repository produces. `world_msf` and `world_dsf` are its monthly and daily stock
files, and column names such as `be_x` (book equity) and `at_gr1` (asset growth)
are its characteristics.

## References

- Hou, Xue and Zhang (2015), "Digesting anomalies: An investment approach",
  Review of Financial Studies 28(3), 650-705.
- Hou, Mo, Xue and Zhang (2019), "Which factors?", Review of Finance 23(1), 1-35,
  which extends the q-factors back to January 1967.
- Hou, Xue and Zhang (2020), "Replicating anomalies", Review of Financial
  Studies 33(5), 2019-2133, which scales annual variables by one-year-lagged
  book equity.
- Hou, Xue and Zhang (2026), "Technical Document: Factors", July 2026, which
  describes the construction of the published q-factor series.
- The published q-factor series: https://global-q.org

## Output

Two files in `interim/`, one row per country and period, returns as decimals:

| File | Key | Columns |
|---|---|---|
| `hxz_factors_monthly.parquet` | `excntry`, `eom` | `me_hxz`, `ia_hxz`, `roe_hxz` |
| `hxz_factors_daily.parquet` | `excntry`, `date` | `me_hxz`, `ia_hxz`, `roe_hxz` |

`me_hxz` is the average return of the 9 small portfolios minus that of the 9
big ones; `ia_hxz` is low minus high I/A and `roe_hxz` high minus low Roe, each
the average of 6 portfolios minus the average of 6. The files hold neither the
market factor nor the expected-growth factor of the q5 model.

## Structure

One code path serves every country. The functions appear in build order in
aux_functions.py:

1. `announcement_dates`, a pipeline step run from main.py before `gen_ff_data`,
   writes `interim/announcement_dates.parquet`. It holds the announcement date
   (`rdq`, null when missing) of every Compustat North America fiscal quarter,
   and the announcement date (`anndats`) of every IBES non-US quarterly,
   semi-annual and annual actual whose IBES ticker links to a Compustat gvkey.
   The link tries the SEDOL, then the CUSIP, then Compustat's IBES ticker
   (`ibtic`).
2. `build_hxz_panel` builds the monthly stock panel.
3. `compute_hxz_annual_characteristics` and `compute_hxz_roe_by_month` (with
   the US quarters of `compute_hxz_us_quarterly_roe`) build the I/A and Roe
   signals.
4. `assign_hxz_june_portfolios` forms the June size and I/A portfolios and
   `assign_hxz_roe_portfolios` the monthly Roe portfolios.
5. `build_hxz_return_data` attaches the portfolios and weights to the monthly
   returns, and the shared `build_daily_return_data` carries them to the daily
   returns.
6. `compute_hxz_factor_returns` turns the 18 portfolio returns into the
   factors, monthly and daily.

Rules that differ between the US and other countries are not separate code
paths: `load_factor_universe` sets them as row columns (`hxz_start`, alongside
FF's `bp_pool` and the others), and the later steps read the columns or the
row's country (`is_financial`, `global_filer_fallback`).

The stock universe, the breakpoint and portfolio-assignment helpers, the
value-weighted portfolio returns, the daily return data and the
announcement timing of reports (`report_windows`, also used by the SY builder)
are shared with the
Fama-French builder (documentation/ff_factors.md).

## Rules from Hou, Xue and Zhang

- **Sort:** stocks are sorted independently into 2 size groups, 3 I/A groups and
  3 Roe groups, 18 portfolios in all. Size and I/A are sorted each June and held
  from July to June; Roe is sorted every month.
- **Size:** the June market equity (ME, price times shares outstanding) of each
  stock; a stock at or below the median is small, the rest big.
- **I/A:** the annual change in total assets over lagged total assets, at the
  fiscal year ending in calendar year t-1, sorted in June t on its 30th and 70th
  percentiles.
- **Roe, US:** quarterly income before extraordinary items over book equity one
  quarter earlier (JKP's `niq_be`), sorted each month on its 30th and 70th
  percentiles. A quarter is used from the month after its announcement (`rdq`)
  while its quarter end is at most six months before the sort, so up to 7
  months after the quarter end (`HXZ_US_ROE_MAX_LAG_MONTHS`). The most recent
  usable quarter wins.
- **Roe, most recent report:** each month uses the most recently announced
  report. In the US, a quarter without a Roe still replaces the previous one, so
  the stock has no Roe until the next quarter. Outside the US, a report without
  a Roe is not a report: the previous one stays in force until it goes stale, as
  in the SY builder.
- **Listing, US:** a stock counts as listed on NYSE, AMEX or NASDAQ when CRSP
  marks its trading status active (`tradingstatusflg = 'A'`) and its trading
  regular way (`conditionaltype = 'RW'`) (technical document, footnote 1).
- **Breakpoints, US:** NYSE stocks.
- **Exclusions:** financial firms, and firms with negative book equity in the
  size and I/A sorts.
- **Weights:** value weights, ME at the end of month t-1, rebalanced monthly.
  Daily factors hold the monthly portfolios, weighted by each stock's ME at the
  end of the previous trading day (technical document).
- **Month-end price, US:** a CRSP monthly price from a day other than the
  month's last trading day is not used, so the stock has no ME that month and
  is not held the next month (technical document, footnote 3).
- **Start, US:** January 1972, as in Hou, Xue and Zhang (2015), whose start is
  set by the coverage of quarterly announcement dates and quarterly book equity.

## Implementation choices

- **Universe:** the Fama-French builder's universe (`load_factor_universe`): in the
  US, CRSP CIZ common shares of US companies on NYSE, AMEX and NASDAQ;
  elsewhere, JKP's main sample. As in the Fama-French factors, a stock-month is
  in the universe when the stock was in the sample at the end of that month or
  of the previous month, but its return is held only when the stock was in the
  sample at the end of the previous month (`in_sample_at_start`).
- **Unit, US:** the share class (CRSP permno), sorted and weighted by its own
  ME. A share class without its own Compustat link takes the I/A and Roe of its
  company (CRSP permco): those of the company's class with the largest ME that
  has them, June ME for I/A and the previous month's ME for Roe
  (`_hxz_us_class_fill`).
- **Returns:** JKP's `world_msf` and `world_dsf`, so US returns include CRSP's
  delisting return (-30% for a performance-related delisting without one).
  Outside the US, a monthly return that covers more than one calendar month,
  because the stock had no return in the months between, is not used.
- **Listing timing, US:** the listing condition is checked at the end of the
  month in which a portfolio is formed. A stock that fails it then has no ME and
  is outside the breakpoint pool that month, so it is not held the next month;
  a stock that fails it only later keeps its return for the month it is held.
- **Financial firms:** US: SIC 6000-6999. Elsewhere, the first classification
  present: NAICS sectors 52 and 53, else SIC 6000-6999, else GICS sectors 40
  and 60. A stock with no code counts as non-financial.
  The monthly Roe sort reads the classification at the end of the previous
  month, when it is formed; a stock without a row then is not sorted that
  month.
- **Breakpoints outside the US:** each country's own, set by JKP's small, large
  and mega stocks (`size_grp`). Micro and nano caps are assigned to portfolios
  but do not enter the breakpoint calculation. Financial firms never enter it.
- **Roe breakpoints, every country:** set each month by the stocks that were in
  the breakpoint pool (NYSE, or small, large and mega) at the end of the
  previous month, when the sort is formed.
- **Size median:** over the non-financial stocks that set the breakpoints (NYSE
  in the US, size_grp small, large or mega elsewhere) with ME > 0, whatever
  their book equity, in every country.
- **I/A:** JKP's `at_gr1` (total assets over total assets 12 months earlier,
  minus 1, in USD). A stock needs book equity > 0 and ME > 0. The I/A
  breakpoints count only stocks with an I/A toward the minimum below.
  Accounting records reach a security through the gvkey JKP attaches to it in
  `world_msf` on its June row, as in the Fama-French builder. In the US a stock
  also needs a `world_msf` row at the previous fiscal year-end, so a year
  before it traded, such as a pre-IPO year that Compustat backfilled, gives no
  I/A. Outside the US, as in the Fama-French builder, a fiscal year t-1 report
  announced after June 30 of year t is not known at the June sort and is not
  used, as if it were missing: an earlier record of the same fiscal year that
  was public by June, for example after a change of fiscal year-end, takes its
  place. A report without an announcement date is used.
  As with any missing report, the stock then has no book equity either, so it
  is in no HXZ portfolio from July t to June t+1.
  A report's announcement is the earliest date in `announcement_dates`
  (Compustat `rdq` or IBES `anndats`) for the period ending in the fiscal
  year-end month, after that month ends. A date more than 12 months after the
  fiscal year-end (`ANNOUNCEMENT_MAX_LAG_MONTHS`) counts as no date: beyond 12
  months the dates, almost all from IBES, stop thinning out and often fall
  after the firm had already announced a later period.
- **Two fiscal calendars, US:** when a firm changes its fiscal year-end and two
  calendars report the same quarter end, the established calendar's quarter
  counts, as in JKP's accounting data.
- **Roe outside the US:** quarterly and annual reports together, timed as
  Stambaugh and Yuan (2017) time them in the SY builder. Quarterly Roe is the US
  formula (quarterly income before extraordinary items over book equity 3 months
  earlier, from Compustat Global or North America) times 4
  (`QTR_TO_ANNUAL_SCALE`), so it is on the annual scale of the reports it is
  sorted with. A firm that reports semi-annually or annually has no book equity
  3 months before its period end, so it has no quarterly Roe and uses its annual
  reports. Annual Roe is net income over book equity 12 months earlier,
  following the one-year-lagged scaling of annual variables in Hou, Xue and
  Zhang (2020); it is null without a report exactly 12 months earlier, for
  example after a change of fiscal year-end. Either Roe is null when that book
  equity is not positive. When an annual and a quarterly report share a period
  end, the quarterly one is used. Each report is used from the month after its
  announcement (defined as for I/A above), or, without an announcement date,
  from the 4th month after its period end (`REPORT_FALLBACK_MONTHS`,
  3), until the firm's next report is usable: the most recently announced
  report is in force. A month more than the firm's reporting interval (the
  months since its previous report, at most 12) plus 3 months
  (`REPORT_STALE_EXTRA_MONTHS`) after the period end has no Roe.
- **Minimums, every country, the US included:** `FACTOR_MIN_STOCKS_BP` (10)
  stocks to set a breakpoint and `FACTOR_MIN_STOCKS_PF` (3) stocks for a
  portfolio return. A portfolio below the minimum drops out of its factor's
  average, so countries with few stocks still have factor returns.
- **Start:** the US series follows Hou, Xue and Zhang (2015) from 1972, so every
  Roe has an announcement date; the extension to 1967 of Hou, Mo, Xue and Zhang
  (2019) is not applied. Elsewhere the series start in January 1967 at the
  earliest (`HXZ_ROW_START`), each country when its data begin.
- **Daily factors** use the Fama-French builder's daily holdings
  (`build_daily_return_data`). A stock held in month t is held on every trading
  day of its country that month, earning 0 on a day without a return, with a
  return that spans several days kept whole. Its weight on the month's first
  trading day is its monthly weight, the ME at the end of the previous month.
  On a later day it is its `world_dsf` ME on the previous trading day; a day
  without a positive ME keeps the last one. The daily portfolio returns therefore
  compound to the monthly ones only approximately.
