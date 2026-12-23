# SY mispricing factors: methodology

`gen_sy_data` (src/jkp/data/aux_functions.py) builds the three factors of
Stambaugh and Yuan (2017) for every country, monthly and daily: SMB, the size
factor, and the two mispricing factors MGMT and PERF. It also writes each
stock's two mispricing scores, which are the published characteristics
`mispricing_mgmt` and `mispricing_perf`. This note lists the rules the code
follows: first those taken from Stambaugh and Yuan (SY), then the choices we
made to apply them to countries outside the US and to this data set. The
parameters at the end say for each number whether SY set it or we did.

The factors are built from JKP, the Jensen, Kelly and Pedersen data set this
repository produces. `world_msf` and `world_dsf` are its monthly and daily stock
files. Column names such as `at_gr1` (asset growth), `ret_12_1` (return from
month t-12 to t-2) and `eqnpo_12m` (12-month net equity payout) are its
characteristics.

## References

- Stambaugh and Yuan (2017), "Mispricing factors", Review of Financial Studies
  30(4), 1270-1315.

## Output

Three files in `interim/`:

| File | Key | Columns |
|---|---|---|
| `sy_factors_monthly.parquet` | `excntry`, `eom` | `smb_sy`, `mgmt_sy`, `perf_sy` |
| `sy_factors_daily.parquet` | `excntry`, `date` | `smb_sy`, `mgmt_sy`, `perf_sy` |
| `sy_scores.parquet` | `id`, `eom` | `mispricing_mgmt`, `mispricing_perf` |

Returns are decimals. In the factor files `smb_sy` is the return of the small
stocks minus that of the big stocks among those that are neither underpriced nor
overpriced on both scores. `mgmt_sy` and `perf_sy` are the average return of the
two low-score portfolios (underpriced stocks, small and big) minus that of the
two high-score portfolios (overpriced stocks). The files do not hold the market
factor.

The scores run from 1 to 100, and a high score means a stock looks overpriced.
They are not limited to the stocks that enter the factors: a stock has a score
whenever it has enough anomaly values and its country and month have enough
stocks in the ranking sample (see "Percentiles"). `sy_scores.parquet` is merged
into the characteristics as `mispricing_mgmt` and `mispricing_perf`.

A score dated month s uses only information known at the end of s, as every JKP
characteristic does. The portfolios of month t = s + 1 are sorted on the scores
dated s. The anomalies are described below by the month t whose return they
sort, so a score dated s holds the anomalies described for t = s + 1.

## Structure

One code path serves every country. The functions appear in build order in
aux_functions.py:

1. `load_sy_universe` reads the monthly stock rows with the returns,
   market equity and price the factors use, and `build_sy_panel` marks the
   ranking sample.
2. `compute_sy_anomalies` builds the 11 anomalies: `compute_sy_annual_anomalies`
   for the seven that come from annual reports, `compute_sy_market_anomalies`
   for momentum and composite issuance, and `compute_sy_announced_anomalies`
   (with JKP's `distress` characteristic from `compute_distress`, and
   `compute_sy_us_quarterly_roa` and `compute_sy_roa`) for distress and ROA. `compute_sy_percentiles` ranks each
   anomaly within its country and month, and `compute_sy_scores` averages the
   percentiles of each leg.
3. `assign_sy_portfolios` forms the 2x3 portfolios.
4. `build_sy_return_data` gives the monthly holdings with their weights, and
   `build_daily_return_data` (shared with the other factor builders) holds them
   on each trading day of the month.
5. `compute_sy_factor_returns` turns the holdings into the three factors,
   monthly and daily.

## Rules from Stambaugh and Yuan

- **Anomalies and legs:** 11 anomalies in two legs. The management leg has
  INVASSET, ACCRUAL_ADJ, COMPOSITE_ISSUE, NOA, ASSET_GROWTH and STOCK_ISSUE.
  The performance leg has DISTRESS, OSCORE, MOMENTUM, GP_ADJ and ROA.
- **Direction:** an anomaly is ranked so that a high percentile means
  overpriced. MOMENTUM, GP_ADJ and ROA, for which a high value means
  underpriced, are ranked on the negated value.
- **Ranking sample, US:** for the scores dated s, the stocks in SY's universe in
  month s with a positive ME and a price above $5 at the end of s. Percentiles
  are computed from this sample only. SY rank instead the stocks that the
  portfolios of t = s + 1 hold, which needs a return in t; a score published at s
  cannot depend on month t. Over 1963–2024 this changes the US factors' annualized
  means by at most 0.06 percentage points in a decade, and the monthly factors
  correlate at 1.000 with SY's ranking.
- **Percentiles:** for each anomaly, country and month, the 99 discrete
  breakpoints of the sample's values: breakpoint k is the ceil(n k / 100)-th
  smallest of the n sample values. A stock's percentile is 1 plus the number of
  breakpoints at or below its value, which is 1 + min(99, floor(100 c / n)) where
  c is the number of sample values at or below it. A value outside the sample,
  such as a stock priced at $5 or less, is placed into the sample's breakpoints
  in the same way. A month with fewer than 30 sample values for an anomaly gives
  no percentiles for it.
- **Scores:** a stock's score in a leg is the mean of its percentiles in that
  leg, if it has at least 3 of them.
- **Sort:** each leg is sorted on its own, in each month, into 2 size groups
  and 3 score groups. Both breakpoints are taken per leg, over the stocks in the
  portfolio sample with a score in that leg, as in SY's code. Size is the ME at the
  end of the previous month, split at the median of those stocks that were on NYSE
  at the end of that previous month. The score is split at the 20th and 80th
  percentiles of all of them (outside the US, see "Breakpoints, ex US"). Both cut-offs are discrete
  quantiles, as in the percentiles above. A stock is small below the median and
  big at or above it, and has a low score below the 20th percentile and a high
  one at or above the 80th.
- **SMB:** the stocks in the middle score group (20th to 80th percentile) of
  both legs, split into small and big by the same size groups. SMB is the
  return of the small stocks minus that of the big stocks.
- **Weights:** value weights, ME at the end of the previous month. Portfolios
  are rebalanced monthly.
- **Minimum portfolio size, US:** 10 stocks with a return in the period.
- **Start:** January 1963, SY's first factor month.
- **Annual anomalies:** a fiscal year's report sorts the 12 months from the 5th
  to the 16th after its fiscal year end (`SY_LAG_M` = 4 months of lag). The
  latest report wins, and ties go to the lowest gvkey. A report reaches the
  securities that carry its gvkey on their `world_msf` row of the fiscal
  year-end month, as SY link reports at the report date; a security listed
  after that month gets the firm's next report. Each anomaly is read from one
  JKP annual characteristic:

  | Anomaly | JKP characteristic | Leg |
  |---|---|---|
  | ACCRUAL_ADJ | `acc_at` | management |
  | ASSET_GROWTH | `at_gr1` | management |
  | INVASSET | `ppeinv_gr1a` | management |
  | NOA | `noai_at` | management |
  | STOCK_ISSUE | log(1 + `csho_c_gr1`) | management |
  | OSCORE | `o_score` | performance |
  | GP_ADJ | `gp_at` (negated) | performance |

- **Report screens, US:** a US value is kept only when SY's coverage holds.
  The screens are rules about the value, like a zero denominator: they apply to
  every US CRSP security, in the factor or not, and do not decide which stocks
  enter the factor.
  - ACCRUAL_ADJ: act, che, lct, dlc and txp reported this year and 12 months
    earlier (on the monthly grid of `acc_std_ann`), dp reported, and total assets
    above zero in both years.
  - ASSET_GROWTH, INVASSET, NOA and STOCK_ISSUE: a CRSP security linked to the
    gvkey in the fiscal year-end month has a linked report 12 months earlier.
  - OSCORE: act and lct reported, and the link rule above.
  - GP_ADJ: none.
- **MOMENTUM:** `ret_12_1` of the previous month (t-1). A US CRSP stock needs a
  return in each of the 11 months of the window, with no gap, as SY do.
- **COMPOSITE_ISSUE:** minus `eqnpo_12m` of month t-5.
- **Announcement timing:** a report is used from the month after its
  announcement month. A report without an announcement date, or with one not
  after its period end, counts as announced at the end of the third month after
  the period end (`REPORT_FALLBACK_MONTHS`). The US announcement date is the earliest
  Compustat `rdq` of the fiscal quarter. The report is used until the month
  before the firm's next report becomes usable; the firm's last report is used
  until the month before the end of the calendar quarter after its first month.
- **ROA, US:** JKP's quarterly `niq_at` (quarterly net income over total assets
  three months earlier) on the announcement timing above, from Compustat's
  quarterly file with the standard North America filter. A quarter needs a
  previous quarter less than 6 months earlier (`SY_ROA_MAX_QTR_GAP_M`) and
  nonzero total assets in the quarter three months before. Where quarters
  overlap, the one with the latest period end wins.
- **DISTRESS:** JKP's published `distress` characteristic, the Campbell,
  Hilscher and Szilagyi (2008) failure score (S&P 500 market inputs, daily
  volatility, fills and winsorization within each country and month), whose
  four accounting inputs (net income, total liabilities and cash over the
  market value of total assets, and market-to-book) are on the announcement
  timing above. The market inputs are those of the firm's primary security.
  Each security takes the score under the rule of its own country: the US rule
  (Compustat North America quarterly reports and their rdq) for a US listing,
  the ex-US rule otherwise, so a firm listed in and outside the US has two
  scores. The country means and winsorization bounds use one row per firm,
  under the rule of its primary security's country.
  A security uses the score only if it carried the firm's gvkey in the
  period-end month of the report in force, as for ROA and the annual
  anomalies. The stock needs
  12 months of history (`SY_DISTRESS_MIN_SEC_MONTHS`), the months its excess
  returns average over.
  In a month in which the stock is in the universe, the history is the run of
  consecutive universe months up to that month, as SY's code starts a security's
  history when it enters its sample. The universe is the SY universe for CRSP
  securities and JKP's main sample for the others.
- **Universe, US:** ordinary common shares of US-incorporated corporations on
  NYSE, AMEX or NASDAQ, regular way and actively trading, from CRSP's CIZ
  files; this is the legacy share code 10 and 11 and exchange code 1, 2 and 3
  screen. The sample starts with CRSP. A month needs a positive ME, a price and
  a return.
- **Listing timing:** the universe is the Fama-French factors' one
  (`load_factor_universe`): a stock-month is kept when the listing conditions (US:
  common share, US-incorporated, NYSE, AMEX or NASDAQ; ex US: JKP's main
  sample) hold at the start or the end of the month, so a stock that delists
  mid-month keeps that month's return. The return is held only when the
  conditions held at the start of the month (`in_sample_at_start`), since those
  at its end are not known when the portfolio is formed; a month in the sample
  only at its end serves the rankings and breakpoints. In the US, active and
  regular-way trading is required at the month end, as CIZ reports it there.
- **Stale prices (US):** as in the FF, HXZ and DHS factors, a CRSP row priced
  before the month's last trading day (`last_day_prc` false) has no ME and no
  price. It is not in SY's universe that month, so it is not ranked or sorted
  and gets no weight. Outside the US nothing changes.
- **Screens at formation:** the portfolios of month t hold the stocks that were
  in SY's universe at the end of t-1 (in the US: active and regular-way trading,
  a price, a return and a positive ME then, and a price above $5), and keep
  their month-t return, a delisting return included. A stock that delists or
  loses its price during t is not dropped from t with information from after
  the sort; a stock with no return in t is left out of that month's returns.

## Choices for countries outside the US and for this data set

- **Returns, ME and price, US:** JKP's (`world_msf`, `world_dsf`), not CRSP's
  raw `mthret`, `mthcap` and `mthprc` that SY use. JKP's CRSP returns include
  delisting returns, and a delisting without one gets -30%; JKP's ME is price
  times shares outstanding. Every country thus uses the same series.
- **Universe, ex US:** JKP's main sample from January 1963: common shares, the
  primary security of the firm, main observations on the main exchange. Returns
  and ME are those of `world_msf` and `world_dsf`. A monthly return that spans a
  gap (`ret_lag_dif` other than 1) is null.
- **Ranking sample, ex US:** instead of the $5 price screen, the sample
  excludes stocks that are nano caps (JKP's `size_grp`) at the end of s. The
  portfolios hold stocks that were not nano caps at the end of the previous
  month; their lagged ME, price and size group are those of the previous
  calendar month, so a stock returning after a gap waits a month.
- **Minimums, ex US:** at least 10 sample values for an anomaly's percentiles
  and at least 3 stocks with a return in a portfolio, against SY's 30 and 10.
- **Breakpoints, ex US:** both the size median and the 20th and 80th score
  percentiles are taken over the leg's scored stocks in the portfolio sample that
  were small, large or mega caps (JKP's `size_grp`) at the end of the previous
  month (`SY_EXUS_SIZE_POOL_GRPS`), the Fama-French factors' breakpoint pool
  outside the US. Micro caps are held and sorted against these breakpoints but do
  not set them. The US uses NYSE stocks for the median and all scored stocks for
  the score cutoffs, as SY. A country-month without a pool stock has no
  breakpoints and no factors. This is a deliberate departure to keep coverage.
  With micro caps excluded from the size median but setting the score cutoffs,
  the big high-score portfolio often held fewer than 3 stocks and the whole month
  was dropped: 25 countries outside the US had at least 120 months of factors.
  Taking both breakpoints from one pool gives 33, and matches the FF, HXZ and DHS
  factors, whose characteristic and size breakpoints share a pool.
- **Annual anomaly timing, ex US:** a report sorts no earlier than the month
  after its announcement (the announcement dates below), and otherwise from the
  5th month after its fiscal year end, as in the US; a report without an
  announcement date keeps the 5th month. Its last month stays the 16th, so a
  report is not sorted on before it is public. The FF, HXZ and DHS
  factors likewise use outside the US only the reports announced by their June
  sort.
- **Annual anomalies outside US CRSP:** ex US and for US securities from
  Compustat, the link is the US CRSP one (and the timing too, except for the
  announcement rule above outside the US), but SY's screens on
  report items do not apply: the values are JKP's, with its fallbacks for
  missing items. These US securities are never in SY's universe; they have
  scores, placed into the US breakpoints, but are not in the factors.
- **MOMENTUM and COMPOSITE_ISSUE, ex US:** read from the stock's row of the
  source month whether or not the stock is in the SY universe then, as in the
  US. The 11-return rule applies to US CRSP stocks only.
- **Announcement dates, ex US:** the date FF, HXZ and DHS use: the earliest
  date from any source (IBES, or Compustat's rdq for firms in Compustat North
  America) for a period ending in the month of the report, ignored when more
  than 12 months after the period end (`ANNOUNCEMENT_MAX_LAG_MONTHS`). Without
  one, a report counts as announced at the end of the third month after its
  period end.
- **ROA, ex US:** quarterly `niq_at` times 4 (`QTR_TO_ANNUAL_SCALE`) and annual
  `ni_atl1` share the announcement windows: the most recently announced report
  with a value is in force (a report without one, such as a half-year report or
  a Japanese Q1 to Q3 report with no quarterly net income, leaves the previous
  value in place), and for the same period end the quarterly one. A security takes
  the report in force for the gvkey on its row that month, if it carried that
  gvkey in the month of the report's period end, as for DISTRESS. The factor 4 puts quarterly values on the annual scale.
- **DISTRESS, ex US:** annual reports fill in where they are fresher than the
  quarterly one or there is no quarterly report.
- **US securities of Compustat Global filers:** a US security without CRSP data
  (an ADR or OTC line from Compustat) whose firm files outside North America
  has no Compustat North America quarterly report, so the US rule gives it no
  DISTRESS or ROA. Where the US rule gives no value and the firm's report in
  force under the ex-US rule is from Compustat Global, the security takes the
  ex-US value: the firm's ex-US-rule DISTRESS, and the ex-US ROA divided by 4
  (`QTR_TO_ANNUAL_SCALE`) to the US quarterly scale. A US value that exists is
  never replaced, and CRSP securities always keep the US rule, so the US
  factors are unaffected.
- **Stale reports:** a value read through the announcement timing is dropped
  once more than the firm's reporting interval plus 3 months
  (`REPORT_STALE_EXTRA_MONTHS`) have passed since the period end. The reporting interval
  is the number of months since the firm's previous report, at most 12; for a
  first report it is 3 for a quarterly report and 12 for an annual one. This
  applies to DISTRESS in every country and to ex-US ROA, not to the US ROA
  windows or to the annual anomalies.
- **Thin portfolios, every country:** a portfolio with fewer stocks than the
  minimum is dropped, and a leg needs all its portfolios (6, or 2 for SMB) in
  the period, and a period needs all three factors. For the US this is SY's rule
  of dropping the month when any portfolio is thin, so one rule serves every
  country.
- **Daily factors:** each stock a month's sort holds is held on every trading
  day of its country that month (JKP's daily market-return calendar), weighted
  by its ME at the end of the previous month on every day, as Stambaugh and Yuan
  weight their daily factors (the Fama-French and DHS factors instead grow the
  weight by the stock's daily returns). A day without a return earns 0 and a
  return on a non-trading date is moved to the next trading day. With a fixed
  weight, the daily portfolio returns need not compound to the monthly ones. A
  portfolio on a day needs the same minimum number of stocks as in the month.
- **Scored rows:** anomalies and scores are computed for every stock-month
  that can carry them, not only those in the ranking sample, so that the
  published characteristics cover stocks the factors exclude (in the US, a
  stock priced at $5 or less, or one outside SY's CIZ screen that has a price,
  a return and a positive ME). Ex US this is every stock-month from 1963 with a
  country.

## Parameters

Constants are in src/jkp/data/config.py. Source says whether SY set the rule or
we chose it.

| Constant | Value | Source | Meaning |
|---|---|---|---|
| `SY_EXUS_START` | 1963-01-01 | Ours | First month ex US, SY's first factor year |
| `SY_START_FACTOR` | 1963-01-01 | SY | First factor month |
| `SY_US_MIN_PRC` | 5.0 | SY | US stocks priced at $5 or less at t-1 are not in the ranking sample |
| `SY_EXUS_EXCLUDED_SIZE_GRP` | nano | Ours | Ex US, nano caps at t-1 are not in the ranking sample |
| `SY_EXUS_SIZE_POOL_GRPS` | small, large, mega | Ours | Ex-US pool at t-1 for the size median and the score cutoffs, as the Fama-French factors |
| `SY_LAG_M` | 4 | SY | An annual report sorts months 5 to 16 after its period end |
| `REPORT_FALLBACK_MONTHS` | 3 | SY | A report without an announcement date counts as announced at the end of the 3rd month after its period end |
| `REPORT_STALE_EXTRA_MONTHS` | 3 | Ours | Months past the reporting interval that a report stays usable |
| `SY_DISTRESS_MIN_SEC_MONTHS` | 12 | SY | Months of history DISTRESS needs |
| `QTR_TO_ANNUAL_SCALE` | 4 | Ours | Ex-US quarterly `niq_at` is multiplied by this, the annual scale of the `ni_atl1` fallback |
| `SY_ROA_MAX_QTR_GAP_M` | 6 | SY | A US quarter has ROA only if the previous quarter ended less than 6 months earlier |
| `SY_MIN_STKS_US` | 30 | SY | Sample values an anomaly's percentiles need in a country-month, US |
| `SY_MIN_STKS_EXUS` | 10 | Ours | The same, ex US |
| `SY_MIN_ANOMALIES` | 3 | SY | Anomaly percentiles a leg score needs |
| `SY_MIN_OBS_US` | 10 | SY | Stocks a portfolio needs, US |
| `SY_MIN_OBS_EXUS` | 3 | Ours | The same, ex US |
| `SY_SIZE_Q` | 0.5 | SY | Size breakpoint |
| `SY_SCORE_LOW_Q`, `SY_SCORE_HIGH_Q` | 0.2, 0.8 | SY | Score breakpoints |
| `SY_MOM_RETURNS` | 11 | SY | Returns a US MOMENTUM window needs |
| `SY_ANNUAL_JKP_CHAR` | table above | Ours | The JKP characteristic each annual anomaly is read from, our choice of characteristic for SY's definition |
