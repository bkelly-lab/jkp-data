# Fama-French factors: methodology

`gen_ff_data` (src/jkp/data/aux_functions.py) builds FF3, FF5 and UMD factor
returns for every country, monthly and daily. This note records the rules the
code follows and where they differ from Fama and French.

## References

- Fama and French (1993), "Common risk factors in the returns on stocks and
  bonds", Journal of Financial Economics 33(1), 3-56.
- Fama and French (2015), "A five-factor asset pricing model", Journal of
  Financial Economics 116(1), 1-22.
- WRDS, "Fama-French Factors (CIZ Format)":
  https://wrds-www.wharton.upenn.edu/login/?next=/pages/wrds-research/applications/risk-factors-and-industry-benchmarks/fama-french-factors-ciz-format/
- Historical book equity from Ken French's data library:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html#BookEquity

## Structure

One code path serves every country. The functions appear in build order in
aux_functions.py, the order `gen_ff_data` runs them: the universe and the firm
panel, the annual characteristics, the breakpoints and portfolio assignments (the
June sorts, then the momentum signal and sort), the return data with its weights,
and the factor returns, then `gen_ff_data`. The universe and weight rules that differ between the US and other
countries are row columns set in `load_factor_universe`; the CRSP-only rules (the
early-link rule in `link_accounting_to_securities`, the DFF BE and the permco unit in
`compute_ff_annual_characteristics`) sit in those functions. Each
characteristic is built once, in `compute_ff_annual_characteristics`, for the
June sorts; the sample screens decide only which stocks enter a sort.
`gen_ff_data` reads the announcement dates of the fiscal reports
(interim/announcement_dates.parquet), so `build_announcement_dates` must run before it,
as it does in main.py.

## Rules

- **US:** CRSP CIZ common shares of US companies on NYSE/AMEX/NASDAQ, NYSE
  breakpoints. The unit is the company, the CRSP permco: it is sorted with ME =
  JKP's `me_company` (`build_ff_firm_panel`), without French's hand splits of a
  permco. A company is NYSE if any class is. The B/M, OP and INV portfolios hold
  each of its classes, so its weight is the sum of its classes' weights; UMD
  holds the company, with the return weighted by class ME at t-1. Daily sorts
  use the CIZ sum over the classes.
- **Elsewhere:** JKP's main sample, per-country breakpoints.
- **Minimums, every country, the US included:** `FACTOR_MIN_STOCKS_BP` pool
  stocks for a breakpoint and `FACTOR_MIN_STOCKS_PF` stocks for a portfolio
  return.
- **Returns, every country:** JKP's world_msf/world_dsf, so US returns include
  CRSP's delisting return (-30% where a bad delisting has none).
- **Weights, every country:** buy-and-hold from June, as Fama and French hold
  the portfolios from July to June. A security's weight is its end-of-June ME grown
  by its total return since then (`build_ff_return_data`), so dividends
  are reinvested in the stock; UMD, re-sorted every period, weights by ME at t-1.
  Each portfolio return rescales the weights of the stocks with a return to sum
  to one.
- **Missing months, every country:** a security leaves its B/M, OP and INV
  portfolios from the first month after June without a monthly return (no row, a
  null return or no weight) until the next June, in the monthly and daily
  portfolios (`compute_ff_june_exits`). A US share class leaves alone, taking its
  value out of its company's weight. A month in which the whole country has no
  data doesn't count. UMD is re-formed every period and has no such rule.
- **Sample timing, every country:** CRSP's and JKP's sample flags are set as of
  month end. A stock-month is in the universe when the stock was in the sample
  at the end of that month or of the previous month, so a stock that delists or
  leaves its exchange during a month keeps that month's return. A factor holds a
  month's return only when the stock was in the sample at the end of the previous
  month (`in_sample_at_start`, `load_factor_universe`), since whether it is in
  the sample at the end of the month is not known when the portfolio is formed.
  A month in the universe only through its month-end flags still serves
  formation, breakpoints, the momentum signal and the characteristics. A security
  not held for this reason leaves its B/M, OP and INV portfolios until the next
  June, as for any missing month.
- **Formation, every country:** June ME from the June row and Dec ME from the
  December t-1 row, with no fallback to earlier months, so a stock halted over
  June or December leaves that year's sorts. The B/M, OP and INV sorts also need
  the stock in the universe in December t-1.
- **Characteristics outside the universe:** BE, OP, INV, December ME and B/M are
  computed for every company or security in world_msf, in the universe or not
  (`compute_ff_annual_characteristics`). Outside the universe that December, Dec
  ME comes from world_msf (a US company's me_company, else the security's me);
  these stocks have the characteristics but don't enter the sorts.
- **Size median, every country:** one per country and date, shared by the B/M,
  OP and INV sorts, over every breakpoint-pool stock with ME > 0, whatever its
  sort eligibility (`size_breakpoints`).
- **No minimum number of years on Compustat, in any country.** Fama and French
  (1993) required two, against the backfill bias of firms Compustat adds with
  past years of data; their later descriptions of the factors and French's data
  library state no such rule.
- **Fiscal records, every country:** JKP's annual records, Global over North
  America at the same datadate, the latest per calendar year with a BE, OP or
  INV (`select_fiscal_records`). A US CRSP security reaches its record through
  the gvkey JKP attaches to it in world_msf, on its June row, or, when that
  gvkey has no record, on its row in the fiscal year-end month, with an
  early-link rule for the June 1963-66 formations (`link_accounting_to_securities`). For a US
  CRSP security the DFF BE fills years with no Compustat BE, as in Davis, Fama
  and French (2000) (`add_dff_book_equity`), including years where JKP's `be_x`
  is null because BE <= 0. Among a US company's records for a year, one with a BE
  comes first.
- **Report timing, outside the US:** the June t sorts assume the fiscal year t-1
  report is public by June 30, t. Outside the US, a report announced later is
  not used that year, as if it were missing: the stock takes the latest record
  of fiscal year t-1 that was public by then (after a change of fiscal year-end,
  the earlier record of the year), and otherwise gets no BE, OP or INV that year
  (`add_known_at_june`). The announcement is the earliest date in announcement_dates
  (Compustat's rdq or IBES's announcement date, any periodicity) for the gvkey's
  period ending in the fiscal year-end month, after that month-end
  (`_report_announcements`). A date more than `ANNOUNCEMENT_MAX_LAG_MONTHS` (12)
  months after the fiscal year-end counts as no date: such dates come almost all
  from IBES and many are recorded late, some after the firm had already announced
  a later period. A report without an announcement date counts as public by June.
  US securities (excntry USA, from CRSP or not) keep French's convention. French's
  convention reads every fiscal record, a superset of the records this rule
  keeps, so a US security never lacks a record this rule would give it.
- **BE, every country:** JKP's `be_x` at the fiscal year t-1 record, in USD; a
  stock with BE <= 0 is not eligible for the B/M and OP sorts. Like French's, it
  has no deferred taxes for fiscal years ending in 1993 or later.
- **OP, every country:** JKP's `ope_x` (EBITDA minus interest expense, a missing
  XINT counting as 0) over `be_x` plus minority interest, at the same record
  (`load_jkp_annual_accounting`). OP is null when `be_x` plus minority interest
  is zero or negative, since a negative denominator would flip its sign. French's
  numerator is revenue minus the cost of goods sold, SG&A and interest expense.
- **INV, every country:** JKP's `at_gr1` (`at_x` over `at_x` 12 months earlier,
  minus 1) at the fiscal year t-1 record. French's US rule grows assets over
  consecutive fiscal years whatever their spacing; `at_gr1` is null after a
  change of fiscal year-end and is growth in USD.
- **Daily FF3/FF5** hold the monthly June portfolios; only returns and weights
  are daily.
- **UMD, every country:** sorts on the compounded t-12..t-2 return (the
  company's own return in the US) under French's eligibility rules, with one
  change: a stock needs `FF_UMD_MIN_MONTHS`/`FF_UMD_MIN_DAYS` rows in the
  window, where French requires it listed throughout
  (`compute_ff_momentum_signal`); daily UMD uses French's daily signal.
  UMD computes this signal itself rather than reading JKP's `ret_12_1` (the
  same window): the US unit is the company, months outside the FF universe
  count as missing, and the daily signal runs over the country's trading days.
