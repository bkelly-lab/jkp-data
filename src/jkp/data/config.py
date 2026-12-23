from datetime import date

import polars as pl

# Last calendar date kept in pipeline outputs.
END_DATE = date(2025, 12, 31)

# Earliest fiscal-period-end date kept when building the standardized
# accounting panel; rows with `datadate` before this are dropped.
ACCOUNTING_START_DATE = pl.datetime(1949, 12, 31)

# Book equity (`be_x`) adds balance-sheet deferred taxes (`txditc_x`) only for
# fiscal periods ending before this calendar year. SFAS 109 (fiscal years from
# 1993) books deferred taxes as a liability at enacted tax rates, and Fama and
# French drop them from book equity from 1993 on. The same year applies in every
# country.
BE_DEFERRED_TAX_END_YEAR = 1993

# Longest gap, in days, between two reports on one fiscal calendar before the
# calendar's run restarts, used by `one_row_per_date` to choose between two
# calendars on one date. Consecutive quarters are 89-92 days apart, semiannual
# reports or one missing quarter 181-184, and two missing quarters 273-276.
CALENDAR_RUN_MAX_GAP_DAYS = 200

# First calendar year downloaded as its own chunk when the daily WRDS tables
# (crsp.dsf_v2, comp.secd, comp.g_secd) are split for the parallel download.
# Rows before it go into one extra chunk. CRSP daily data start on 1925-12-31.
DOWNLOAD_SPLIT_FIRST_YEAR = 1926

# CRSP MSF / DSF row filters: 1 keeps the row, 0 drops it.
MAIN_FILTERS = {
    "primary_sec": 1,
    "common": 1,
    "obs_main": 1,
    "exch_main": 1,
}

# Number of portfolios characteristics are sorted into (e.g. 3 -> tertiles).
PORTFOLIO_PFS = 3

# Minimum number of stocks per (industry, month) group required for the
# group to contribute to characteristic breakpoints.
PORTFOLIO_BP_MIN_N = 10

# Minimum number of stocks a country-month needs to be eligible for the
# regional aggregation step.
REGIONAL_STOCKS_MIN = 5

# Minimum months of history (in months; multiplied by 21 trading days for
# daily aggregation) required for a characteristic to enter regional pfs.
REGIONAL_MONTHS_MIN = 5 * 12

# Minimum number of countries required for a regional portfolio to be
# reported.
REGIONAL_COUNTRIES_MIN = 3

# ISO-3 country codes excluded from regional aggregation (extreme
# inflation / hyperinflation regimes that distort returns).
REGIONAL_COUNTRY_EXCL = ("ZWE", "VEN")

# Themes version that keeps the old `cmp` file: the unsigned characteristics-managed
# portfolios (#297). Every other version writes `lms_cmp_{n}`, signed as `lms` signs `hml`.
UNSIGNED_CMP_VERSION = "v0"
# That version's file keeps its layout from before #323: US rows, five size groups.
UNSIGNED_CMP_SIZE_GROUPS = 5

# Size groupings of the characteristics-managed portfolios (#323), one file each:
# everything (`all`), `big` and `small`, or the five groups of `size_grp`.
CMP_SIZE_GROUPS = (1, 2, 5)

# A characteristics-managed group has a row only if the sample standard deviation of its
# characteristic is above this. Below it, the ranks would mostly order rounding noise. The value
# is our choice (#324), it is absolute, and it applies to every characteristic.
CMP_MIN_STD = 1e-10

# The 153 characteristics of JKP (2023) (themes v0), sorted first. `jkp portfolio`
# also sorts every other characteristic in a released themes version, and the
# themes files decide which factors are signed. Production default;
# tests override via `monkeypatch.setattr(..., PORTFOLIO_CHARS, ...)`.
PORTFOLIO_CHARS = [
    "age",
    "aliq_at",
    "aliq_mat",
    "ami_126d",
    "at_be",
    "at_gr1",
    "at_me",
    "at_turnover",
    "be_gr1a",
    "be_me",
    "beta_60m",
    "beta_dimson_21d",
    "betabab_1260d",
    "betadown_252d",
    "bev_mev",
    "bidaskhl_21d",
    "capex_abn",
    "capx_gr1",
    "capx_gr2",
    "capx_gr3",
    "cash_at",
    "chcsho_12m",
    "coa_gr1a",
    "col_gr1a",
    "cop_at",
    "cop_atl1",
    "corr_1260d",
    "coskew_21d",
    "cowc_gr1a",
    "dbnetis_at",
    "debt_gr3",
    "debt_me",
    "dgp_dsale",
    "div12m_me",
    "dolvol_126d",
    "dolvol_var_126d",
    "dsale_dinv",
    "dsale_drec",
    "dsale_dsga",
    "earnings_variability",
    "ebit_bev",
    "ebit_sale",
    "ebitda_mev",
    "emp_gr1",
    "eq_dur",
    "eqnetis_at",
    "eqnpo_12m",
    "eqnpo_me",
    "eqpo_me",
    "f_score",
    "fcf_me",
    "fnl_gr1a",
    "gp_at",
    "gp_atl1",
    "ival_me",
    "inv_gr1",
    "inv_gr1a",
    "iskew_capm_21d",
    "iskew_ff3_21d",
    "iskew_hxz4_21d",
    "ivol_capm_21d",
    "ivol_capm_252d",
    "ivol_ff3_21d",
    "ivol_hxz4_21d",
    "kz_index",
    "lnoa_gr1a",
    "lti_gr1a",
    "market_equity",
    "mispricing_mgmt",
    "mispricing_perf",
    "ncoa_gr1a",
    "ncol_gr1a",
    "netdebt_me",
    "netis_at",
    "nfna_gr1a",
    "ni_ar1",
    "ni_be",
    "ni_inc8q",
    "ni_ivol",
    "ni_me",
    "niq_at",
    "niq_at_chg1",
    "niq_be",
    "niq_be_chg1",
    "niq_su",
    "nncoa_gr1a",
    "noa_at",
    "noa_gr1a",
    "o_score",
    "oaccruals_at",
    "oaccruals_ni",
    "ocf_at",
    "ocf_at_chg1",
    "ocf_me",
    "ocfq_saleq_std",
    "op_at",
    "op_atl1",
    "ope_be",
    "ope_bel1",
    "opex_at",
    "pi_nix",
    "ppeinv_gr1a",
    "prc",
    "prc_highprc_252d",
    "qmj",
    "qmj_growth",
    "qmj_prof",
    "qmj_safety",
    "rd_me",
    "rd_sale",
    "rd5_at",
    "resff3_12_1",
    "resff3_6_1",
    "ret_1_0",
    "ret_12_1",
    "ret_12_7",
    "ret_3_1",
    "ret_6_1",
    "ret_60_12",
    "ret_9_1",
    "rmax1_21d",
    "rmax5_21d",
    "rmax5_rvol_21d",
    "rskew_21d",
    "rvol_21d",
    "sale_bev",
    "sale_emp_gr1",
    "sale_gr1",
    "sale_gr3",
    "sale_me",
    "saleq_gr1",
    "saleq_su",
    "seas_1_1an",
    "seas_1_1na",
    "seas_11_15an",
    "seas_11_15na",
    "seas_16_20an",
    "seas_16_20na",
    "seas_2_5an",
    "seas_2_5na",
    "seas_6_10an",
    "seas_6_10na",
    "sti_gr1a",
    "taccruals_at",
    "taccruals_ni",
    "tangibility",
    "tax_gr1a",
    "turnover_126d",
    "turnover_var_126d",
    "z_score",
    "zero_trades_126d",
    "zero_trades_21d",
    "zero_trades_252d",
]

# zero_trades truncates daily turnover to a multiple of 1/2**64 and sums it as Int128, so the
# sum is exact and the same in any row order, and stocks with the same daily turnovers tie on
# the turnover rank. A 252-day sum overflows only above 3.6e16 per day; the largest daily
# turnover on the 2026-11 data is 1e8.
DAILY_TURNOVER_FIXED_POINT_SCALE = 2.0**64

# (window_suffix, min_obs, variables) triples driving roll_apply_daily.
# min_obs is the per-group minimum observation count for each window.
# Variables can repeat across windows (e.g. zero_trades runs at 21d/126d/252d).
ROLLING_DAILY_SPECS: list[tuple[str, int, list[str]]] = [
    ("_21d", 15, ["rvol", "rmax", "skew", "capm_ext", "ff3", "hxz4", "dimsonbeta", "zero_trades"]),
    ("_126d", 60, ["zero_trades", "turnover", "dolvol", "ami"]),
    ("_252d", 120, ["rvol", "capm", "downbeta", "zero_trades", "prc_to_high", "mktvol"]),
    ("_1260d", 750, ["mktcorr"]),
]

# ============================================================================
# FF factor pipeline (gen_ff_data)
# ============================================================================

# ISO-3 code for the United States. The factor builders keep only the CRSP rows of US
# securities (load_factor_universe) and give a US security, from CRSP or not, French's
# fiscal-record timing (link_accounting_to_securities).
US_EXCNTRY = "USA"

# Minimums of the factor builders: min firms per (excntry, formation date) for
# breakpoints, and per (excntry, date, bucket) for the VW legs. The FF, HXZ and DHS
# builders apply them in every country; SY has its own SY_MIN_* rules.
FACTOR_MIN_STOCKS_BP = 10
FACTOR_MIN_STOCKS_PF = 3

# Breakpoint quantiles of the factor builders' 2x3 sorts on a signal: the 30th and
# 70th percentiles split low, middle and high.
FACTOR_BP_LO_Q = 0.30
FACTOR_BP_HI_Q = 0.70

# DuckDB memory cap for build_trading_day_returns. Without it DuckDB sizes itself to
# the node's RAM rather than the Slurm job's, and is killed instead of spilling.
TRADING_DAYS_DUCKDB_MEMORY_LIMIT = "200GB"

# The June sorts of the FF builder (ff_sort_definitions keys): B/M, OP, INV.
FF_JUNE_SORTS = ["bm", "op", "inv"]

# UMD signal window, in periods before the holding period t: the signal compounds the
# returns from t-250 to t-21 (daily, trading days) and t-12 to t-2 (monthly). Each
# constant is the offset of the opening price (LOOKBACK) or of the last return (SKIP).
FF_UMD_DAILY_SKIP = 21
FF_UMD_DAILY_LOOKBACK = 251
FF_UMD_MONTHLY_LOOKBACK = 13
FF_UMD_MONTHLY_SKIP = 2

# UMD minimum rows a stock needs in its momentum window (monthly t-12..t-2, daily
# t-250..t-21), instead of a row in every period; a trading halt shows up as missing rows.
FF_UMD_MIN_MONTHS = 6
FF_UMD_MIN_DAYS = 115

# US NYSE breakpoint-pool screens of the FF builder (load_factor_universe), chosen to match
# French's NYSE ME breakpoints (ME_Breakpoints.csv); French documents none of them. A class
# leaves the pool on a date when its NAICS starts with one of FF_US_BP_EXCLUDE_NAICS (5259
# pooled funds and trusts; 523910 miscellaneous intermediation, most SPACs) or its SIC is in
# FF_US_BP_EXCLUDE_SIC (6799 investors n.e.c., CRSP's usual SPAC code), and, monthly, when it
# has no price on the month's last trading day.
FF_US_BP_EXCLUDE_NAICS = ("5259", "523910")
FF_US_BP_EXCLUDE_SIC = (6799,)

# Longest gap a daily FF return may span (ret_lag_dif, calendar days); a longer
# return is nulled. A monthly return may span one month.
FF_RET_MAX_GAP_DAYS = 5
# First year of book equity in the Davis-Fama-French Moody's file (load_dff_be).
DFF_BE_FIRST_YEAR = 1926

# Early-link rule (link_accounting_to_securities): for June formations in
# [FROM, THROUGH], a US CRSP security whose June row has no gvkey takes the permno's
# first gvkey when it starts after the formation and within FF_CCM_BACKDATE_MAX_YEARS
# of it (the cap stops a recycled permno from claiming an old record). Reason:
# Compustat backfilled the statements of firms added in the mid-1960s for years
# before their CCM link begins.
FF_CCM_BACKDATE_FROM = 1963
FF_CCM_BACKDATE_THROUGH = 1966
FF_CCM_BACKDATE_MAX_YEARS = 5

# An earnings announcement dated more than this many months after the fiscal
# year-end counts as no date (_report_announcements), so the report counts as
# known. Our choice: of the Compustat Global annual reports with a date, 92% are
# announced within 6 months; dates later than 12 months come almost all from IBES,
# their frequency stops falling, and 15% of them are dated after the firm had
# already announced a later period, against 2-3% in months 7-12.
ANNOUNCEMENT_MAX_LAG_MONTHS = 12

# ============================================================================
# HXZ q-factor pipeline (gen_hxz_data)
# ============================================================================

# First month of the HXZ factors. US: January 1972, the start of Hou, Xue and
# Zhang (2015), set by the coverage of quarterly announcement dates and book equity;
# the pre-1972 Roe rule of Hou, Mo, Xue and Zhang (2019) is not used.
# Ex US: 1967.
HXZ_US_START = date(1972, 1, 1)
HXZ_ROW_START = date(1967, 1, 1)

# US quarterly Roe is usable from the month after its announcement (rdq) to this
# many months after the fiscal quarter end. HXZ require the quarter end within six
# months before formation, which is the end of the month before the holding month,
# so a quarter ending in month m serves holding months up to m + 7.
HXZ_US_ROE_MAX_LAG_MONTHS = 7

# Announcement timing of reports (report_windows; Stambaugh and Yuan's timing, used
# by HXZ's ex-US Roe and the SY builder): a report without a valid announcement date
# counts as announced at the end of this many months after its period end, so it is
# usable from the month after.
REPORT_FALLBACK_MONTHS = 3
# A report is stale this many months after its period end plus the firm's reporting
# interval (the months since its previous report, at most 12).
REPORT_STALE_EXTRA_MONTHS = 3
# A quarterly ratio of a flow (income) times this is on the annual scale of the annual
# reports it is sorted with.
QTR_TO_ANNUAL_SCALE = 4

# Earnings announcement return (abr): the stock's return minus its country's market
# return over the days from ABR_WINDOW[0] to ABR_WINDOW[1] around the announcement on
# the country's calendar (two before through one after, as Daniel, Hirshleifer and Sun
# 2020, whose calendar is the weekdays), from at least
# ABR_MIN_DAYS returns. A daily return more than ABR_MAX_RET_LAG_DAYS calendar days after
# the security's previous return covers days outside the window and is not used: our
# choice, the longest gap of a holiday weekend.
ABR_WINDOW = (-2, 1)
ABR_MIN_DAYS = 2
ABR_MAX_RET_LAG_DAYS = 5
# A day of the week is a day of the abr window calendar in a year when the country has
# a market return on more than this share of those days (else only its traded dates).
# Our choice: at 0.3 or 0.7 the calendar gains 7,494 or loses 5,965 of its 766,070
# country-days (2026-12 data).
ABR_REGULAR_DAY_SHARE = 0.5
# Month t has no abr when month t + 1 is more than ABR_MAX_AGE_MONTHS after the end of
# the latest fiscal period the security announced by the end of month t, by the report's
# periodicity: 6 for quarterly reports, as Daniel, Hirshleifer and Sun; 9 for
# semiannual and 15 for annual reports, our choice, so that the value lasts until the
# next report is announced (Compustat quarterly reports count as QTR).
ABR_MAX_AGE_MONTHS = {"QTR": 6, "SAN": 9, "ANN": 15}
# Compustat's reporting periodicity (comp_fundq rp) as the IBES pdicity code that sets
# ABR_MAX_AGE_MONTHS; comp_fundq has Q and SA, A is mapped should it appear.
COMPUSTAT_RP_PERIODICITY = {"Q": "QTR", "SA": "SAN", "A": "ANN"}

# Daniel, Hirshleifer and Sun (2020) factors. First year of the panel in every country;
# in the US also of Compustat fiscal years (that year's report has no previous year, so
# no NS) and of the 60-month IR window. The default, 1925, precedes CRSP's first month
# (December 1925), so it keeps JKP's full history; 1966 reproduces the authors' data,
# whose CRSP download starts then (the first US IR is June 1971).
DHS_FIRST_YEAR = 1925
# Their IR window in the US: a return in each of the 60 calendar months up to the June.
DHS_IR_MONTHS = 60
# Their NS breakpoints: the negative issuers split at their median (low issuance at
# or below it), the positive ones at their 70th percentile (high issuance above it).
DHS_NS_NEG_BREAKPOINT = 0.50
DHS_NS_POS_BREAKPOINT = 0.70
# Their IR and announcement-return (PEAD) breakpoints: low at or below the 20th
# percentile, high above the 80th.
DHS_QUINTILE_BREAKPOINTS = (0.20, 0.80)

# Floor on the standard deviation of raw USD `ret` over a rolling window. At or
# below it the window counts as constant and the return-based statistics
# (betas, residual vols and skews, correlations, residual momentum) are null.
# Our choice (#338): on the 2026-11 data, 1e-6 nulls no daily window beyond the
# exact-constant / 90%-zero rule and only the 11 residual-momentum windows per
# horizon whose returns vary by about 1e-9.
RET_MIN_STD = 1e-6

# Floor on the standard deviation of lagged NI/AT, the regressor of earnings
# persistence. At or below it `ni_ar1` and `ni_ivol` are null. Our choice (#338):
# on the 2026-11 data the windows below it vary by at most 3e-8 and give
# slopes near 4e5; the next windows vary by 3e-6 or more.
NI_AT_MIN_STD = 1e-6

# Floor on the standard deviation of the residuals that residual momentum scores.
# At or below it `resff3_12_1` and `resff3_6_1` are null: mean / std would divide
# by almost zero, so the score would be a wrong value set by how close the scored
# residuals happen to be (one stock with two residuals 1e-7 apart scored 585,175).
# Our choice (#347): on the 2026-11 data it nulls 2 `resff3_6_1` windows, neither
# in the published characteristics; 1e-5 would null 9 published stock-months.
RES_MOM_MIN_STD = 1e-6

# CRSP's monthly delisting flag V says MthRet includes the delisting return, but in
# some V months MthRetX is only the price change to the delisting date, MthPrc /
# MthPrevPrc - 1, and the delisting return is missing. prepare_crsp_sf compounds it
# where the two differ by less than this. Our choice: on the 2026-10 data the
# 25 V months that lack it differ by at most 5e-7 (CRSP rounds returns to six
# decimals) and the closest V month that has it by 3e-5.
CRSP_V_PRICE_CHANGE_TOL = 1e-6

PORTFOLIO_SETTINGS = {
    "end_date": END_DATE,
    "pfs": PORTFOLIO_PFS,
    "source": ["CRSP", "COMPUSTAT"],
    "wins_ret": True,
    "bps": "non_mc",
    "bp_min_n": PORTFOLIO_BP_MIN_N,
    "cmp": {"us": True, "int": True},
    "regional_pfs": {
        "country_excl": list(REGIONAL_COUNTRY_EXCL),
        "country_weights": "market_cap",
        "stocks_min": REGIONAL_STOCKS_MIN,
        "months_min": REGIONAL_MONTHS_MIN,
        "countries_min": REGIONAL_COUNTRIES_MIN,
    },
    "daily_pf": True,
    "ind_pf": True,
}

# Compustat correction

# Compression for the scratch spill files written during the correction array
# passes; read once then deleted, so favor encode speed over size.
CORRECTION_SPILL_COMPRESSION = "lz4"

# Valid decimal-correction methods. The floor variants gate the price
# correction to the divide direction on >=$1 prices (handoff recommendation).
DECIMAL_CORRECTION_METHODS = ("multiplier", "interpolation", "floor", "floor_interp")

# Default multi-period detection windows (trading days), covering common error
# durations 1 day to ~1 month; ~10x fewer iterations than an exhaustive search.
DECIMAL_DETECTION_WINDOWS = [1, 2, 3, 5, 10, 21]

# Countries with a $0.001 minimum-price threshold instead of $0.01.
LOW_PRICE_COUNTRIES = ["BRA", "IDN", "NGA", "TUR"]

# Drop the first month after a gap of more than this many months.
FILTER_GAP_MONTHS = 11

# A shares or market-value jump within the lesser of the first EARLY_JUMP_MONTHS
# months or the first EARLY_JUMP_SHARE of a security's months drops the history
# through the last such jump; later jumps are repaired.
EARLY_JUMP_MONTHS = 24
EARLY_JUMP_SHARE = 0.2

# A later jump counts as reversed (paired) when the opposite jump follows within this
# many months (our choice).
JUMP_PAIR_MAX_MONTHS = 12

# A quote-unit (QUNIT) change without a currency change removes the security when the
# split-adjusted price changes by more than this fraction in either direction.
QUNIT_PRICE_CHANGE_BOUND = 0.5

# Accounting inputs of the distress score that create_acc_chars writes for compute_distress.
DISTRESS_ACC_INPUTS = ["chs_nimta", "chs_tlmta", "chs_cashmta", "chs_mb"]
# Campbell, Hilscher and Szilagyi (2008) distress score (`distress`, compute_distress), as
# computed by Stambaugh and Yuan (2017): CHS Table IV coefficients for the 12-month horizon.
DISTRESS_BETAS = {
    "intercept": -9.164,
    "NIMTAAVG": -20.264,
    "TLMTA": 1.416,
    "EXRETAVG": -7.129,
    "SIGMA": 1.411,
    "RSIZE": -0.045,
    "CASHMTA": -2.132,
    "MB": 0.075,
    "PRICE": -0.058,
}
# Geometric decay of the NIMTA and EXRET averages, 2^(-1/3), with the weights of Stambaugh
# and Yuan's code.
DISTRESS_DECAY = 2.0 ** (-1.0 / 3.0)
# Each input except PRICE is winsorized at these percentiles of its (excntry, eom) cross-section.
DISTRESS_WINSOR = (0.05, 0.95)
# PRICE is log(min(price, cap)), price in USD.
DISTRESS_PRICE_CAP = 15.0
# A cross-sectional mean fill or winsorization bound needs this many stocks in the
# (excntry, eom) group, as in quality_minus_junk; below it the
# stocks get no distress score.
DISTRESS_MIN_STOCKS = 10
# Adjusted book equity below zero is set to $1,000 ($ millions), Stambaugh and Yuan's floor.
DISTRESS_MIN_ADJ_BE = 0.001
# MB, TLMTA and CASHMTA carry the previous month's value unless the gap is this many months or more.
DISTRESS_LAG_MAX_GAP_MONTHS = 6
# SIGMA annualizes the mean squared daily return with this many trading days, as Stambaugh
# and Yuan's code.
DISTRESS_DAYS_PER_YEAR = 252
# Stambaugh and Yuan (2017) mispricing factors (gen_sy_data). Each constant says whether
# SY set it or it is our choice; documentation/sy_factors.md gives the rules.
# The 11 anomalies, in SY's order.
SY_ANOMALIES = [
    "ACCRUAL_ADJ",
    "ASSET_GROWTH",
    "COMPOSITE_ISSUE",
    "DISTRESS",
    "GP_ADJ",
    "INVASSET",
    "MOMENTUM",
    "NOA",
    "OSCORE",
    "ROA",
    "STOCK_ISSUE",
]
# SY: anomalies where a high value means underpriced; ranked on the negated value.
SY_POSITIVE_ANOMALIES = ["GP_ADJ", "MOMENTUM", "ROA"]
# SY: the management leg; the other five anomalies form the performance leg.
SY_MGMT_ANOMALIES = [
    "INVASSET",
    "ACCRUAL_ADJ",
    "COMPOSITE_ISSUE",
    "NOA",
    "ASSET_GROWTH",
    "STOCK_ISSUE",
]
# Ours: ex US from 1963, SY's first factor year.
SY_EXUS_START = date(1963, 1, 1)
# SY: the first factor month.
SY_START_FACTOR = date(1963, 1, 1)
# SY: the US sample excludes stocks priced at $5 or less at t-1. Ours: ex US, nano caps at t-1.
SY_US_MIN_PRC = 5.0
SY_EXUS_EXCLUDED_SIZE_GRP = "nano"
# Ex US, the size median and the score cutoffs are taken over these size groups at the end
# of the previous month, as the Fama-French breakpoint pool outside the US
# (load_factor_universe bp_pool). Ours: one pool for both keeps the big high-score portfolio
# from falling below SY_MIN_OBS_EXUS stocks, which dropped whole country-months.
SY_EXUS_SIZE_POOL_GRPS = ["small", "large", "mega"]
# SY: an annual report sorts months SY_LAG_M + 1 to SY_LAG_M + 12 after its period end.
SY_LAG_M = 4
# SY: DISTRESS needs the 12 months of excess returns its EXRETAVG averages.
SY_DISTRESS_MIN_SEC_MONTHS = 12
# SY: a US quarter has ROA only if the previous quarter ended less than 6 months earlier.
SY_ROA_MAX_QTR_GAP_M = 6
# SY: an anomaly's percentiles need 30 ranking-sample values in the month (US). Ours: 10 per
# country-month ex US.
SY_MIN_STKS_US = 30
SY_MIN_STKS_EXUS = 10
# SY: a leg score needs percentiles of at least 3 of its anomalies.
SY_MIN_ANOMALIES = 3
# SY: a portfolio needs 10 stocks (US). Ours: 3 ex US.
SY_MIN_OBS_US = 10
SY_MIN_OBS_EXUS = 3
# SY: the 2x3 sort splits size at the median and the score at the 20th and 80th percentiles.
SY_SIZE_Q = 0.5
SY_SCORE_LOW_Q = 0.2
SY_SCORE_HIGH_Q = 0.8
# SY's annual anomalies and the JKP annual characteristic each is read from (our choice of
# characteristic for SY's definition). STOCK_ISSUE is log(1 + csho_c_gr1).
SY_ANNUAL_JKP_CHAR = {
    "ACCRUAL_ADJ": "acc_at",
    "ASSET_GROWTH": "at_gr1",
    "GP_ADJ": "gp_at",
    "INVASSET": "ppeinv_gr1a",
    "NOA": "noai_at",
    "OSCORE": "o_score",
    "STOCK_ISSUE": "csho_c_gr1",
}
# SY: US MOMENTUM needs a return in each of the 11 months of its window.
SY_MOM_RETURNS = 11
