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

# CRSP MSF / DSF row filters: 1 keeps the row, 0 drops it.
MAIN_FILTERS = {
    "primary_sec": 1,
    "common": 1,
    "obs_main": 1,
    "exch_main": 1,
}

# Number of per-characteristic lazy pipelines collected concurrently per
# chunk in `portfolios()`' chunked `collect_all` logic (bounds peak memory
# of sort buffers / join hash tables when running over hundreds of
# characteristics).
COLLECT_CHUNK_SIZE = 20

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

# Canonical list of stock characteristics that `portfolios()` constructs
# breakpoints / portfolio sorts / HML-LMS factors for. Production default;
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

# ISO-3 code for the United States; sentinel for excntry-branched filters in
# the unified FF pipeline (US-strict NYSE breakpoint pool, US-bypassed
# min-stocks gates).
US_EXCNTRY = "USA"

# Min firms per (excntry, June(y)) for ROW breakpoints; US bypassed.
FF_MIN_STOCKS_BP = 10

# Min firms per (excntry, date, bucket) for ROW VW; US bypassed.
FF_MIN_STOCKS_PF = 3

# ROW formation ME tolerance (months): a stock with no June (or December) row,
# e.g. halted, takes its last ME up to this many months earlier. US unaffected.
FF_ROW_FORMATION_ME_LOOKBACK = 2

# HXZ q-factor ROW thresholds (same values as FF; separate names for clarity).
HXZ_MIN_STOCKS_BP = 10
HXZ_MIN_STOCKS_PF = 3

# First calendar year of returns the US DHS composite issuance (IR) 60-month
# window may use (ex-US IR has no window rule); None = all available return history. Set 1966 to replicate the
# authors' SAS, whose CRSP download starts in 1966, so IR first exists in June
# 1971 and FIN sorts on NS alone before that.
DHS_IR_RET_BEG: int | None = None

# CRSP -99.0 missing-return sentinel: treat as 0 return when compounding the
# UMD prior-(2-12) signal, per FF convention.
FF_MISSING_RET_CODE = -99.0
FF_MISSING_RET_TOL = 1e-6

# UMD signal window lengths (trading days for daily, calendar months for monthly).
FF_UMD_DAILY_SKIP = 21
FF_UMD_DAILY_LOOKBACK = 251
FF_UMD_MONTHLY_LOOKBACK = 12
FF_UMD_MONTHLY_SKIP = 1

# Non-US UMD halt tolerance: min rows in the momentum window (monthly t-12..t-2 =
# 11 months; daily t-250..t-21 = 230 trading days). Compustat Global records a
# halt as missing rows, not French's -99.0. Endpoints stay strict; US needs all.
FF_UMD_ROW_MIN_MONTHS = 6
FF_UMD_ROW_MIN_DAYS = 115

# DFF (Davis-Fama-French) hand-collected Moody's BE splice into the US FF path.
# When True, union DFF BE (permno-keyed, bundled resource) with Compustat BE;
# DFF fills (permno, formation year) cells Compustat lacks, extending SMB/HML
# back to 1926-07 (and UMD to ~1927-01 via the longer CRSP panel). Per DFF
# (2000) the two BE sets are disjoint by construction: "we collect book common
# equity (BE) from 1925 to 1996 for all NYSE industrial firms that do not have
# BE data on Compustat."
FF_USE_DFF_BE = True

# Strict DFF (2000) replication gate: "beginning in 1954 we merge the
# hand-collected data ... with the Compustat data". True drops Compustat BE
# from formations before June FF_DFF_MERGE_YEAR prior to the union (pre-1954
# Compustat rows are backfill French never used). Default False: union
# whatever Compustat exists.
FF_DFF_GATE_COMPUSTAT_PRE1954 = False
FF_DFF_MERGE_YEAR = 1954

# On a (permno, year) collision the BE value is coalesced DFF-first
# (be = coalesce(dff.be, comp.be)) while the Compustat row keeps its
# accounting fields: most collisions are Compustat rows with NULL BE (early
# balance-sheet fields absent from the current vintage), and where both are
# non-null the sources agree (median |log ratio| ~ 0).

# Synthetic per-firm Compustat-history count for DFF-only rows so they clear
# the count >= 2 BM eligibility gate (_ff_bm_eligible). DFF rows carry no
# Compustat fiscal-year history; this count feeds ONLY the eligibility gate —
# op/inv stay null so DFF rows drop out of OP/INV (RMW/CMA) sorts.
FF_DFF_SYNTH_COUNT = 2

# CCM link-window backdating rescue for the early-1960s Compustat expansion.
# Compustat added ~200 (mostly small) NYSE/AMEX firms per year around 1964-66
# and backfilled their fy1962-64 statements; CCM stamps linkdt at coverage
# start, so those fiscal years sit BEFORE the link window and the standard
# linkdt <= June(t) filter rejects them. French uses them (his ME x OP
# portfolio counts exceed ours by ~200/yr in 1963-65 and match from 1966;
# diagnosed 2026-06: 208/206/192 of the misses are window-only failures with
# a valid L*/P-C link and a fy(t-1) funda row, median linkdt 2.6y after the
# formation). Rescue: for June formations in [FROM, THROUGH], accept a link
# whose linkdt is after the formation when it is the permno's first link and
# starts within FF_CCM_BACKDATE_MAX_YEARS of the formation (kills recycled-
# permno misattribution, e.g. a 2001 link claiming a 1963 row).
FF_CCM_BACKDATE_FROM = 1963
FF_CCM_BACKDATE_THROUGH = 1966
FF_CCM_BACKDATE_MAX_YEARS = 5


# ============================================================================
# Mispricing Factors (Stambaugh-Yuan) — ported from MisprProject
# ============================================================================

# anomallist.sas7bdat (alphabetical, 1-indexed to match SAS macro args)
MP_ANOMALY_LIST = [
    "ACCRUAL_ADJ",  # 1
    "ASSET_GROWTH",  # 2
    "COMPOSITE_ISSUE",  # 3
    "DISTRESS",  # 4
    "GP_ADJ",  # 5
    "INVASSET",  # 6
    "MOMENTUM",  # 7
    "NOA",  # 8
    "OSCORE",  # 9
    "ROA",  # 10
    "STOCK_ISSUE",  # 11
]
MP_POSITIVE_ANOMALIES = {"GP_ADJ", "MOMENTUM", "ROA"}  # bucketed descending

# Cal_M4 macro args. SAS final cols rename umo1->MGMT, umo2->PERF.
# WARNING: SAS dump filenames are SWAPPED relative to leg content. Preserve verbatim.
MP_MGMT_IDX = [
    6,
    1,
    3,
    8,
    2,
    11,
]  # INVASSET, ACCRUAL_ADJ, COMPOSITE_ISSUE, NOA, ASSET_GROWTH, STOCK_ISSUE
MP_PERF_IDX = [4, 9, 10, 7, 5]  # DISTRESS, OSCORE, ROA, MOMENTUM, GP_ADJ

# Stambaugh-Yuan DISTRESS timing (_mp_distress_acc_panel): a report without an announcement
# date counts as announced at the end of the third month after its period end (SY's code);
# the score is dropped in months more than the firm's reporting interval (months since its
# previous report, at most 12) plus MP_DISTRESS_CAP_EXTRA_M months after the period end of
# its latest report, our choice so that an old report cannot fill a gap in the firm's
# reporting.
MP_DISTRESS_RDQ_FALLBACK_M = 3
MP_DISTRESS_CAP_EXTRA_M = 3
# DISTRESS is used in the factors only once the security has been in SY's universe for the score
# month and the 11 before it, the rows of the 12 (lagged) excess returns EXRETAVG averages, as
# SY's code needs 12 months of the security's own CRSP history (_mp_distress_sec_months).
MP_DISTRESS_MIN_SEC_MONTHS = 12

# Ohlson (1980) O-score coefficient set (Table 4, Model 1)
MP_OSCORE_BETAS = {
    "intercept": -1.32,
    "SIZE": -0.407,
    "TLTA": 6.03,
    "WCTA": -1.43,
    "CLCA": 0.076,
    "OENEG": -1.72,
    "NITA": -2.37,
    "FUTL": -1.83,
    "INTWO": 0.285,
    "CHIN": -0.521,
}

MP_LAG_M = 4
MP_START_FACTOR_EOM = date(1963, 1, 31)

# World extension constants (per-country breakpoint pool gates, mirrors jkp ROW gen_ff_data)
MP_MIN_STKS_BP_WORLD = 10  # min stocks per (excntry, eom) for percentile rank inclusion
MP_MIN_OBS_PF_WORLD = 3  # min stocks per (excntry, eom, bucket) for portfolio VW

# pct_* column names per leg, derived from the anomaly index lists above.
MP_MGMT_PCT_COLS = [f"pct_{MP_ANOMALY_LIST[i - 1]}" for i in MP_MGMT_IDX]
MP_PERF_PCT_COLS = [f"pct_{MP_ANOMALY_LIST[i - 1]}" for i in MP_PERF_IDX]

# CHS distress geometric weight (annual half-life ~3 quarters).
MP_CHS_DECAY = 2.0 ** (-1.0 / 3.0)

# Map MisprProject anomaly names to jkp pre-computed chars in world_data_prelim.parquet.
# Direction follows MisprProject's MP_POSITIVE_ANOMALIES convention
# (those anomalies bucketed descending so "bigger pct = more overpriced").
MP_WORLD_JKP_CHAR = {
    "OSCORE": "o_score",  # higher O -> overpriced (asc)
}

# Ex-US ROA (_mp_world_roa): jkp's quarterly niq_at times MP_ROA_QTR_SCALE, to the annual scale
# of the fallback, jkp's annual ni_atl1, used where no quarterly value is live.
MP_ROA_QTR_SCALE = 4

# SY anomalies taken from jkp's annual characteristics (achars_world) in the US and ex
# US alike, on SY's annual timing: a report sorts the returns of months MP_LAG_M + 1 to
# MP_LAG_M + 12 after its fiscal year-end, the latest report winning. US ACCRUAL_ADJ
# also keeps only reports with SY's accrual items (_mp_compute_accrual). STOCK_ISSUE is
# log(1 + csho_c_gr1).
MP_ANNUAL_JKP_CHAR = {
    "ACCRUAL_ADJ": "acc_at",  # higher accruals -> overpriced (asc)
    "ASSET_GROWTH": "at_gr1",  # higher growth -> overpriced (asc)
    "GP_ADJ": "gp_at",  # higher GP -> underpriced; flip -> descending sort
    "INVASSET": "ppeinv_gr1a",  # higher invest -> overpriced (asc)
    "NOA": "noai_at",  # higher NOA -> overpriced (asc)
    "STOCK_ISSUE": "csho_c_gr1",  # higher issuance -> overpriced (asc)
}


PORTFOLIO_SETTINGS = {
    "end_date": END_DATE,
    "pfs": PORTFOLIO_PFS,
    "source": ["CRSP", "COMPUSTAT"],
    "wins_ret": True,
    "bps": "non_mc",
    "bp_min_n": PORTFOLIO_BP_MIN_N,
    "cmp": {"us": True, "int": False},
    "signals": {"us": False, "int": False, "standardize": True, "weight": "vw_cap"},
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

# Compustat return corrections (Bessembinder et al. 2023 Data Appendix)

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

# Drop the first observation after a calendar gap wider than this many trading
# days (~11 months; converted to calendar days at 365/252).
FILTER_GAP_TRADING_DAYS = 231

# Campbell, Hilscher and Szilagyi (2008) distress score (`distress`, chs_distress), as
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
# (excntry, eom) group, as in mispricing_factors and quality_minus_junk; below it the
# stocks get no distress score.
DISTRESS_MIN_STOCKS = 10
# Adjusted book equity below zero is set to $1,000 ($ millions), Stambaugh and Yuan's floor.
DISTRESS_MIN_ADJ_BE = 0.001
# MB, TLMTA and CASHMTA carry the previous month's value unless the gap is this many months or more.
DISTRESS_LAG_MAX_GAP_MONTHS = 6
# Countries whose distress inputs come from quarterly reports only, as in Stambaugh and Yuan;
# elsewhere annual reports fill in where they are fresher or there is no quarterly report.
DISTRESS_QUARTERLY_ONLY_COUNTRIES = ["USA"]
