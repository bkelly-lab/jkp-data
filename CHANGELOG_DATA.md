# Data Changelog
This change log keeps track of changes to the underlying data set. In brackets, we highlight versions of importance. The version with _factor data set_ is the basis of the factor portfolios we upload at [https://jkpfactors.com/](https://jkpfactors.com/). The version with _paper data set_ is the basis of [Jensen, Kelly and Pedersen (2023)](https://onlinelibrary.wiley.com/doi/full/10.1111/jofi.13249).

This repository ports the original SAS pipeline ([ReplicationCrisis](https://github.com/bkelly-lab/ReplicationCrisis)) to Python using Polars. Entries up to and including 05-03-2025 are from the original change log.

## DD-MM-YYYY
__Changes__:
- New columns `nix_qtr` and `rdq` in `accounting_data/quarterly.parquet` ([#378](https://github.com/bkelly-lab/jkp-data/pull/378)). `nix_qtr` is the quarter's net income including extraordinary items: NIQ (or NIY converted to a single quarter) in North America, IBQ + XIQ in Compustat Global, which has no NIQ. The existing `ni_qtr` is income before extraordinary items (IBQ); the two differ in 13% of North American quarters. `rdq` is the date the quarter's earnings were first announced, from North America only (Compustat Global has no RDQ). Of the 5,097,274 quarterly reports, 4,322,373 have `nix_qtr` (2,643,850 of 3,043,870 Global, 1,678,523 of 2,053,404 North America) and 1,332,190 have `rdq`. In `accounting_data/annual.parquet` both columns are always missing, like the other quarterly-only items. No other column or row changes.
- New column `csho_gr1` in `accounting_data/annual.parquet`: the fiscal-year change in split-adjusted shares outstanding, `csho × ajex` for North America and `cshoi × ajexi` for Compustat Global, divided by the same of the previous report minus 1 ([#361](https://github.com/bkelly-lab/jkp-data/pull/361)). For foreign firms with US listings, mostly ADRs, the two databases count shares in different units (ADR units in North America, home-market shares in Global), so the change is computed within each database before the two are combined. It requires the previous report from the same database to have a fiscal year exactly one lower and both share counts to be positive. Like every other column, it comes from the report that is kept (Global when both databases have it), so in a year a firm moves from North America to Global the value is missing unless Global also has the previous year: of 462 such years, 11 have a value; of 82 moves from Global to North America, 54 do. The rule is our choice. 1,297,318 of the 1,591,800 annual reports have a value (796,078 of 1,010,030 Global, 501,240 of 581,770 North America). `accounting_data/quarterly.parquet` gets the column too, always missing, like the other annual-only items such as `emp`. No other column or row changes.
- New column `csho_c_gr1` in `accounting_data/annual.parquet`: `csho_gr1` with Compustat's `adjex_c` adjustment factor in place of `ajex` for North America (`csho × adjex_c`), the factor Stambaugh and Yuan (2017) use for net stock issues ([#374](https://github.com/bkelly-lab/jkp-data/pull/374)). Same rules as `csho_gr1`: previous report from the same database with a fiscal year exactly one lower, both share counts positive. Compustat Global has no `adjex_c`, so Global reports carry the `csho_gr1` value. On the current build, 474,970 of 581,811 North American annual reports have a value (501,257 for `csho_gr1`; `adjex_c` is missing more often than `ajex`), and where both have a value they differ in 8,156 reports. `accounting_data/quarterly.parquet` gets the column too, always missing. No other column or row changes.
- `distress` (the Campbell-Hilscher-Szilagyi score) now measures a stock's excess return and relative size against the S&P 500 in every country: EXRET = log(1 + return) - log(1 + S&P 500 return), RSIZE = log(market value / S&P 500 total market value), both from CRSP's monthly S&P 500 file. Before, both used the stock's own country market (its value-weighted return and its total market value). Fills and winsorization stay per country and month.
- Stambaugh-Yuan DISTRESS, US and ex US, is now one computation: the `distress` score with its accounting inputs timed by announcement dates instead of JKP's 4-month rule. A quarterly or annual report counts from the month after its earnings announcement (Compustat `rdq` in the US, IBES `anndats` elsewhere, or the end of the third month after the period end when there is none, as Stambaugh and Yuan do) until the firm's next report counts, also when the report has none of the inputs, as in Stambaugh and Yuan's code. A month gets no score when it is more than the firm's reporting interval plus 3 months after the period end of its latest report (our choice). A score enters the factors only once the firm's security has been in Stambaugh and Yuan's universe for that month and the 11 before it, as their code needs 12 months of the security's own history in their CRSP sample (a stock that moves from OTC to an exchange or reincorporates in the US starts anew). In the US the universe is their CRSP screen; ex US it is our main sample; months outside it count the security's full history. The US uses quarterly reports only. The score for a month sorts that month's return. Before, the US used Stambaugh and Yuan's code on our quarterly items, and ex US used `distress` lagged one month.
- New characteristic `csho_c_gr1` in the characteristics output: the annual `csho_c_gr1` above, on the usual accounting timing (public 4 months after the fiscal year-end, kept up to 18 months). It has no quarterly version.
- New characteristic `noai_at`: net operating assets with long-term investments kept in operating assets (Hirshleifer et al. 2004), over total assets 12 months earlier. It uses the new helper `noai_x` = `noa_x` + `ivao`, or Stambaugh and Yuan's `ceq` + `pstk` + `mib` + `dlc` + `dltt` - `che` when `noa_x` is missing (`noa_x` is missing whenever `ca_x` or `cl_x` is); missing `ivao`, `pstk` and `mib` count as zero, and `noai_x` needs `ceq` and `dlc`.
- Stambaugh-Yuan NOA, US and ex US, now comes from `noai_at` on Stambaugh and Yuan's annual timing (months 5-16 after the fiscal year-end); in the US a report is kept when the stock also has a linked report 12 months earlier. Before, the US computed the same ratio in the mispricing code with last year taken as the previous calendar year's report, and ex US used `noa_at` (which leaves out long-term investments) lagged one month.
- US Stambaugh-Yuan ROA now comes from jkp's quarterly `niq_at` (quarterly net income over `at_x` 3 months earlier), live from the month after the quarter's announcement until the next one, as before. As in Stambaugh and Yuan, a quarter keeps its ROA only when total assets (`at`, nonzero) were reported 3 months earlier (`at_x` also fills a missing `at` from liabilities and equity) and the stock's previous quarterly row is less than 6 months back, so a stock's first quarter has none. Before, the mispricing code divided `ni_qtr` by the previous quarterly row's `at`. Against Stambaugh and Yuan's code, 2,324 of 2.59 million stock-months (1963-2024) differ in coverage, after fiscal-year-end or company changes.
- `o_score` now follows Ohlson (1980) Model 1, as in Dichev (1998), the paper it cites: leverage is total liabilities over total assets (before: debt over total assets), and funds from operations is pretax income over total liabilities (before: pretax income plus depreciation); the weight on the change in net income is -0.521 (before: -0.52). It still uses the filled `_x` items. This changes `o_score`, its factor, and the safety score in quality-minus-junk. The documentation now states the formula the code uses (it showed an intercept of -1.37 and +1.43 on working capital).
- New characteristic `ni_atl1`: net income over total assets 12 months earlier (`ni_x` / lagged `at_x`), the lagged-assets counterpart of `ni_at`, as `op_atl1` and `gp_atl1` are of `op_at` and `gp_at`.
- Ex-US Stambaugh-Yuan ROA now uses jkp's quarterly `niq_at` times 4 (the annual scale), on the announcement timing of the DISTRESS accounting inputs (IBES announcement dates, otherwise 3 months after the quarter's end, with the same staleness cap); where no quarterly value is live, it uses the annual `ni_atl1` on Stambaugh and Yuan's annual timing (months 5-16 after the fiscal year-end). Before, it used `niq_at` lagged one month, which left out most of Japan and most countries before 2000, where quarterly data are missing.

## 02-12-2026
__Changes__:
- US Stambaugh-Yuan STOCK_ISSUE (net stock issues) now comes from `csho_c_gr1`: log(1 + `csho_c_gr1`), the fiscal-year change in Compustat shares outstanding adjusted with `adjex_c`, as Stambaugh and Yuan do. As in their Compustat extract, which holds only the annual reports linked to a CRSP permno, a permno's first linked report has no value. Where `csho_c_gr1` is missing, STOCK_ISSUE is missing. Before, it was computed from the factor code's own Compustat extract against the permno's previous linked report at any gap, and set to 0 when the current share count or `adjex_c` was missing or zero.

__Impact__:
- US STOCK_ISSUE, 1963-2016: 2,387,970 stock-months with a value, against 2,408,618 before (210 new, 20,858 dropped, mostly the former zeros); 99.79% of the stock-months in both are unchanged.
- US MGMT averages 6.84% a year, against 6.85% before and 6.92% for Stambaugh and Yuan; correlation with their monthly series 0.9975 (0.9976 before). SMB 5.51% (5.53% before, Stambaugh and Yuan 5.38%), correlation 0.9977 (0.9976). PERF is unchanged.

## 30-11-2026
__Changes__:
- New characteristic `acc_at`: balance-sheet accruals over the average of total assets now and 12 months earlier. It uses the new helper `acc_x` = yearly change in `cowc_x` + yearly change in `txp` - `dp`, the accruals of Sloan (1996) that Stambaugh and Yuan use.
- US Stambaugh-Yuan ACCRUAL_ADJ now comes from `acc_at`, kept only when `act`, `che`, `lct`, `dlc` and `txp` are reported this year and 12 months earlier, `dp` this year, and total assets are positive in both years. Before, it was computed with Stambaugh and Yuan's code on their own Compustat extract, with the previous annual report as last year at any gap.

__Impact__:
- `acc_at` is a new column in the characteristics output.
- US ACCRUAL_ADJ, 1963-2016: 2,022,308 stock-months with a value, against 1,897,459 before (147,003 new, 22,154 dropped); 99.35% of the stock-months in both are unchanged. US MGMT averages 6.85% a year, against 6.82% before and 6.92% for Stambaugh and Yuan's series; its correlation with their series is 0.9976 (0.9977 before). SMB and PERF are unchanged.

## 08-11-2026
__Changes__:
- ROW Stambaugh-Yuan mispricing and DHS factors now exclude returns that span a gap in a stock's return series, as the FF and HXZ factors already do: monthly returns with `ret_lag_dif` ≠ 1 and daily returns with `ret_lag_dif` > 5 days. Before, the mispricing factors (monthly, daily, and the daily returns behind DISTRESS volatility) and the DHS monthly factors treated a return accumulated over a trading halt as a one-period return. DHS daily already applied the rule.

__Impact__:
- To be measured on the next factors rerun.

## 20-10-2026
__Changes__:
- US `mktrf` in `ap_factors_monthly` and `ap_factors_daily` now follows Fama-French: CRSP common stocks (share codes 10/11), US-incorporated, listed on NYSE/AMEX/NASDAQ, weighted by the previous month's (day's) market equity of each permno. Weights are per permno, so every share class counts. The risk-free rate is unchanged: the CRSP 30-day T-bill, with the Fama-French `rf` as fallback (divided by 21 for daily). Non-US `mktrf` (`mkt_vw_exc`) and `market_returns*` are unchanged. This supersedes the 05-10-2026 statement that `mktrf` is unchanged.

__Impact__:
- US characteristics estimated against `mktrf` change: `beta_60m`, `resff3_12_1`, `resff3_6_1`, and from the daily factor `betabab_1260d`, `corr_1260d`, `beta_dimson_21d`, `betadown_252d`, `coskew_21d`, `ivol_capm_21d`, `ivol_capm_252d`, `ivol_ff3_21d`, `ivol_hxz4_21d`, `iskew_capm_21d`, `iskew_ff3_21d`, `iskew_hxz4_21d`.

## 14-10-2026
__Changes__:
- ROW DHS PEAD: the IBES ticker is now linked to the Compustat gvkey by SEDOL first, then CUSIP, then Compustat `ibtic`. Previously only `ibtic` was used, with the lowest gvkey kept per ticker. The IBES `cusip` field holds either a country code plus the first six SEDOL characters (matched to Compustat `sedol`) or an 8-character CUSIP (mostly Canada, matched to Compustat `cusip`). `ibtic` now only fills tickers that neither identifier links. Where the links disagree, `ibtic` often points to a renamed successor or an unrelated firm. Non-US IBES tickers reaching a world security: 44,935 → 54,941.

__Impact__:
- ROW PEAD (`pead_dhs`; characteristic `abr_dhs`), 2000–2025: ex-US market cap with an announcement return 58.4% → 62.7% (SAU 22.4% → 71.3%, CHN 50.9% → 61.0%, ARE 19.4% → 36.5%, NLD 55.5% → 63.3%, KOR 73.5% → 80.3%, IND 67.1% → 72.9%). 99.92% of existing `abr_dhs` stock-months are kept, 3,207 values change and 374k stock-months are new.
- PEAD factor months: MEX 160 → 175, NLD 184 → 197, ISR 34 → 46, BEL 38 → 45, SAU 153 → 159, IDN 168 → 174; ARE gains 15; ESP 219 → 216, DNK 118 → 115, SWE 278 → 277. Monthly correlation of `pead_dhs` with the previous series is 0.96–0.995 in the large markets (CAN 0.967, SAU 0.861).
- US PEAD and all other outputs are unchanged.

## 05-10-2026
This entry covers four international-coverage and definition changes to the factor-model outputs on the `factors_rep` branch. US factor returns are unchanged except US `rmw_ff`/`smb_ff5` from 2010-07 (item 3).

__Changes__:
1. World Stambaugh-Yuan mispricing universe: stocks whose prior-month market equity is below the NYSE 1st percentile (`size_grp == "nano"`) are excluded, instead of the $5 USD price floor. A USD price floor is not comparable across currencies (it removed 71% of Chinese, 59% of Hong Kong and 96% of Indonesian market cap); excluding nano caps reproduces what the $5 floor does in the US (micro caps stay, ~80% of nano caps go). The US keeps the $5 floor.
2. ROW DHS PEAD announcement dates now include annual (ANN) IBES records alongside quarterly (QTR) and semiannual (SAN). Each announcement carries a staleness limit by periodicity (QTR 6, SAN 9, ANN 15 months); one announcement per fiscal period end, earliest date first.
3. US FF operating profitability (`op_ff`) uses book equity plus total minority interest, `coalesce(mibt, mib + mibn)`, in the denominator. Since 2009 Compustat reports the redeemable (`mib`) and non-redeemable (`mibn`) parts separately, so `mib` alone missed most minority interest after 2009.
4. World FF operating profitability (`op_ff`) is now `(ebitda_x − coalesce(xint, 0)) / (be_x + coalesce(mibt, mib + mibn))`: a missing interest expense counts as zero (French's missing-component rule, as in the US) and the denominator adds total minority interest. Previously `ope_x / be_x`, null whenever `xint` was missing.
5. Standardized accounting data: `mibt` (total minority interest) and `mibn` (non-redeemable minority interest) are added to `acc_std_ann`/`acc_std_qtr`, USD-converted like the other balance-sheet items.

__Output folder__:
- `accounting_data/annual.parquet` and `accounting_data/quarterly.parquet` — new columns `mibt`, `mibn`.
- No columns are added or removed elsewhere.

__Impact__:
- World mispricing (`smb_mispricing`, `mispricing_mgmt`, `mispricing_perf`; characteristics `mispricing_mgmt`/`mispricing_perf`): share of market cap with both scores, 2000–2025, CHN 24% → 83%, HKG 30% → 65%, TWN 32% → 83%, IND 56% → 74%, GBR 64% → 82%; factor months CHN 204 → 312, HKG 18 → 290, TWN 149 → 305, and IDN/SGP/THA/MYS from 0 to ~300. ESP loses months (307 → 288) because admitting more stocks thins a performance-leg bucket.
- ROW PEAD (`pead_dhs`; characteristic `abr_dhs`): ex-US market cap with an announcement return 54.7% → 57.8%; +696k new stock-months, 20k existing values change (mostly Japan, where the ANN date precedes the QTR fourth-quarter date). PEAD months HKG 232 → 312, AUS 226 → 311, GBR 253 → 307, FRA 247 → 301, DEU 256 → 309.
- US `rmw_ff`/`smb_ff5` change from 2010-07 (186 months); US RMW correlation with Ken French's series in the 2010s rises from 0.986 to 0.990 and the full-sample annualized mean moves from 3.07% to 3.19% (French: 3.19%, 2026-08 vintage). US `op_ff` changes for affected firms from fiscal 2009.
- World `op_ff` coverage rises from 92.4% to 94.1% of ex-US market cap (MEX 84% → 93%, CHN 86% → 92%, SAU 88% → 92%); RMW months CHN 294 → 312, SAU 210 → 234, MEX 300 → 312, BRA 222 → 234, ARE 167 → 148. World `rmw_ff`/`smb_ff5` change in every country (RMW correlation with the previous series ≥ 0.93 in most markets).
- Changed characteristics in `world_data.parquet`: `mispricing_mgmt`, `mispricing_perf`, `abr_dhs`, `op_ff`. No other characteristic reads the changed inputs.

## 15-07-2026
__Changes__:
- Applied the daily `zero_obs < 10` quality screen only to Compustat-sourced rows; CRSP stock-months with many zero-return days are no longer dropped from daily return-based characteristics and market correlation inputs
- Made the Gao–Ritter NASDAQ dealer-volume `/1.6` window inclusive of 2003-12-31 (CRSP Polars helper and Compustat SECD/SECM SQL), matching the documented schedule

## 10-07-2026 ([#171](https://github.com/bkelly-lab/jkp-data/pull/171))
This entry covers the factor-model work on the `factors_rep` branch, which rebuilds the asset-pricing factor outputs on pure CRSP CIZ v2 (`msf_v2`/`dsf_v2`) and extends them to four models with international (per-country) coverage: Fama-French (FF3/FF5 + momentum), Hou-Xue-Zhang (q-factor), Mispricing (Stambaugh-Yuan), and the new DHS (Daniel-Hirshleifer-Sun) behavioral factors.

__Changes__:
- Added the DHS behavioral factors: FIN (financing, worldwide) and PEAD (post-earnings-announcement drift, international via IBES earnings-announcement dates bridged to the global security universe).
- Extended FF/HXZ/Mispricing to per-country international coverage on CIZ v2, added FF5 (RMW/CMA) and momentum, and split HXZ into the `me_hxz`/`ia_hxz`/`roe_hxz` q-factors.
- Extended FF3 SMB/HML back to 1926 (Davis-Fama-French hand-collected book-equity splice); HXZ US factors start in 1972 with the RDQ gate over the full sample; fixed run-to-run nondeterminism in HXZ ROE and Mispricing.

__Output folder__ (`other_output/`):
- `ap_factors_monthly.parquet` (keyed by `excntry, eom`) and `ap_factors_daily.parquet` (keyed by `excntry, date`) — factor-return columns are now `mktrf`, `smb_ff3`, `smb_ff5`, `hml_ff`, `rmw_ff`, `cma_ff`, `umd_ff`, `me_hxz`, `ia_hxz`, `roe_hxz`, `smb_mispricing`, `mispricing_mgmt`, `mispricing_perf`, `fin_dhs`, `pead_dhs`. `mktrf` is unchanged; the previous `smb_ff` is now `smb_ff3` (plus new `smb_ff5`) and `hml` is now `hml_ff`; the previous q-factor columns `inv`, `roe`, `smb_hxz` are replaced by `ia_hxz`, `roe_hxz`, `me_hxz`; `rmw_ff`, `cma_ff`, `umd_ff` and all Mispricing/DHS columns are new.
- `ap_factors_characteristics.parquet` — new output file (per-stock sort variables, keyed by `id, eom`): `me_ff`, `beme_ff`, `op_ff`, `inv_ff`, `umd_ff`, `me_hxz`, `ia_hxz`, `roe_hxz`, `mispricing_mgmt`, `mispricing_perf`, `ns_dhs`, `ir_dhs`, `abr_dhs`.
- Characteristics data set — `characteristics/world_data.parquet` (the combined panel) and the per-country `characteristics/{excntry}.parquet` files now carry the per-stock factor sort variables, joined from `ap_factors_characteristics` on `id, eom`. New columns: `me_ff`, `beme_ff`, `op_ff`, `inv_ff`, `umd_ff`, `me_hxz`, `ia_hxz`, `roe_hxz`, `ns_dhs`, `ir_dhs`, `abr_dhs`. `mispricing_mgmt` and `mispricing_perf` were already present (previously from `mp_factors`) and keep their names.
- Naming note: several of these factor sort variables measure quantities JKP already computes under its own names (e.g. `beme_ff` vs `be_me`, `op_ff` vs `ope_be`, `inv_ff`/`ia_hxz` vs `at_gr1`, `roe_hxz` vs `ni_be`/`niq_be`, `ns_dhs` vs `chcsho_12m`). We keep the name each original factor model uses so the columns are easy to identify with their source model. For the US we follow the strict original-model construction; for the rest of the world we take a more flexible approach that may reuse JKP's definition.
- Characteristics data set — new characteristic `eqnpo_60m` (60-month net equity payout, `log(RI_t/RI_t-60) - log(ME_t/ME_t-60)`), computed alongside the existing `eqnpo_1m/3m/6m/12m` horizons and included in `world_data.parquet` and the per-country files. No factor portfolio is constructed for it. This brings the characteristic count to 407.
- Other output-folder files (`market_returns*`, `*cutoffs*`) are unchanged. No output file is removed.

__Impact__:
- Adds international coverage and the DHS/Mispricing/FF5/momentum series across the factor outputs, and adds the 11 new factor sort variables above to the per-country and combined characteristics files. In the monthly/daily factor files the columns `smb_ff`, `hml`, `inv`, `roe`, and `smb_hxz` are renamed/superseded (see above); consumers keying on those names must update.
- As a result, these changes propagate to all factor-dependent characteristics and materially affect the values of the factors and characteristics associated with `mispricing_mgmt`, `mispricing_perf`, `iskew_ff3_21d`, `resff3_12_1`, `resff3_6_1`, `ivol_ff3_21d`, `iskew_hxz4_21d`, and `ivol_hxz4_21d` throughout the sample.
- Non-US `beta_dimson_21d` changes: `mkt_lead_lag` now excludes null-`mktrf` rows introduced by the `ap_factors_daily` full join. ROW FF/HXZ factor legs now exclude gap-spanning returns (`ret_lag_dif` screen) and null out stale ME weights after listing gaps.
- World Stambaugh-Yuan DISTRESS inputs are now FX-converted to USD with consistent units.
- `me_ff`/`me_hxz` characteristics for US stocks are now in USD millions (previously USD thousands).
- US mispricing factor history is no longer truncated by late thin months.
- DHS ROW FIN: the book-equity guard now uses JKP's standardized `be_x` for the prior fiscal year (joined by gvkey) instead of the prior-June `be_me` ratio, matching the US BE-level construction. Guard availability rises from 68.0% to 74.3% of ROW June firm-observations; `fin_dhs` gains 43 country-months and ROW FIN values shift from the broader eligible pool (US and PEAD unaffected).
- DHS ROW IR now comes from the new `eqnpo_60m` JKP characteristic it duplicates (`IR = -eqnpo_60m` at the June formation; verified value-identical where both defined, corr 1.000). JKP's endpoint-only guards replace the previous 60-of-60 contiguous-month window gate, a strict coverage superset: ROW June IR observations rise 18.7% (612,794 to 727,099), `ir_dhs` availability in the characteristics files rises 11%, and monthly `fin_dhs` nets +76 country-months (+167/-91; the losses are small-market months where re-ranked buckets fall below the minimum stock count). ROW FIN values shift from the broader eligible pool (changed-month correlation 0.986; US and PEAD unaffected).
- DHS ROW PEAD announcements now include semiannual (SAN) IBES records alongside quarterly (QTR). Semiannual-reporting markets carry their interim announcements under SAN (IBES reclassified UK interims from QTR to SAN in 2008), so their PEAD pools fell below the minimum-stocks breakpoint gate. Restoring them extends `pead_dhs` in those markets (GBR resumes after 2016-06 and now runs 2003-12 to 2025-12, 85 to 255 country-months; AUS gains coverage outright; +824 monthly country-months overall) and raises `abr_dhs` availability 6.5%. Previously covered months re-rank over the larger pools (changed-month correlation 0.91); US PEAD (fundq RDQ path) and FIN are byte-identical.
- DHS ROW PEAD announcement bridge widened twice more: the IBES ticker link now reads both Compustat security masters (`comp_g_security` + `comp_security`; ex-US firms filed under NA coverage previously never bridged — Canada gains `pead_dhs` outright, 438 country-months 1989-06 to 2025-12), and the EPS-only measure filter is dropped (announcement dates are measure-agnostic; FFO/NAV/other-primary reporters now contribute — JPN +88, ZAF +89 country-months). The staleness gate is periodicity-aware (9 months for semiannual-sourced announcements vs 6 for quarterly), recovering the tail months of each semiannual cycle. Net +863 monthly `pead_dhs` country-months; `abr_dhs` availability +14%; US PEAD and FIN byte-identical.
- FF ROW June universe: the Dec(t-1) market-equity join is now left instead of inner (US parity) — June stocks without a prior-December ME (new listings, thin Decembers) stay in the OP/INV sorts with null BEME. HML/SMB(FF3)/UMD are unchanged (B/M sorting still requires Dec ME); `rmw_ff`, `cma_ff`, and `smb_ff5` gain country-months (+141/+120/+105 monthly) and re-rank in thin markets (changed-month correlations 0.74/1.00/0.84, revisions concentrated in small and emerging markets; US byte-identical). The ROW returns panel also no longer requires a Compustat gvkey link (US parity; no effect on current data — ex-US securities all carry gvkeys).
- World mispricing MOMENTUM, COMPOSITE_ISSUE, and STOCK_ISSUE now come from the JKP characteristics they duplicate (`ret_12_1`, `-eqnpo_12m`, `log(1+chcsho_12m)`, verified value-identical where both defined). JKP's endpoint guards widen coverage where the old zero-missing window gates rejected firms: ROW `mispricing_mgmt`/`mispricing_perf` gain 67 country-months and values shift from the re-ranked pools (corr 0.9999 / 0.94 vs the previous construction; US unaffected).
- HXZ fixes: US ROE uses year-month announcement gating; US universe keeps stocks with security-info window gaps (null `siccd`).

## 10-07-2026
__Changes__:
- Applied an adapted version of the Bessembinder, Chen, Choi, and Wei (2023) data corrections to the Compustat daily security files (North America and Global). Decimal-shift price errors are detected and rescaled (single- and multi-period spike-and-reversal); observations that cannot be reliably repaired are dropped (low trading volume, zero AJEXDI, sub-threshold price or market equity, long data gaps, implausible shares-outstanding and market-equity jumps, return/market-equity mismatches, and initial-observation ratio errors). The multi-period search is adapted for daily data (symmetric windows over a priority set of 1, 2, 3, 5, 10, and 21 trading days). For more details, please look at the [release notes](documentation/compustat_correction/compustat_correction.html)
- Recovered returns for never-dividend securities by substituting `trfd = 1` in `gen_comp_dsf` when a security never pays a dividend, so its price return equals its total return instead of being dropped as a missing total-return factor
- Added a post-correction return screen: Compustat returns above 1000% (`ret` > 10) that survive the price correction are set to null in `gen_returns_df` as residual, unrepairable data errors
- The impact concentrates outside the United States; US factor series are largely unchanged because US observations are sourced primarily from CRSP rather than Compustat

## 04-07-2026
__Changes__:
- Replaced `crsp_shrcd` and `crsp_exchcd` with `primaryexch` and `conditionaltype` in the characteristics output ([#205](https://github.com/bkelly-lab/jkp-data/pull/205))

## 27-04-2026
__Changes__:
- Added `mkt_vw_cap_exc` (cap-weighted excess market return) to market returns output ([#81](https://github.com/bkelly-lab/jkp-data/pull/81))

## 22-04-2026
__Changes__:
- Fixed a case-sensitivity bug in the Fama-French 49 industry classification that left some stocks unclassified ([#78](https://github.com/bkelly-lab/jkp-data/pull/78))
- Fixed non-deterministic deduplication in the Compustat preparation step, which could cause output to differ slightly between runs ([#83](https://github.com/bkelly-lab/jkp-data/pull/83))

## 14-04-2026
__Changes__:
- Default screening filters are now applied before saving output, consistent with the documentation ([#68](https://github.com/bkelly-lab/jkp-data/pull/68))

## 05-03-2025 [Factor data set]
__Changes__:
- Added 2024 data
- moved world_data_prelim from scratch to work folder
- updated market returns macro to add a capped value option
- corrected error in o-score calculation
- added end_date filter in macros saving daily and monthly returns 

## 11-03-2024 
__Changes__:
- Added 2023 data
- Updated the country classification according the latest MSCI market classification

## 03-03-2023 
__Changes__:
- Added 2022 data
- Added 'me' (market equity) and 'ret' (total return) and removed 'source_crsp' from daily return files

__Impact__:
- Replication rate: 83.2% 

## 30-06-2022 [Paper data set] 

__Changes__:
- Changed name of "Skewness" cluster to "Short-Term Reversal"

__Impact__:
- Replication rate: 82.4% 

## 08-02-2022 

__Changes__:
- Fix error in the construction of intrinsic_value. Previously, we failed to scale intrinsic_value by market equity as done in Frankel and Lee (1998). We call the new characteristic ival_me and keep intrinsic_value in the data set. The alpha of the new factor based on ival_me is significantly different from zero, while the factor based on intrinsic_value is insignificant.

__Impact__:
- Replication rate: 82.4% (added 2020 data)


## 16-11-2021 

__Changes__:
- Changed return cutoffs to depend on all stocks, instead of only stocks from CRSP.
- Added monthly and daily returns to the output folder. 
- Changed the 'source' (character) column to 'source_crsp' (integer),. source_crsp is 1 if CRSP is the return data source.
- Changed the 'id' column from character to integer. For stocks from CRSP, the id is just their permno. For stocks from Compustat, the first digits is 1 if the stocks is traded on a US exchange, 2 if it's traded on a Canadian exchange, and 3 otherwise. The next two digits are the IID from Compustat, and the remaining six digits are the gvkey.  
- Adapted the primary_sec column such that all observations from CRSP have primary_sec=1. 
- Previously, we treated a zero return as a missing observation. Now, we have removed this screen, such that a zero return is treated like any other return. 
- Previously, we winsorized daily returns, market equity, and dollar volume, before creating charactersitics based on daily stock market data. Now, we have removed this winsorization, and daily characteristics are based on the raw data. 
- Added the option to create daily factor return in the portfolios.R code.
- Added the option to create industry returns in the portfolios.R code.

__Impact__:
- Replication rate: 83.2%

## 27-08-2021 

__Changes__:
- Fixed a bug regarding how daily delisting returns from CRSP is incorporated.
- Added indfmt='FS' to the international accounting data. 

__Impact__:
- Replication rate: 83.2%

## 14-06-2021 

__Changes__:

- We changed the winsorization scheme. First, we removed the 0.01%/99.9% winsorization of market equity in all countries. Second, we removed the winsorization of returns from the CRSP database. For Compustat returns, we set returns above (below) the 99.9% (0.01%) of CRSP returns in the same month, to that level. In other words, we base our winsorization of Compustat data on CRSP data from the same month. 
- We made several changes to the code for easier usability. Notably, the updated `main.sas` file returns a zip folder called "output" in the scratch folder, which contains all data neccesary to re-produce the results in the paper.  

__Impact__:

- Replication rate: 83.2%
- The revisions impacted all factors slightly, but the overall results are qualitatively very similar. 

## 02-19-2021 

__Changes__:

- Previously we did not exclude securities that are only traded over the counter. In the new version of the data set, we include an indicator column "exch_main" to exclude non-standard exchanges. In the US, the main exchanges are AMEX, NASDAQ and NYSE. Outside of the US, we exclude over the counter exchanges, stock connect exchanges in China and cross-country exchanges such as BATS Chi-X Europe. The documentation includes a full list of the excluded exchanges.  
- Included SIC, NAICS and GICS industry codes.

__Impact__:

- Replication rate: 84.0%. 
- Excluding non-standard exchanges mainly affected the US. By December 2019, the number of stocks in the US dropped from 5,256 to 4,102 (-22%) after adding the new 'exch_main' screen. The excluded securities are mainly tiny stocks traded over the counter, so the aggregate market cap only dropped by 2%. The change also mostly affected post 2000 data, because over the counter observations in Compustat are very rare before this point in time.    
- The change had a small effect outside of the US, because of our 'primary_sec' screen. It's very rare for Compustat to identify a security traded on a non-standard exchange as the primary security of a firm. 
- Because the changes mainly affected tiny stocks, our results did not change much. Across the 153 factors in the US, Developed and Emerging regions, the change in posterior monthly alpha ranged from -0.06% to +0.07.

## 02-15-2021

__Changes__:

- A bug caused _ivol_ff3_21d_, _iskew_ff3_21d_, _ivol_hxz4_21d_ and _iskew_hxz4_21d_ to require 17 (ff3) and 18 (hxz) observations for a valid estimate. Consistent with our original intent, we now require at least 15 observations for a valid estimate.    

__Impact__:

- Replication Rate: 84.0%. 
- The changes had a negligible effect on the affected factors.

## 02-01-2021 

__Changes__:

- Fixed a small bug in the bidask_hl() macro.
- When creating asset pricing factors (FF and HXZ), we previously required at least 5 stocks in a sub-portfolio (e.g. small stocks with high BM) for the observation to be valid. This led to missing observation in the 1950's for small stocks with low bm. We lowered this requirement to at least 3 stocks. Furthermore, when creating asset pricing factors, we changed the breakpoints to be based on NYSE stocks in the US instead of non-microcap stocks. Outside of the US, breakpoints are still based on non-microcap stocks.
  
__Impact__:

- Replication Rate: 84.0% 
- The _bidaskhl_21d_ factor changed slightly but is still significantly negative in all regions. The US factor IR changed from -0.11 to -0.09.
- The change in asset pricing factor generally didn't affect the results much.

## 01-25-2021
__Changes__:

- Changed residual momentum characteristics (resff3_12_1 & resff3_6_1) to be scaled with the standard deviation of residuals consistent with Blitz, Huij and Mertens (2011). 
- Fixed error in creating _qmj_prof_. The issue was that the _oaccruals_at_ used the value instead of the z-score of ranks. This effectively meant that accruals didn't impact the profitability score. 
- Fixed error for annual seasonality characteristics (factor names starting with seas_ and ending with _an). There was a bug in the screening procedure which meant that the characteristic for one stock could use information from an unrelated stock. 
- Rounding issues when converting a .csv file to an excel file, caused the zero_trades_* variables to not have any decimals which made the turnover tie-breaker ineffective.
- Standardized unexpected earnings (niq_su) and sales (saleq_su) is computed as the actual value minus the expected value (standardized by the standard deviation of this change). Before, the expected value was computed as the mean yearly change over the last 8 quarters added to the last quarterly value. Now the expected value is the same mean yearly change, but added to the quarterly value 4 quarters ago consistent with Jegadeesh and Livnat (2006).
  
__Impact__:

- Replication Rate: 84.0%
- The change to the residual momentum variables, made them slightly weaker. As an example, the monthly OLS information ratio of the US resff3_12_1 factor dropped from 0.33 to 0.28. 
- The _qmj_prof_ change made _qmj_prof_ and _qmj_ slightly stronger. As an example, the monthly OLS information ratio of the US _qmj_prof_ factor increased from 0.16 to 0.22.  
- The seasonality fix didn't have a large qualitative impact for the US factors, but did have a large positive effect outside of the US. As an example, the OLS IR of the developed market _seas_11_15an_ factor changed from -0.06 to 0.11.   
- The zero_trades where missing in the developed market because of too few non-missing observations. The developed market zero trades factors are generally strong and the IR ranges from 0.07 to 0.20. Similarly, The Emerging market zero trades factors where slightly negative before. After, the factors are strong with IRs ranging from 0.14 to 0.17. The US market zero trades factors improved slightly. The IR of zero_trades_21d has the most notable increase from 0.05 to 0.09.   
- The standardized unexpected sales (saleq_su) variable went from a significant IR of 0.12 to an insignificant IR of 0.05. This explains the drop in the replication rate. On the other hand, niq_su increased from 0.11 to 0.19.

## 01-15-2021 
__Changes__:

  - Base data set used in the first online version of Jensen, Kelly and Pedersen (2021).
  
__Impact__:

- Replication Rate: 84.9%
