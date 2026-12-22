from __future__ import annotations

import contextlib
import functools
import operator
import os
import queue
import re
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date
from math import exp, sqrt
from pathlib import Path
from typing import Literal, TypeVar

import duckdb
import polars as pl
import polars_ds as pds
import polars_ols  # noqa: F401 - required for least_squares method on polars expressions
from polars import col

# isort: split
import numpy as np
from numba import get_num_threads, njit, prange

from .compustat_correction import (
    apply_screen,
    correct_decimal_errors,
    screen_stock_months,
)
from .config import (
    ABR_MAX_AGE_MONTHS,
    ABR_MAX_RET_LAG_DAYS,
    ABR_MIN_DAYS,
    ABR_REGULAR_DAY_SHARE,
    ABR_WINDOW,
    ANNOUNCEMENT_MAX_LAG_MONTHS,
    BE_DEFERRED_TAX_END_YEAR,
    CALENDAR_RUN_MAX_GAP_DAYS,
    CMP_MIN_STD,
    CMP_SIZE_GROUPS,
    COMPUSTAT_RP_PERIODICITY,
    CORRECTION_SPILL_COMPRESSION,
    CRSP_V_PRICE_CHANGE_TOL,
    DAILY_TURNOVER_FIXED_POINT_SCALE,
    DFF_BE_FIRST_YEAR,
    DHS_FIRST_YEAR,
    DHS_IR_MONTHS,
    DHS_NS_NEG_BREAKPOINT,
    DHS_NS_POS_BREAKPOINT,
    DHS_QUINTILE_BREAKPOINTS,
    DISTRESS_ACC_INPUTS,
    DISTRESS_BETAS,
    DISTRESS_DAYS_PER_YEAR,
    DISTRESS_DECAY,
    DISTRESS_LAG_MAX_GAP_MONTHS,
    DISTRESS_MIN_ADJ_BE,
    DISTRESS_MIN_STOCKS,
    DISTRESS_PRICE_CAP,
    DISTRESS_WINSOR,
    DOWNLOAD_SPLIT_FIRST_YEAR,
    END_DATE,
    FACTOR_BP_HI_Q,
    FACTOR_BP_LO_Q,
    FACTOR_MIN_STOCKS_BP,
    FACTOR_MIN_STOCKS_PF,
    FF_CCM_BACKDATE_FROM,
    FF_CCM_BACKDATE_MAX_YEARS,
    FF_CCM_BACKDATE_THROUGH,
    FF_JUNE_SORTS,
    FF_RET_MAX_GAP_DAYS,
    FF_UMD_DAILY_LOOKBACK,
    FF_UMD_DAILY_SKIP,
    FF_UMD_MIN_DAYS,
    FF_UMD_MIN_MONTHS,
    FF_UMD_MONTHLY_LOOKBACK,
    FF_UMD_MONTHLY_SKIP,
    FF_US_BP_EXCLUDE_NAICS,
    FF_US_BP_EXCLUDE_SIC,
    HXZ_ROW_START,
    HXZ_US_ROE_MAX_LAG_MONTHS,
    HXZ_US_START,
    MAIN_FILTERS,
    NI_AT_MIN_STD,
    QTR_TO_ANNUAL_SCALE,
    REPORT_FALLBACK_MONTHS,
    REPORT_STALE_EXTRA_MONTHS,
    RES_MOM_MIN_STD,
    RET_MIN_STD,
    SY_ANNUAL_JKP_CHAR,
    SY_ANOMALIES,
    SY_DISTRESS_MIN_SEC_MONTHS,
    SY_EXUS_EXCLUDED_SIZE_GRP,
    SY_EXUS_SIZE_POOL_GRPS,
    SY_EXUS_START,
    SY_LAG_M,
    SY_MGMT_ANOMALIES,
    SY_MIN_ANOMALIES,
    SY_MIN_OBS_EXUS,
    SY_MIN_OBS_US,
    SY_MIN_STKS_EXUS,
    SY_MIN_STKS_US,
    SY_MOM_RETURNS,
    SY_POSITIVE_ANOMALIES,
    SY_ROA_MAX_QTR_GAP_M,
    SY_SCORE_HIGH_Q,
    SY_SCORE_LOW_Q,
    SY_SIZE_Q,
    SY_START_FACTOR,
    SY_US_MIN_PRC,
    TRADING_DAYS_DUCKDB_MEMORY_LIMIT,
    US_EXCNTRY,
)
from .output_writer import write_dataframe
from .paths import (
    DataPaths,
    get_dff_be_path,
    get_fx_cad_backfill_path,
)
from .wrds_connection import (
    _attach_wrds,
    _install_postgres_extension,
    _sql_literal,
    gen_wrds_connection_info,
    wrds_password_env,
)


def fl_none():
    return pl.lit(None).cast(pl.Float64)


def bo_false():
    return pl.lit(False).cast(pl.Boolean)


def measure_time(func):
    """
    Description:
        Decorator to time a function and print start/end timestamps and elapsed minutes:seconds.

    Steps:
        1) Record start time and print function name + start.
        2) Execute the wrapped function and capture result.
        3) Record end time; compute and print duration.
        4) Return the original result.

    Output:
        Prints timing info to stdout; returns wrapped function's result.
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()
        print(f"Function       : {func.__name__.upper()}", flush=True)
        print(
            f"Start          : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}",
            flush=True,
        )
        result = func(*args, **kwargs)
        end_time = time.time()
        print(
            f"End            : {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}",
            flush=True,
        )
        # Calculate total seconds
        total_seconds = end_time - start_time
        # Calculate minutes and seconds
        minutes = int(total_seconds // 60)
        seconds = total_seconds % 60
        print(f"Execution time : {minutes} minutes and {seconds:.2f} seconds", flush=True)
        print()
        return result

    return wrapper


@measure_time
def setup_folder_structure(paths: DataPaths) -> None:
    """
    Description:
        Create the pipeline's folder structure under the user-specified output directory.

    Steps:
        1) Create directories: raw_tables, raw_data_dfs, characteristics, return_data, accounting_data, other_output, portfolios.
        2) Copy the data README (license and citation info) into the output directory.

    Output:
        Folders created on disk (no return value).
    """
    from .paths import get_data_readme_path

    paths.interim_dir.mkdir(parents=True, exist_ok=True)
    (paths.interim_dir / "raw_data_dfs").mkdir(exist_ok=True)
    paths.raw_tables_dir.mkdir(parents=True, exist_ok=True)
    (paths.processed_dir / "characteristics").mkdir(parents=True, exist_ok=True)
    (paths.processed_dir / "return_data" / "daily_rets_by_country").mkdir(
        parents=True, exist_ok=True
    )
    (paths.processed_dir / "accounting_data").mkdir(parents=True, exist_ok=True)
    (paths.processed_dir / "other_output").mkdir(parents=True, exist_ok=True)
    (paths.processed_dir / "portfolios").mkdir(parents=True, exist_ok=True)
    shutil.copy2(get_data_readme_path(), paths.base_dir / "README.md")


def collect_and_write(df, filename):
    """
    Description:
        Collect a Polars LazyFrame and write to Parquet.
        Used for interim files during pipeline execution in main.py.

        Note: For final output files (in portfolio.py), use write_dataframe() from
        output_writer module instead. write_dataframe() ensures .parquet extension and
        integrates with CSV conversion at pipeline end.

    Steps:
        1) df.collect().
        2) write_parquet(filename).

    Output:
        Parquet file at `filename`.
    """
    df.collect().write_parquet(filename)


def _duckdb_connect(paths: DataPaths, database: Path | None = None) -> duckdb.DuckDBPyConnection:
    """
    Description:
        Open a DuckDB connection for a pipeline step.

    Steps:
        1) Connect to `database`, or in memory when None.
        2) Use as many threads as CPUs this process may run on (the Slurm allocation, not the
           node; os.cpu_count() reports the node).
        3) Spill to interim/__duckdb_tmp, never the working directory.

    Output:
        DuckDB connection; use it as a context manager so it closes on every exit path.
    """
    if hasattr(os, "sched_getaffinity"):
        threads = len(os.sched_getaffinity(0))
    else:  # macOS has no CPU affinity
        threads = os.cpu_count()
    return duckdb.connect(
        str(database) if database else ":memory:",
        config={
            "threads": threads,
            "temp_directory": (paths.interim_dir / "__duckdb_tmp").as_posix(),
        },
    )


def sic_naics_aux(filename):
    """
    Description:
        Load SIC/NAICS from a Compustat security header parquet and standardize column names.

    Steps:
        1) Read parquet lazily.
        2) Select gvkey, datadate, map sich→sic and naicsh→naics.
        3) Drop duplicates.

    Output:
        LazyFrame with unique (gvkey, datadate, sic, naics).
    """
    df = (
        pl.scan_parquet(filename)
        .select(
            [
                "gvkey",
                "datadate",
                col("sich").alias("sic"),
                col("naicsh").alias("naics"),
            ]
        )
        .unique()
    )
    return df


def comp_hgics_aux(filename):
    """
    Description:
        Load Compustat GICS (global sub-industry) histories.

    Steps:
        1) Scan parquet lazily; drop null gvkey.
        2) Select gvkey, indfrom, indthru, gsubind→gics.
        3) Unique rows.

    Output:
        LazyFrame with distinct GICS intervals per gvkey.
    """
    df = (
        pl.scan_parquet(filename)
        .filter(col("gvkey").is_not_null())
        .select(["gvkey", "indfrom", "indthru", col("gsubind").alias("gics")])
        .unique()
    )
    return df


def sec_info_aux(filename):
    """
    Description:
        Load security status info (listing/Delisting) from a parquet.

    Steps:
        1) Scan parquet lazily.
        2) Select gvkey, iid, secstat, dlrsni.

    Output:
        LazyFrame of security status fields.
    """
    df = pl.scan_parquet(filename).select(["gvkey", "iid", "secstat", "dlrsni"])
    return df


def ex_country_aux(filename):
    """
    Description:
        Map exchange codes to country codes.

    Steps:
        1) Scan parquet lazily.
        2) Select exchg, excntry.
        3) Deduplicate.

    Output:
        LazyFrame of unique (exchg, excntry) mappings.
    """
    df = pl.scan_parquet(filename).select(["exchg", "excntry"]).unique()
    return df


def header_aux(paths: DataPaths) -> None:
    """
    Description:
        Build a unified Compustat header table combining NA and Global sources (one row per gvkey).

    Steps:
        1) Read the NA and Global company headers in place with DuckDB.
        2) Select gvkey, prirow, priusa, prican from each.
        3) Keep one row per gvkey: the Global header's row when the gvkey is in both, as
           prefer_global does for accounting data. (The SAS code kept the NA header's row; the
           two headers agree on these codes for every shared gvkey in current data.)
        4) Write to raw_data_dfs/__header.parquet.

    Output:
        Parquet header file with unique gvkey rows.
    """
    company = (paths.raw_tables_dir / "comp_company.parquet").as_posix()
    g_company = (paths.raw_tables_dir / "comp_g_company.parquet").as_posix()
    out = (paths.interim_dir / "raw_data_dfs" / "__header.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            SELECT DISTINCT ON (gvkey) gvkey, prirow, priusa, prican
            FROM (
                SELECT gvkey, prirow, priusa, prican, 0 AS src FROM read_parquet('{g_company}')
                UNION ALL
                SELECT gvkey, prirow, priusa, prican, 1 AS src FROM read_parquet('{company}')
            )
            ORDER BY gvkey, src
        ) TO '{out}' (FORMAT PARQUET)
        """)


def gen_firmshares(paths: DataPaths):
    """
    Description:
        Build a unified table of Compustat-reported shares outstanding and split factors
        from quarterly (FUNDQ) and annual (FUNDA) NA files.

    Steps:
        1) Read FUNDQ and FUNDA in place with DuckDB.
        2) Filter to INDL/STD/D/C rows with non-null shares & adj. factors.
        3) SELECT {gvkey, datadate, cshoq→csho_fund, ajexq→ajex_fund} from FUNDQ.
        4) UNION ALL with FUNDA {csho→csho_fund, ajex→ajex_fund}.
        5) Keep one record per (gvkey, datadate): FUNDQ over FUNDA (as SAS's union order
           and stable nodupkey sort do). When a fiscal year-end change leaves two quarterly
           records on one date, keep the one with a fiscal quarter, then the highest fyr.
        6) Write to raw_data_dfs/__firm_shares1.parquet.

    Output:
        Parquet: raw_data_dfs/__firm_shares1.parquet (gvkey, datadate, csho_fund, ajex_fund),
        unique on (gvkey, datadate).
    """
    fundq = (paths.raw_tables_dir / "comp_fundq.parquet").as_posix()
    funda = (paths.raw_tables_dir / "comp_funda.parquet").as_posix()
    out = (paths.interim_dir / "raw_data_dfs" / "__firm_shares1.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            SELECT DISTINCT ON (gvkey, datadate) gvkey, datadate, csho_fund, ajex_fund
            FROM (
                SELECT gvkey, datadate, cshoq AS csho_fund, ajexq AS ajex_fund, 0 AS source_rank, fqtr, fyr
                FROM read_parquet('{fundq}')
                WHERE indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C' AND cshoq IS NOT NULL AND ajexq IS NOT NULL

                UNION ALL

                SELECT gvkey, datadate, csho AS csho_fund, ajex AS ajex_fund, 1 AS source_rank, NULL AS fqtr, fyr
                FROM read_parquet('{funda}')
                WHERE indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C' AND csho IS NOT NULL AND ajex IS NOT NULL
            )
            ORDER BY gvkey, datadate, source_rank, fqtr IS NULL, fyr DESC
        ) TO '{out}' (FORMAT PARQUET)
        """)


def gen_prihist_files(paths: DataPaths):
    """
    Description:
        Extract Compustat security history “primary listing” flags (ROW/USA/CAN) with date
        intervals from NA and Global history tables.

    Steps:
        1) Read comp_sec_history and comp_g_sec_history in place with DuckDB.
        2) Select three item codes: PRIHISTROW (global), PRIHISTUSA (NA), PRIHISTCAN (NA).
        3) Keep gvkey, itemvalue→flag, effdate, thrudate.
        4) Write each to raw_data_dfs as separate Parquet files.

    Output:
        Parquets: __prihistrow.parquet, __prihistusa.parquet, __prihistcan.parquet.
    """
    sec_history = (paths.raw_tables_dir / "comp_sec_history.parquet").as_posix()
    g_sec_history = (paths.raw_tables_dir / "comp_g_sec_history.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        for item, source in [
            ("prihistrow", g_sec_history),
            ("prihistusa", sec_history),
            ("prihistcan", sec_history),
        ]:
            out = (paths.interim_dir / "raw_data_dfs" / f"__{item}.parquet").as_posix()
            con.execute(f"""
            COPY (
                SELECT gvkey, itemvalue AS {item}, effdate, thrudate
                FROM read_parquet('{source}')
                WHERE item = '{item.upper()}'
            ) TO '{out}' (FORMAT PARQUET)
            """)


def gen_fx1(paths: DataPaths):
    """
    Description:
        Build daily FX (to USD) series per currency using Compustat daily exchange rates.

    Steps:
        1) Read comp_exrt_dly in place with DuckDB.
        2) Join it to itself on (fromcurd, datadate) with fromcurd='GBP' and b.tocurd='USD'.
        3) Compute fx = b.exratd / a.exratd, label a.tocurd as curcdd.
        4) DISTINCT rows and write out.

    Output:
        Parquet: raw_data_dfs/__fx1.parquet (curcdd, datadate, fx to USD).
    """
    exrt = (paths.raw_tables_dir / "comp_exrt_dly.parquet").as_posix()
    out = (paths.interim_dir / "raw_data_dfs" / "__fx1.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            SELECT DISTINCT
            a.tocurd AS curcdd,
            a.datadate,
            b.exratd / a.exratd AS fx
            FROM read_parquet('{exrt}') AS a
            JOIN read_parquet('{exrt}') AS b
            ON a.fromcurd = b.fromcurd
            AND a.datadate = b.datadate
            WHERE a.fromcurd = 'GBP'
            AND b.tocurd  = 'USD'
        ) TO '{out}' (FORMAT PARQUET)
        """)


@measure_time
def gen_raw_data_dfs(paths: DataPaths):
    """
    Description:
        Generate a suite of “raw data” helper Parquet files from Compustat/CRSP sources.

    Steps:
        1) Call gen_firmshares(), gen_prihist_files(), gen_fx1().
        2) Derive SIC/NAICS (NA & Global), GICS (NA & Global), delist files (CRSP m/d),
        security info (NA & Global), T-bill return, FF monthly factors, exchange code map,
        exchange→country map, company headers (NA+Global), and CRSP security files (m & d).
        3) Call build_mcti() to derive the CRSP 30-day T-bill return table.
        4) Call aug_msf_v2() to augment the monthly CRSP file with daily high/low prices.
        5) Standardize types/columns, sort/deduplicate where needed.
        6) Write all to raw_data_dfs/*.parquet.

    Output:
        Multiple helper Parquets under raw_data_dfs/ used in later pipelines.
    """
    gen_firmshares(paths)
    sic_naics_na = sic_naics_aux(paths.raw_tables_dir / "comp_funda.parquet")
    collect_and_write(sic_naics_na, paths.interim_dir / "raw_data_dfs" / "sic_naics_na.parquet")
    sic_naics_gl = sic_naics_aux(paths.raw_tables_dir / "comp_g_funda.parquet")
    collect_and_write(sic_naics_gl, paths.interim_dir / "raw_data_dfs" / "sic_naics_gl.parquet")
    permno0 = (
        pl.scan_parquet(paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet")
        .select(
            [
                col("permno").cast(pl.Int64),
                col("permco").cast(pl.Int64),
                "secinfostartdt",
                "secinfoenddt",
                col("siccd").cast(pl.Int64).alias("sic"),
                col("naics").cast(pl.Int64),
            ]
        )
        .unique()
        .sort(["permno", "secinfostartdt", "secinfoenddt"])
    )
    collect_and_write(permno0, paths.interim_dir / "raw_data_dfs" / "permno0.parquet")
    comp_hgics_na = comp_hgics_aux(paths.raw_tables_dir / "comp_co_hgic.parquet")
    collect_and_write(comp_hgics_na, paths.interim_dir / "raw_data_dfs" / "comp_hgics_na.parquet")
    comp_hgics_gl = comp_hgics_aux(paths.raw_tables_dir / "comp_g_co_hgic.parquet")
    collect_and_write(comp_hgics_gl, paths.interim_dir / "raw_data_dfs" / "comp_hgics_gl.parquet")
    crsp_dsedelist = pl.scan_parquet(paths.raw_tables_dir / "crsp_stkdelists.parquet").select(
        [
            "delret",
            "delactiontype",
            "delstatustype",
            "delreasontype",
            "delpaymenttype",
            col("permno").cast(pl.Int64),
            "delistingdt",
        ]
    )
    collect_and_write(crsp_dsedelist, paths.interim_dir / "raw_data_dfs" / "crsp_dsedelist.parquet")
    crsp_msedelist = pl.scan_parquet(paths.raw_tables_dir / "crsp_stkdelists.parquet").select(
        [
            "delret",
            "delactiontype",
            "delstatustype",
            "delreasontype",
            "delpaymenttype",
            col("permno").cast(pl.Int64),
            "delistingdt",
        ]
    )
    collect_and_write(crsp_msedelist, paths.interim_dir / "raw_data_dfs" / "crsp_msedelist.parquet")
    __sec_info = pl.concat(
        [
            sec_info_aux(paths.raw_tables_dir / "comp_security.parquet"),
            sec_info_aux(paths.raw_tables_dir / "comp_g_security.parquet"),
        ]
    )
    collect_and_write(__sec_info, paths.interim_dir / "raw_data_dfs" / "__sec_info.parquet")
    build_mcti(paths)
    crsp_mcti_t30ret = pl.scan_parquet(
        paths.interim_dir / "raw_data_dfs" / "crsp_mcti.parquet"
    ).select(["caldt", "t30ret"])
    collect_and_write(
        crsp_mcti_t30ret, paths.interim_dir / "raw_data_dfs" / "crsp_mcti_t30ret.parquet"
    )
    ff_factors_monthly = pl.scan_parquet(
        paths.raw_tables_dir / "ff_factors_monthly.parquet"
    ).select(["date", "rf"])
    collect_and_write(
        ff_factors_monthly, paths.interim_dir / "raw_data_dfs" / "ff_factors_monthly.parquet"
    )
    comp_r_ex_codes = pl.scan_parquet(paths.raw_tables_dir / "comp_r_ex_codes.parquet").select(
        ["exchgdesc", "exchgcd"]
    )
    collect_and_write(
        comp_r_ex_codes, paths.interim_dir / "raw_data_dfs" / "comp_r_ex_codes.parquet"
    )
    __ex_country1 = pl.concat(
        [
            ex_country_aux(paths.raw_tables_dir / "comp_g_security.parquet"),
            ex_country_aux(paths.raw_tables_dir / "comp_security.parquet"),
        ]
    )
    collect_and_write(__ex_country1, paths.interim_dir / "raw_data_dfs" / "__ex_country1.parquet")
    header_aux(paths)
    gen_prihist_files(paths)
    gen_fx1(paths)
    aug_msf_v2(paths)
    gen_crsp_sf(paths, "m")
    gen_crsp_sf(paths, "d")


def gen_crsp_sf(paths: DataPaths, freq):
    """
    Description:
        Build CRSP security file enriched with names and CCM link history (monthly or daily).

    Steps:
        1) Read crsp_{freq}sf, crsp_stksecurityinfohist, and ccmxpf_lnkhist in place with DuckDB.
        2) Join SF to SENAMES on permno with date in [secinfostartdt, secinfoenddt].
        3) Join to CCM link history on permno and link date window, linktype in {LC, LU, LS}.
        4) Compute fields: bidask flag, abs(prc), shrout (thousands), ME, prc_high/low (valid only if prc>0),
        main exchange flag, and carry identifiers.
        5) Select standardized columns and write them.

    Output:
        Writes raw_data_dfs/__crsp_sf_{freq}.parquet with standardized CRSP {m|d} security fields.
    """
    # CIZ name mapping by frequency: column prefix, high/low price columns, open/close prices
    if freq == "m":
        sf = paths.interim_dir / "raw_data_dfs" / "crsp_msf_v2_aug.parquet"
        p, high, low = "mth", "mthaskhi", "mthbidlo"
        prc_open = prc_close = "NULL"
        prc_prev = "s.mthprevprc"
    elif freq == "d":
        sf = paths.raw_tables_dir / "crsp_dsf_v2.parquet"
        p, high, low = "dly", "dlyhigh", "dlylow"
        prc_open = "CASE WHEN s.dlyprc > 0 AND s.dlyopen > 0 THEN s.dlyopen END"
        prc_close = "CASE WHEN s.dlyprc > 0 AND s.dlyclose > 0 THEN s.dlyclose END"
        prc_prev = "NULL"
    else:
        raise ValueError(f"Unknown freq: {freq}")
    senames = (paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet").as_posix()
    lnkhist = (paths.raw_tables_dir / "crsp_ccmxpf_lnkhist.parquet").as_posix()
    out = (paths.interim_dir / "raw_data_dfs" / f"__crsp_sf_{freq}.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            SELECT
                s.permno,
                s.permco,
                s.{p}caldt AS date,
                CAST(CASE WHEN s.{p}prcflg = 'BA' THEN 1 WHEN s.{p}prcflg = 'TR' THEN 0 END AS INTEGER)
                    AS bidask,
                s.{p}prc AS prc,
                {prc_open} AS prc_open,
                {prc_close} AS prc_close,
                -- monthly: the price MthRetX starts from; tests MthDelFlg V in prepare_crsp_sf
                {prc_prev} AS prc_prev,
                s.shrout / 1000 AS shrout,
                s.{p}ret AS ret,
                s.{p}retx AS retx,
                s.{p}cumfacshr AS cfacshr,
                s.{p}vol AS vol,
                CASE WHEN s.{p}prc > 0 AND s.{high} > 0 THEN s.{high} END AS prc_high,
                CASE WHEN s.{p}prc > 0 AND s.{low} > 0 THEN s.{low} END AS prc_low,
                -- MthDelFlg/DlyDelFlg; gates the delisting-return adjustment in prepare_crsp_sf
                s.{p}delflg AS del_flag,
                CAST(
                    s.securitytype = 'EQTY'
                    AND s.securitysubtype = 'COM'
                    AND s.sharetype = 'NS'
                    AND s.issuertype IN ('ACOR', 'CORP')
                    AS INTEGER
                ) AS common,
                s.primaryexch,
                s.conditionaltype,
                CAST(s.primaryexch = 'N' AND s.conditionaltype = 'RW' AS INTEGER) AS crsp_nyse,
                l.gvkey,
                l.liid AS iid,
                CAST(s.primaryexch IN ('A', 'N', 'Q') AND s.conditionaltype = 'RW' AS INTEGER)
                    AS exch_main,
                s.{p}prc * (s.shrout / 1000) AS me,
                s.ticker
            FROM read_parquet('{sf.as_posix()}') AS s
            -- kept from the SAS code (msenames supplied shrcd/exchcd there); adds no
            -- columns, and CRSP name records don't overlap, so it adds no rows
            LEFT JOIN read_parquet('{senames}') AS n
                ON s.permno = n.permno
                AND s.{p}caldt >= n.secinfostartdt
                AND s.{p}caldt <= n.secinfoenddt
            -- a null link date is open-ended; COALESCE (not OR ... IS NULL) keeps every
            -- condition a comparison, so DuckDB hash-joins instead of a nested loop
            LEFT JOIN read_parquet('{lnkhist}') AS l
                ON s.permno = l.lpermno
                AND s.{p}caldt >= COALESCE(l.linkdt, DATE '-infinity')
                AND s.{p}caldt <= COALESCE(l.linkenddt, DATE 'infinity')
                AND l.linktype IN ('LC', 'LU', 'LS')
        ) TO '{out}' (FORMAT PARQUET)
        """)


def get_columns(conn, conninfo, lib, table):
    cols = conn.execute(f"""
        SELECT *
        FROM postgres_scan('{_sql_literal(conninfo)}', '{lib}', '{table}')
        LIMIT 0
    """).description
    return [c[0] for c in cols]


def get_columns_attached(conn, db_alias, lib, table):
    """Get column names from an attached PostgreSQL database."""
    cols = conn.execute(f"""
        SELECT *
        FROM {db_alias}.{lib}.{table}
        LIMIT 0
    """).description
    return [c[0] for c in cols]


def _date_where(date_column: str | None, start_date: date | None, end_date: date | None) -> str:
    """Build an inclusive ``WHERE date_column BETWEEN ...`` clause (empty if no date column)."""
    if not date_column:
        return ""
    conds = []
    if start_date is not None:
        conds.append(f"{date_column} >= '{start_date}'")
    if end_date is not None:
        conds.append(f"{date_column} <= '{end_date}'")
    return ("WHERE " + " AND ".join(conds)) if conds else ""


def download_wrds_table_attached(
    duckdb_conn,
    db_alias,
    table_name,
    filename,
    date_column: str | None = None,
    end_date: date | None = None,
    start_date: date | None = None,
):
    """Download a WRDS table (or an inclusive date-range slice) via an attached connection.

    When ``start_date``/``end_date`` are given (and the table has a ``date_column``), only rows
    with ``start_date <= date_column <= end_date`` are downloaded. ``start_date`` enables
    date-range chunking of large tables across parallel workers.
    """
    lib, table = table_name.split(".")
    cols = get_columns_attached(duckdb_conn, db_alias, lib, table)
    projection = build_projection(cols)

    where_clause = _date_where(date_column, start_date, end_date)

    duckdb_conn.execute(f"""
        COPY (
          SELECT {projection}
          FROM {db_alias}.{lib}.{table}
          {where_clause}
        )
        TO '{filename}' (FORMAT PARQUET);
    """)


def build_projection(cols):
    casts = []
    if "permno" in cols:
        casts.append("TRY_CAST(permno AS BIGINT) AS permno")
    if "permco" in cols:
        casts.append("TRY_CAST(permco AS BIGINT) AS permco")
    if "sic" in cols:
        casts.append("TRY_CAST(sic AS BIGINT) AS sic")
    if "sich" in cols:
        casts.append("TRY_CAST(sich AS BIGINT) AS sich")

    if casts:
        return "* REPLACE (" + ", ".join(casts) + ")"
    else:
        return "*"


def download_wrds_table(
    conninfo: str,
    duckdb_conn: duckdb.DuckDBPyConnection,
    table_name: str,
    filename: str,
    date_column: str | None = None,
    end_date: date | None = None,
) -> None:
    lib, table = table_name.split(".")
    cols = get_columns(duckdb_conn, conninfo, lib, table)
    projection = build_projection(cols)

    where_clause = ""
    if date_column and end_date:
        where_clause = f"WHERE {date_column} <= '{end_date}'"

    duckdb_conn.execute(f"""
        COPY (
          SELECT {projection}
          FROM postgres_scan('{_sql_literal(conninfo)}', '{lib}', '{table}')
          {where_clause}
        )
        TO '{filename}' (FORMAT PARQUET);
    """)


# The raw-data download is the one place in this pipeline that runs an explicit Python thread pool.
# Elsewhere we follow an "engine-level parallelism only" convention: let Polars/DuckDB parallelize
# internally rather than hand-rolling threads in compute code. This is a deliberate, narrow exception
# -- the parallelism here is N concurrent client connections to WRDS, which the query engine cannot
# provide (it parallelizes computation, not independent network connections). It is NOT a precedent
# for introducing thread pools into characteristic/compute code.
#
# WRDS enforces a per-role PostgreSQL CONNECTION LIMIT (currently 7 for our account; see
# `SELECT rolconnlimit FROM pg_roles WHERE rolname = current_user`). Each parallel worker holds
# exactly one client connection (verified: with `SET threads = 1` and these tables being views,
# one ATTACH == one TCP socket to wrds-pgdata), so the pool is capped below the limit to leave a
# slot of headroom for any other WRDS session under the same login.
#
# NOTE for debugging: WRDS fronts PostgreSQL with pgpool, so `pg_stat_activity` reports the
# server-side backend pool (it showed ~21 backends for 6 workers) -- that is NOT the client
# connection count. The number that matters for the role limit is the client connections, which
# equal the worker count (confirmed via the process's own sockets, e.g. psutil/`ss`).
WRDS_MAX_CONNECTIONS = 7

# These daily security tables dominate the download (hundreds of millions of rows each). In
# parallel mode they are split into one chunk per calendar year so a single giant table can't
# bottleneck the worker pool; the chunks are concatenated back into one parquet afterward.
SPLIT_TABLES = frozenset({"crsp.dsf_v2", "comp.secd", "comp.g_secd"})


def _effective_download_workers(requested: int, n_tables: int) -> int:
    """Clamp the requested worker count to a safe, useful range.

    Never more workers than there are tables, and never more than WRDS allows concurrent
    connections (minus one for headroom). A value of 1 (or less) means sequential download.
    """
    if requested <= 1:
        return 1
    return max(1, min(requested, n_tables, WRDS_MAX_CONNECTIONS - 1))


@dataclass(frozen=True)
class _DownloadTask:
    """One unit of download work: a whole table, or one date-range chunk of a split table."""

    table: str
    out: str
    date_column: str | None
    start_date: date | None
    end_date: date | None


def _chunk_path(filename: str, i: int) -> str:
    """Per-chunk parquet path, e.g. .../crsp_dsf_v2.parquet -> .../crsp_dsf_v2.part000.parquet."""
    p = Path(filename)
    return str(p.with_name(f"{p.stem}.part{i:03d}{p.suffix}"))


_MapT = TypeVar("_MapT")
_MapR = TypeVar("_MapR")


def _map_interruptible(
    fn: Callable[[_MapT], _MapR], items: Iterable[_MapT], max_workers: int
) -> list[_MapR]:
    """Run ``[fn(item) for item in items]`` concurrently, staying responsive to Ctrl-C.

    Like a ``ThreadPoolExecutor`` map, but a KeyboardInterrupt cancels not-yet-started work and
    propagates promptly instead of blocking in the pool's ``shutdown(wait=True)``. In-flight calls
    still finish (a running query/COPY can't be interrupted mid-call). Task exceptions and results
    propagate in order, exactly like ``list(ex.map(fn, items))``.
    """
    ex = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [ex.submit(fn, item) for item in items]
        pending = set(futures)
        while pending:  # timed waits keep the main thread returning to Python so Ctrl-C can fire
            _, pending = wait(pending, timeout=0.5)
        return [f.result() for f in futures]
    except KeyboardInterrupt:
        print(
            "\nInterrupted: stopping after in-flight work finishes...",
            file=sys.stderr,
            flush=True,
        )
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def _year_chunks(end_date: date) -> list[tuple[date | None, date]]:
    """Inclusive (start, end) date ranges, one per calendar year, covering every row up to end_date.

    The first range has no start and holds every row before DOWNLOAD_SPLIT_FIRST_YEAR; each later
    range is one calendar year, and the last one ends at end_date. Ranges are chronological. An
    end_date before DOWNLOAD_SPLIT_FIRST_YEAR gives the single range (None, end_date).
    """
    first = DOWNLOAD_SPLIT_FIRST_YEAR
    if end_date.year < first:
        return [(None, end_date)]
    ranges: list[tuple[date | None, date]] = [(None, date(first - 1, 12, 31))]
    ranges += [(date(y, 1, 1), date(y, 12, 31)) for y in range(first, end_date.year)]
    ranges.append((date(end_date.year, 1, 1), end_date))
    return ranges


def _build_download_tasks(
    table_names: list[str],
    filenames: dict[str, str],
    date_columns: dict[str, str],
    end_date: date | None,
    split_tables: frozenset[str],
) -> tuple[list[_DownloadTask], dict[str, list[str]]]:
    """Expand the table list into download tasks, in the order the workers should take them.

    Tables in ``split_tables`` become one task per calendar year (see _year_chunks); they are
    split only when end_date is set. Without an end_date they are downloaded whole, in
    table_names order with the other dated tables, so the longest-first order below does not
    hold. The workers pull tasks from a queue in list order, so the
    order puts the longest tasks first and the shortest last, leaving no long task to start
    after the others are done:
      1) whole tables with a date column (the large accounting and monthly tables, which can't
         be split);
      2) the year chunks, newest year first across all split tables (recent years hold the most
         rows), and the chunk of rows before DOWNLOAD_SPLIT_FIRST_YEAR last;
      3) tables without a date column (small reference tables).
    Returns (tasks, concat_map), where concat_map maps a final parquet path to its chunk files in
    chronological order.
    """
    whole_dated: list[_DownloadTask] = []
    chunks: list[tuple[int, _DownloadTask]] = []
    undated: list[_DownloadTask] = []
    concat_map: dict[str, list[str]] = {}
    for table in table_names:
        date_col = date_columns.get(table)
        if date_col is None:
            undated.append(_DownloadTask(table, filenames[table], None, None, end_date))
        elif table not in split_tables or end_date is None:
            whole_dated.append(_DownloadTask(table, filenames[table], date_col, None, end_date))
        else:
            chunk_files = []
            for i, (start, end) in enumerate(_year_chunks(end_date)):
                cf = _chunk_path(filenames[table], i)
                chunk_files.append(cf)
                chunks.append((end.year, _DownloadTask(table, cf, date_col, start, end)))
            concat_map[filenames[table]] = chunk_files
    # Stable sort: within a year, split tables keep their table_names order.
    chunks.sort(key=lambda yc: yc[0], reverse=True)
    return [*whole_dated, *(t for _, t in chunks), *undated], concat_map


def _concat_chunks(final_file: str, chunk_files: list[str]) -> None:
    """Concatenate ordered chunk parquets into one final parquet, then remove the chunks (local)."""
    pl.scan_parquet(chunk_files).sink_parquet(final_file)
    for f in chunk_files:
        with contextlib.suppress(FileNotFoundError):
            os.remove(f)


def _remove_chunk_parts(filename: str) -> None:
    """Delete any existing chunk-part files for ``filename`` (see _chunk_path).

    A prior interrupted run may have written chunk parts that were never concatenated — possibly
    with a different end_date, hence a different number of parts — so clear them all before writing
    fresh ones. The final (non-part) file itself is left untouched.
    """
    p = Path(filename)
    # Match exactly what _chunk_path writes (.part000..part999), plus the two-digit .part00..part99
    # names of earlier versions, rather than `part*`, which would also sweep an unrelated file like
    # `<stem>.partial.parquet`.
    for digits in ("[0-9][0-9]", "[0-9][0-9][0-9]"):
        for f in p.parent.glob(f"{p.stem}.part{digits}{p.suffix}"):
            with contextlib.suppress(FileNotFoundError):
                f.unlink()


def _attach_download_worker(
    task_queue: queue.Queue[_DownloadTask],
    conninfo: str,
    task_errors: list[str],
    startup_errors: list[str],
    errors_lock: threading.Lock,
    stop_event: threading.Event,
) -> None:
    """One parallel worker: open a private ATTACH connection and drain the task queue.

    Each task is a whole table or one date-range chunk. The worker holds exactly one WRDS
    connection (``threads=1`` keeps DuckDB from opening extra connections for a parallel scan)
    and reuses it. It stops pulling new tasks once ``stop_event`` is set (used to unwind on Ctrl-C).

    Failures are recorded instead of raised, so one bad task doesn't abandon
    the rest. Worker-startup failures (LOAD/ATTACH) and download (task) failures are kept in separate
    lists: because the task queue is shared, a worker that fails to start is not fatal as long as the
    surviving workers still drain the queue, whereas a failed download leaves a table missing. The
    caller decides what to raise (see _download_tables_parallel).
    """
    # `with duckdb.connect(...)` closes the connection on every exit path (return / exception).
    with duckdb.connect(":memory:") as con:
        try:
            con.execute("SET threads TO 1")
            con.execute("LOAD postgres;")  # extension installed once up front by the caller
            _attach_wrds(con, conninfo)
        except Exception as e:  # noqa: BLE001
            # Warn now so the user knows the run is proceeding under-provisioned rather than
            # silently losing a worker.
            with errors_lock:
                startup_errors.append(str(e))
                print(
                    f"Warning: a WRDS download worker failed to start ({e}); continuing with the "
                    "remaining worker(s). Press Ctrl-C to cancel and re-run for full parallelism.",
                    file=sys.stderr,
                    flush=True,
                )
            return
        try:
            while not stop_event.is_set():
                try:
                    task = task_queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    download_wrds_table_attached(
                        con,
                        "wrds",
                        task.table,
                        task.out,
                        date_column=task.date_column,
                        end_date=task.end_date,
                        start_date=task.start_date,
                    )
                except Exception as e:  # noqa: BLE001
                    with errors_lock:
                        task_errors.append(f"{task.table} ({Path(task.out).name}): {e}")
        finally:
            with contextlib.suppress(Exception):
                con.execute("DETACH wrds")


def _download_tables_parallel(
    table_names: list[str],
    filenames: dict[str, str],
    conninfo: str,
    date_columns: dict[str, str],
    end_date: date | None,
    workers: int,
    split_tables: frozenset[str] = frozenset(),
) -> None:
    """Download all tables concurrently over ``workers`` private ATTACH connections.

    Tables in ``split_tables`` are divided into one chunk per calendar year and concatenated
    afterward, so a single giant table can't bottleneck the pool. Work is pulled from a shared
    queue (dynamic load balancing) ordered longest task first (see _build_download_tasks).
    Raises a single aggregated ``RuntimeError`` if any task failed.
    """
    # Install the postgres extension once, in this thread, so the parallel workers only LOAD it --
    # no concurrent-INSTALL race, and a fetch failure surfaces here cleanly.
    _install_postgres_extension()

    tasks, concat_map = _build_download_tasks(
        table_names, filenames, date_columns, end_date, split_tables
    )

    # Clear any stale chunk parts left by a prior interrupted run before the workers write fresh
    # ones, so leftover parts (e.g. from a run with a different end_date) can't linger
    # un-concatenated alongside this run's output.
    for table in table_names:
        if table in split_tables:
            _remove_chunk_parts(filenames[table])

    task_queue: queue.Queue[_DownloadTask] = queue.Queue()
    for task in tasks:
        task_queue.put(task)
    task_errors: list[str] = []
    startup_errors: list[str] = []
    errors_lock = threading.Lock()
    stop_event = threading.Event()
    threads = [
        threading.Thread(
            target=_attach_download_worker,
            args=(
                task_queue,
                conninfo,
                task_errors,
                startup_errors,
                errors_lock,
                stop_event,
            ),
            name=f"wrds-download-{i}",
        )
        for i in range(workers)
    ]
    for t in threads:
        t.start()
    # Join with a timeout so the main thread stays responsive to Ctrl-C (a plain join() would defer
    # the KeyboardInterrupt until the whole download finished). On Ctrl-C, ask the workers to stop
    # pulling new tasks; they finish the download already in flight and exit.
    #
    # We deliberately do NOT call DuckDB's con.interrupt() to abort an in-flight COPY mid-transfer:
    # it would require sharing every worker's connection with this thread plus telling a user-cancel
    # apart from a real failure, and its effect on a COPY blocked in the postgres extension's network
    # read is unverified. Consequently a Ctrl-C takes effect only after the currently-downloading
    # task(s) finish -- bounded by one chunk, not the entire remaining download.
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        print(
            "\nInterrupted: stopping after the in-flight download(s) finish...",
            file=sys.stderr,
            flush=True,
        )
        stop_event.set()
        for t in threads:
            t.join()
        raise

    # A download failure means a table is missing -> always fatal.
    if task_errors:
        raise RuntimeError(
            f"{len(task_errors)} WRDS download task(s) failed:\n  "
            + "\n  ".join(sorted(task_errors))
        )
    # If the queue never drained, every worker failed to start -> nothing was downloaded.
    if not task_queue.empty():
        raise RuntimeError(
            f"all {workers} WRDS download worker(s) failed to start:\n  "
            + "\n  ".join(sorted(startup_errors))
        )
    # Some workers failed to start, but the survivors completed every table -> note it, don't fail.
    if startup_errors:
        print(
            f"Note: {len(startup_errors)} of {workers} WRDS download worker(s) failed to start; "
            "the remaining worker(s) completed all tables.",
            file=sys.stderr,
            flush=True,
        )

    # Concatenate each split table's chunks back into its single parquet. These are local
    # (no WRDS connection) and independent, so run them concurrently. Failures are aggregated
    # like the download phase rather than aborting on the first error; chunks left behind by a
    # failed concat are cleaned up by the stale-part sweep on the next run.
    if concat_map:
        concat_errors: list[str] = []
        concat_lock = threading.Lock()

        def concat_one(item: tuple[str, list[str]]) -> None:
            final_file, chunk_files = item
            try:
                _concat_chunks(final_file, chunk_files)
            except Exception as e:  # noqa: BLE001
                with concat_lock:
                    concat_errors.append(f"{Path(final_file).name}: {e}")

        _map_interruptible(concat_one, list(concat_map.items()), len(concat_map))
        if concat_errors:
            raise RuntimeError(
                f"{len(concat_errors)} chunk concatenation(s) failed:\n  "
                + "\n  ".join(sorted(concat_errors))
            )


@measure_time
def download_raw_data_tables(
    paths: DataPaths,
    username: str,
    password: str | None,
    end_date: date | None = None,
    persistent_connection: bool = False,
    max_workers: int = 1,
) -> None:
    """
    Description:
        Bulk-download core WRDS tables to raw_tables and a few curated variants with column subsets.

    Steps:
        1) Connect to WRDS; iterate through a fixed list of library.tables.
        2) For each table: download to raw_tables/lib_table.parquet, applying date filtering
           when end_date is provided and the table has a known date column.
        3) If max_workers > 1: download tables concurrently over a pool of persistent ATTACH
           connections (one per worker). Otherwise download sequentially over a single
           connection, using ATTACH when persistent_connection is set or postgres_scan() if not.
        4) Disconnect.

    Args:
        username: WRDS username
        password: WRDS password
        persistent_connection: If True, use a single persistent connection via ATTACH. This
            reduces MFA prompts on systems with NAT IP rotation (e.g., Yale Bouchet). If False
            (default), use postgres_scan() which creates a new connection per query. This flag
            takes precedence over max_workers: when set, the download stays sequential (one
            connection) so the single-MFA-prompt guarantee is preserved.
        max_workers: Number of concurrent download connections. The download is single-threaded
            and transfer-bound, so the tables are otherwise pulled one at a time over a single
            stream; running several in parallel cuts wall time substantially. Clamped to the WRDS
            per-account connection limit (see WRDS_MAX_CONNECTIONS). Default 1 (sequential).
            Ignored when persistent_connection is set. In parallel mode the giant daily tables
            (SPLIT_TABLES) are additionally split into one chunk per calendar year so one huge
            table can't bottleneck the pool. NOTE: each worker opens its own connection, so on
            NAT-rotated networks (e.g., Bouchet) parallel mode would trigger one MFA prompt per
            worker at startup — which is exactly why persistent_connection forces sequential.

    Output:
        Parquet files under raw_tables/ (Compustat, CRSP, FF, etc.).
    """
    table_names = [
        "comp.exrt_dly",
        "ff.factors_monthly",
        "comp.g_security",
        "comp.security",
        "comp.r_ex_codes",
        "comp.g_sec_history",
        "comp.sec_history",
        "comp.company",
        "comp.g_company",
        "crsp.stksecurityinfohist",
        "crsp.stkissuerinfohist",
        "crsp.ccmxpf_lnkhist",
        "comp.funda",
        "comp.fundq",
        "crsp.stkdelists",
        "comp.secm",
        "crsp.indmthseriesdata_ind",
        "crsp.indseriesinfohdr_ind",
        "crsp.msf_v2",
        "comp.g_co_hgic",
        "crsp.dsf_v2",
        "comp.g_funda",
        "comp.co_hgic",
        "comp.g_fundq",
        "comp.secd",
        "comp.g_secd",
        # S&P 500 index for the distress score's EXRET and RSIZE (compute_distress).
        "crsp_a_indexes.msp500",
        "ibes.actu_epsint",
    ]

    # Tables with a known date column are filtered to end_date during download.
    # Reference/metadata tables (not listed here) are downloaded in full.
    date_columns: dict[str, str] = {
        "crsp.msf_v2": "mthcaldt",
        "crsp.dsf_v2": "dlycaldt",
        "comp.secd": "datadate",
        "comp.g_secd": "datadate",
        "comp.secm": "datadate",
        "comp.funda": "datadate",
        "comp.fundq": "datadate",
        "comp.g_funda": "datadate",
        "comp.g_fundq": "datadate",
        "crsp_a_indexes.msp500": "caldt",
        "ibes.actu_epsint": "anndats",
    }

    conninfo = gen_wrds_connection_info(username)
    filenames = {
        table: str(paths.raw_tables_dir / (table.replace(".", "_") + ".parquet"))
        for table in table_names
    }

    workers = _effective_download_workers(max_workers, len(table_names))
    if persistent_connection and workers > 1:
        # --persistent-connection exists to hold ONE connection so NAT-rotated networks
        # (e.g. Bouchet) get a single MFA prompt. Parallel workers each open their own
        # connection (one MFA prompt apiece), defeating that, so the single-connection request
        # wins and we download sequentially.
        print(
            "Note: --persistent-connection uses a single WRDS connection; "
            f"ignoring max_workers={max_workers} and downloading sequentially.",
            file=sys.stderr,
            flush=True,
        )
        workers = 1
    # libpq reads the password from PGPASSWORD for every connection opened in here, so it
    # never appears in the conninfo, the SQL, or DuckDB's error text.
    with wrds_password_env(password):
        if workers > 1:
            # Parallel: each worker holds its own persistent ATTACH connection and drains a queue.
            # The giant daily tables (SPLIT_TABLES) are split into one chunk per calendar year so one
            # huge table doesn't bottleneck the pool, then concatenated back into one parquet.
            _download_tables_parallel(
                table_names,
                filenames,
                conninfo,
                date_columns,
                end_date,
                workers,
                split_tables=SPLIT_TABLES,
            )
            return

        con = duckdb.connect(":memory:")
        con.execute("INSTALL postgres; LOAD postgres;")

        if persistent_connection:
            # Use ATTACH for a single persistent connection (reduces MFA on NAT-rotated networks).
            _attach_wrds(con, conninfo)
            try:
                for table in table_names:
                    download_wrds_table_attached(
                        con,
                        "wrds",
                        table,
                        filenames[table],
                        date_column=date_columns.get(table),
                        end_date=end_date,
                    )
            finally:
                con.execute("DETACH wrds")
        else:
            # Use postgres_scan() which creates a new connection per query (default)
            for table in table_names:
                download_wrds_table(
                    conninfo,
                    con,
                    table,
                    filenames[table],
                    date_column=date_columns.get(table),
                    end_date=end_date,
                )

        con.close()


def aug_msf_v2(paths: DataPaths):
    """
    Description:
        Add month-level high/low transaction-price fields to the CRSP CIZ monthly file (msf_v2)
        using the CRSP CIZ daily file (dsf_v2). Keep all msf_v2 rows; set the new fields to
        missing for non-TR monthly rows (e.g., BA). Called from gen_raw_data_dfs().

    Steps:
        1) Read msf_v2 (monthly) and dsf_v2 (daily) in place with DuckDB.
        2) Filter dsf_v2 to dlyprcflg == "TR", construct yyyymm from dlycaldt, and keep (permno, yyyymm, dlyprc).
        3) For each (permno, yyyymm), compute:
           - mthaskhi = max(dlyprc)
           - mthbidlo = min(dlyprc)
        4) Left-join these two fields onto msf_v2 by (permno, yyyymm).
        5) Set mthaskhi/mthbidlo to NULL when mthprcflg != "TR".
        6) Write augmented table to raw_data_dfs/crsp_msf_v2_aug.parquet.

    Output:
        Writes raw_data_dfs/crsp_msf_v2_aug.parquet with all original columns
        plus mthaskhi and mthbidlo.
    """
    msf = (paths.raw_tables_dir / "crsp_msf_v2.parquet").as_posix()
    dsf = (paths.raw_tables_dir / "crsp_dsf_v2.parquet").as_posix()
    out = (paths.interim_dir / "raw_data_dfs" / "crsp_msf_v2_aug.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            WITH d AS (
                SELECT
                    permno,
                    CAST(year(dlycaldt) * 100 + month(dlycaldt) AS INTEGER) AS yyyymm,
                    MAX(CAST(dlyprc AS DOUBLE)) AS mthaskhi,
                    MIN(CAST(dlyprc AS DOUBLE)) AS mthbidlo
                FROM read_parquet('{dsf}')
                WHERE dlyprcflg = 'TR'
                GROUP BY ALL
            )
            SELECT
                m.*,
                CASE WHEN m.mthprcflg = 'TR' THEN d.mthaskhi END AS mthaskhi,
                CASE WHEN m.mthprcflg = 'TR' THEN d.mthbidlo END AS mthbidlo
            FROM read_parquet('{msf}') AS m
            LEFT JOIN d ON m.permno = d.permno AND m.yyyymm = d.yyyymm
        ) TO '{out}' (FORMAT PARQUET)
        """)


def build_mcti(paths: DataPaths):
    """
    Description:
        Build monthly t30 return raw data.

    Steps:
        1) Read indmthseriesdata and indseriesinfohdr from parquet.
        2) Inner join indmthseriesdata with indseriesinfohdr on "indno".
        3) Filter for CRSP 30-day T-bill returns (indno == 1000708).
        4) Write parquet to raw_data_dfs/crsp_mcti.parquet

    Output:
        Writes raw_data_dfs/crsp_mcti.parquet (no return value).
    """

    a = pl.read_parquet(paths.raw_tables_dir / "crsp_indmthseriesdata_ind.parquet")
    b = pl.read_parquet(paths.raw_tables_dir / "crsp_indseriesinfohdr_ind.parquet")

    ab = a.join(b, on="indno", how="inner")

    out = (
        ab.filter(pl.col("indno") == 1000708)
        .select(["indno", "indnm", "mthcaldt", "mthtotret", "mthtotind"])
        .rename({"mthcaldt": "caldt", "mthtotret": "t30ret"})
    )

    (paths.interim_dir / "raw_data_dfs").mkdir(exist_ok=True)
    out.write_parquet(paths.interim_dir / "raw_data_dfs" / "crsp_mcti.parquet")


@measure_time
def prepare_comp_sf(paths: DataPaths, freq):
    """
    Description:
        Prepare Compustat security-file derivatives (Comp DSF/SSF equivalents) for daily/monthly runs.

    Steps:
        1) Ensure firm-shares table is populated (populate_own), then create Comp DSF (gen_comp_dsf).
        2) Run process_comp_sf1 for requested frequency: 'd', 'm', or 'both'.

    Output:
        Intermediate Comp security files written by downstream helpers (no direct return).
    """
    populate_own(
        paths,
        paths.interim_dir / "raw_data_dfs" / "__firm_shares1.parquet",
        "gvkey",
        "datadate",
        "ddate",
    )
    gen_comp_dsf(paths)
    if freq == "both":
        process_comp_sf1(paths, "d")
        process_comp_sf1(paths, "m")
    else:
        process_comp_sf1(paths, freq)


def populate_own(paths: DataPaths, inset_path, idvar, datevar, datename):
    """
    Description:
        Expand Compustat firm-shares observations to a DAILY panel between each report
        date and the earlier of (next report date) or (report date + 12 months month-end).

    Steps:
        1) Read inset_path and drop duplicates on {idvar, datevar}.
        2) Copy datevar into a new column named `datename` (used as start date 'ddate').
        3) For each {idvar}, compute boundary `n` = min(next datadate, datadate+12m month-end) − 1 day.
        4) Generate pl.date_ranges(ddate, n) per row, explode to daily rows.
        5) Keep daily rows with columns {ddate, gvkey, datadate, csho_fund, ajex_fund}.
        6) Sort and write to __firm_shares2.parquet.

    Output:
        Parquet: __firm_shares2.parquet with daily firm-share data aligned to report windows.
    """
    inset = (
        pl.scan_parquet(inset_path)
        .unique([idvar, datevar])
        .with_columns(col(datevar).alias(datename))
        .sort([idvar, datevar])
        .with_columns(
            n=pl.min_horizontal(
                (col("datadate").shift(-1)).over(idvar),
                col(datevar).dt.offset_by("12mo").dt.month_end(),
            ).dt.offset_by("-1d")
        )
        .with_columns(pl.date_ranges("ddate", "n"))
        .explode("ddate")
        .select(["ddate", "gvkey", "datadate", "csho_fund", "ajex_fund"])
        .sort(["gvkey", "datadate"])
    )
    inset.collect().write_parquet(paths.interim_dir / "__firm_shares2.parquet")


def compustat_fx(paths: DataPaths):
    """
    Description:
        Construct a complete daily FX (currency to USD) time series per currency, including USD=1.
        Fills gaps by expanding each FX observation to all dates up to the next observation.
        Compustat's rates start in February 1982, but North American Compustat has CAD reports
        and prices from the 1950s on. CAD is extended back to January 1960 with month-end
        rates (OECD Main Economic Indicators, FRED series CCUSSP01CAM650N) bundled in
        resources/fx_cad_1960_1982.csv; these reports and prices are all dated at a month-end.

    Steps:
        1) Create a seed row for USD with fx=1.0 starting 1950-01-01.
        2) Load the bundled CAD month-end rates dated before Compustat's first CAD rate.
        3) Load __fx1 (curcdd, datadate, fx) and vertically concat the USD and CAD rows.
        4) For each curcdd, compute next datadate; build a date range [datadate, next) per row.
        5) Explode ranges to daily rows; fallback to single-day list if next is null.
        6) Drop duplicates, sort by {curcdd, datadate}, and collect to a DataFrame.

    Output:
        Polars DataFrame with columns {datadate, curcdd, fx} at daily frequency (to USD).
    """
    aux = (
        pl.DataFrame({"curcdd": "USD", "datadate": "1950-01-01", "fx": 1.0})
        .with_columns(col("datadate").str.to_date("%Y-%m-%d"))
        .lazy()
    )
    __fx1 = pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "__fx1.parquet")
    cad_backfill = (
        pl.scan_csv(
            get_fx_cad_backfill_path(),
            schema={"curcdd": pl.String, "datadate": pl.Date, "fx": pl.Float64},
        )
        .join(
            __fx1.filter(pl.col("curcdd") == "CAD").select(cad_start=pl.col("datadate").min()),
            how="cross",
        )
        .filter(pl.col("datadate") < pl.col("cad_start"))
        .drop("cad_start")
    )
    __fx1 = (
        pl.concat([aux, cad_backfill, __fx1], how="vertical_relaxed")
        .sort(["curcdd", "datadate"])
        .with_columns(aux=col("datadate").shift(-1).over("curcdd"))
        .with_columns(
            datadate=pl.coalesce(
                [
                    pl.date_ranges(start="datadate", end="aux", interval="1d", closed="left"),
                    pl.concat_list([col("datadate")]),
                ]
            )
        )
        .select(["datadate", "curcdd", "fx"])
        .explode("datadate")
        .unique(["curcdd", "datadate"])
        .sort(["curcdd", "datadate"])
    )
    return __fx1.collect()


def adj_trd_vol_NASDAQ(datevar, col_to_adjust, is_nasdaq_expr):
    """
    Description:
        Apply historic NASDAQ trade-volume adjustments (pre-decimalization reporting) to a volume column.

    Steps:
        1) Build date cutoffs: <2001-02-01, ≤2001-12-31, ≤2003-12-31.
        2) If is_nasdaq_expr is true and within windows, scale col_to_adjust by
        1/2, 1/1.8, or 1/1.6 respectively; otherwise keep original.
        3) Return the adjusted expression aliased as the original column name.

    Output:
        Polars expression that yields adjusted trade volume for NASDAQ histories.
    """
    c1 = is_nasdaq_expr
    c2 = col(datevar) < pl.datetime(2001, 2, 1)
    c3 = col(datevar) <= pl.datetime(2001, 12, 31)
    c4 = col(datevar) <= pl.datetime(2003, 12, 31)
    adj_trd_vol = (
        pl.when(c1 & c2)
        .then(col(col_to_adjust) / 2)
        .when(c1 & c3)
        .then(col(col_to_adjust) / 1.8)
        .when(c1 & c4)
        .then(col(col_to_adjust) / 1.6)
        .otherwise(col(col_to_adjust))
    ).alias(col_to_adjust)
    return adj_trd_vol


def gen_comp_dsf(
    paths: DataPaths,
    apply_correction: bool = True,
    correction_method: str = "multiplier",
    variation_threshold: float = 1.3,
):
    """
    Description:
        Build daily Compustat security data (SECD + G_SECD), convert to USD, and compute
        prices/returns/volumes/dividends; store as __comp_dsf.parquet.

    Steps:
        1) Build daily FX in Polars; DuckDB reads the frame directly.
        2) If apply_correction, repair decimal-shift errors in the raw data.
        3) Register SECD, G_SECD, firm-shares, and FX in DuckDB.
        4) Create __comp_dsf_global from G_SECD: local prices, highs/lows (if prcstd≠5),
        shares traded, shares outstanding, local return index (ri_local), dividend currencies.
        The total-return factor trfd is null for securities that never pay a dividend;
        substitute trfd=1 for those (price return = total return) so their returns survive.
        5) Create __comp_dsf_na from SECD with same fields; infer cshoc from firm-shares when missing.
        6) Adjust NASDAQ (exchg=14) cshtrd by historical factors (2001 windows).
        7) FULL OUTER JOIN NA and Global records; LEFT JOIN daily FX for trading and dividend currencies.
        8) Compute USD variables: prc, prc_high, prc_low, market cap (me), USD turnover (dolvol),
        USD return index (ri), dividends (split into total/cash/special); derive month-end eom.
        Keep one row per security-date (drop_duplicate_security_dates).
        9) Build SECM monthly records (gen_secm_data).
        10) If apply_correction, screen stock-months (_screen_panel,
        screen_stock_months): drop unreliable months and rescale shares and market value
        at jumps, in the daily data and in secm_data.parquet alike.
        11) Drop intermediates and write __comp_dsf.parquet.

    Args:
        apply_correction: Whether to apply the Compustat return corrections
            (Bessembinder et al. 2023). Default True. Set False to reproduce
            original behavior.
        correction_method: decimal-correction method ('multiplier' fixed multipliers
            or 'interpolation' geometric mean of clean endpoints).

    Output:
        Parquet: __comp_dsf.parquet (daily Compustat security observations in USD) and
        secm_data.parquet.
    """
    # Repair decimal-shift errors in the raw data (local currency)
    if apply_correction:
        # Load and correct Global data (no ADRRC). spill_dir selects the
        # memory-bounded array path; spill files are removed after each sink.
        df_global = pl.scan_parquet(paths.raw_tables_dir / "comp_g_secd.parquet").pipe(
            correct_decimal_errors,
            group_cols=["gvkey", "iid"],
            sort_col="datadate",
            has_adrrc=False,
            correction_method=correction_method,
            spill_dir=paths.interim_dir,
            variation_threshold=variation_threshold,
        )
        df_global.sink_parquet(
            paths.interim_dir / "__comp_g_secd_corrected.parquet",
            compression=CORRECTION_SPILL_COMPRESSION,
        )
        for spill in paths.interim_dir.glob("__corr_*.parquet"):
            spill.unlink()

        # Load and correct NA data (has ADRRC for ADRs)
        df_na = pl.scan_parquet(paths.raw_tables_dir / "comp_secd.parquet").pipe(
            correct_decimal_errors,
            group_cols=["gvkey", "iid"],
            sort_col="datadate",
            has_adrrc=True,
            correction_method=correction_method,
            spill_dir=paths.interim_dir,
            variation_threshold=variation_threshold,
        )
        df_na.sink_parquet(
            paths.interim_dir / "__comp_secd_corrected.parquet",
            compression=CORRECTION_SPILL_COMPRESSION,
        )
        for spill in paths.interim_dir.glob("__corr_*.parquet"):
            spill.unlink()

        # Use corrected files
        g_secd_path = paths.interim_dir / "__comp_g_secd_corrected.parquet"
        secd_path = paths.interim_dir / "__comp_secd_corrected.parquet"
    else:
        # Use original files
        g_secd_path = paths.raw_tables_dir / "comp_g_secd.parquet"
        secd_path = paths.raw_tables_dir / "comp_secd.parquet"

    # Original SQL processing
    # Views, not tables: the whole merge/FX/USD pipeline streams in a single
    # pass at the final COPY instead of materializing five intermediate
    # tables. The NASDAQ cshtrd UPDATE is folded into the
    # __comp_dsf_na view as an equivalent CASE expression.
    fx_daily = compustat_fx(paths)
    with _duckdb_connect(paths) as con:
        con.register("fx", fx_daily)
        con.execute(f"""
    CREATE VIEW comp_g_secd AS SELECT * FROM read_parquet('{g_secd_path.as_posix()}');
    CREATE VIEW comp_secd AS SELECT * FROM read_parquet('{secd_path.as_posix()}');
    CREATE VIEW __firm_shares2 AS
        SELECT * FROM read_parquet('{(paths.interim_dir / "__firm_shares2.parquet").as_posix()}');
        """)

        con.execute("""
    CREATE VIEW __comp_dsf_global AS
    SELECT
        gvkey, iid, datadate, tpci, exchg, prcstd, curcdd, prccd / qunit AS prc_local, ajexdi, cshoc / 1e6 AS cshoc,
        CASE
            WHEN prcstd != 5 THEN prchd / qunit
            ELSE NULL
        END AS prc_high_lcl,
        CASE
            WHEN prcstd != 5 THEN prcld / qunit
            ELSE NULL
        END AS prc_low_lcl,
        CASE
            WHEN prcod IS NOT NULL AND prcod > 0 THEN prcod / qunit
            ELSE NULL
        END AS prc_open_lcl,
        -- trfd is null for never-dividend securities; substitute 1 only when the
        -- security never pays a dividend (no dividends => price return = total
        -- return), leaving genuine gaps for payers null. Per WRDS guidance:
        -- https://wrds-www.wharton.upenn.edu/pages/support/support-articles/compustat/global/computing-returns/
        cshtrd, (prccd / qunit) / ajexdi * COALESCE(trfd,
            CASE WHEN NOT BOOL_OR(
                     COALESCE(div, 0) > 0 OR COALESCE(divd, 0) > 0 OR COALESCE(divsp, 0) > 0
                 ) OVER (PARTITION BY gvkey, iid)
                 THEN 1 ELSE NULL END) AS ri_local,
        curcddv, div, divd, divsp, qunit
    FROM comp_g_secd;

    CREATE VIEW __comp_dsf_na AS
    SELECT
        a.gvkey, a.iid, a.datadate, a.tpci, a.exchg, a.prcstd, a.curcdd, a.prccd AS prc_local, a.ajexdi,
        CASE
            WHEN a.prcstd != 5 THEN a.prchd
            ELSE NULL
        END AS prc_high_lcl,
        CASE
            WHEN a.prcstd != 5 THEN a.prcld
            ELSE NULL
        END AS prc_low_lcl,
        CASE
            WHEN a.prcod IS NOT NULL AND a.prcod > 0 THEN a.prcod
            ELSE NULL
        END AS prc_open_lcl,
        -- cast back to the column type: the original UPDATE assigned the
        -- divided value in place, implicitly rounding to DECIMAL(28,8)
        CAST(CASE
            WHEN a.exchg = 14 AND a.datadate <  DATE '2001-02-01' THEN a.cshtrd / 2
            WHEN a.exchg = 14 AND a.datadate <= DATE '2001-12-31' THEN a.cshtrd / 1.8
            WHEN a.exchg = 14 AND a.datadate <= DATE '2003-12-31' THEN a.cshtrd / 1.6
            ELSE a.cshtrd
        END AS DECIMAL(28, 8)) AS cshtrd,
        COALESCE(a.cshoc / 1e6, b.csho_fund * b.ajex_fund / a.ajexdi) AS cshoc,
        -- trfd (total return factor) is missing for securities that never pay
        -- a dividend; per WRDS guidance, replace the missing factor with 1
        -- (no dividends => price return = total return). Only do so when the
        -- security never pays a dividend; leave genuine gaps for payers null.
        -- https://wrds-www.wharton.upenn.edu/pages/support/support-articles/compustat/global/computing-returns/
        (a.prccd / a.ajexdi * COALESCE(a.trfd,
            CASE WHEN NOT BOOL_OR(
                     COALESCE(a.div, 0) > 0 OR COALESCE(a.divd, 0) > 0 OR COALESCE(a.divsp, 0) > 0
                 ) OVER (PARTITION BY a.gvkey, a.iid)
                 THEN 1 ELSE NULL END)) AS ri_local, a.curcddv, a.div, a.divd, a.divsp
    FROM comp_secd AS a
    LEFT JOIN __firm_shares2 AS b
    ON a.gvkey = b.gvkey AND a.datadate = b.ddate;

    CREATE VIEW __comp_dsf1 AS
    SELECT *
    FROM __comp_dsf_na
    FULL OUTER JOIN __comp_dsf_global
    USING (gvkey, iid, datadate, tpci, exchg, prcstd, curcdd, prc_local, ajexdi, prc_high_lcl, prc_low_lcl, prc_open_lcl, cshtrd, cshoc, ri_local, curcddv, div, divd, divsp);

    CREATE VIEW __comp_dsf2 AS
    SELECT a.*, b.fx AS fx, c.fx AS fx_div
    FROM __comp_dsf1 AS a
    LEFT JOIN fx AS b
        ON a.curcdd = b.curcdd AND a.datadate = b.datadate
    LEFT JOIN fx AS c
        ON a.curcddv = c.curcdd AND a.datadate = c.datadate;

    CREATE VIEW __comp_dsf3 AS
    SELECT
        * EXCLUDE (div, divd, divsp, fx_div, curcddv, prc_high_lcl, prc_low_lcl, prc_open_lcl),
        prc_local    * fx AS prc,
        prc_high_lcl * fx AS prc_high,
        prc_low_lcl  * fx AS prc_low,
        prc_open_lcl * fx AS prc_open,
        (prc_local   * fx) * cshoc AS me,
        cshtrd       * (prc_local * fx) AS dolvol,
        ri_local     * fx AS ri,
        COALESCE(div, 0)   * fx_div AS div_tot,
        COALESCE(divd, 0)  * fx_div AS div_cash,
        COALESCE(divsp, 0) * fx_div AS div_spc,
        last_day(datadate) AS eom

    FROM __comp_dsf2;

        """)

        # row order is not needed: the filter step sorts the columns it uses, and every
        # other reader of __comp_dsf sorts or groups by key itself (gen_secd_data's float
        # sums then vary at about 1e-15, within the 1e-10 tolerance)
        con.execute("SET preserve_insertion_order = false")
        if apply_correction:
            # the exchange country feeds the filters' country-specific price thresholds
            con.register("exchanges", comp_exchanges(paths).select(["exchg", "excntry"]))
            unfiltered_path = paths.interim_dir / "__corr_filter_input.parquet"
            con.execute(f"""
        COPY (
            SELECT t.*, e.excntry
            FROM __comp_dsf3 AS t
            LEFT JOIN exchanges AS e
                USING (exchg)
        ) TO '{unfiltered_path.as_posix()}' (FORMAT PARQUET);
            """)
            merged_path = unfiltered_path
        else:
            merged_path = paths.interim_dir / "__comp_dsf.parquet"
            con.execute(f"""
        COPY (SELECT * EXCLUDE (qunit) FROM __comp_dsf3) TO '{merged_path.as_posix()}' (FORMAT PARQUET);
            """)

    drop_duplicate_security_dates(paths, merged_path)
    gen_secm_data(paths)

    # Screen stock-months; daily rows and SECM rows follow their month's decision
    if apply_correction:
        decisions_path = paths.interim_dir / "__corr_screen.parquet"
        screen_stock_months(
            pl.scan_parquet(unfiltered_path), _screen_panel(paths, unfiltered_path)
        ).write_parquet(decisions_path)
        decisions = pl.scan_parquet(decisions_path)
        apply_screen(pl.scan_parquet(unfiltered_path), decisions).drop("qunit").sink_parquet(
            paths.interim_dir / "__comp_dsf.parquet"
        )
        secm_path = paths.interim_dir / "secm_data.parquet"
        screened_secm = paths.interim_dir / "__corr_secm_screened.parquet"
        apply_screen(pl.scan_parquet(secm_path), decisions).sink_parquet(screened_secm)
        screened_secm.replace(secm_path)

        # Clean up temp files
        for f in paths.interim_dir.glob("__corr_*.parquet"):
            f.unlink()

    # Clean up corrected temp files if they exist
    if apply_correction:
        for f in ["__comp_g_secd_corrected.parquet", "__comp_secd_corrected.parquet"]:
            (paths.interim_dir / f).unlink(missing_ok=True)


def drop_duplicate_security_dates(paths: DataPaths, file_path: Path) -> None:
    """
    Description:
        Keep one row per (gvkey, iid, datadate) in the merged daily Compustat file. A
        security-date repeats when it is in both the North America and the Global file with
        different values (the merge joins on every column) or when a join fans out.

    Steps:
        1) Find keys held by more than one row; if there are none, leave the file as is.
        2) Otherwise rewrite file_path. Rows with a unique key stay as they are. Of rows
           sharing a key, keep the one with a valid price (prc_local and curcdd present,
           prcstd in {3, 4, 10}), then the highest prcstd, then a main exchange (exch_main),
           then the highest dolvol, then the first in the order of all columns, so the choice
           never depends on the input order.

    Output:
        file_path with one row per (gvkey, iid, datadate).
    """
    data = file_path.as_posix()
    # IS NOT DISTINCT FROM: NULL keys form one group, as in GROUP BY
    same_key = """t.gvkey IS NOT DISTINCT FROM k.gvkey
                    AND t.iid IS NOT DISTINCT FROM k.iid
                    AND t.datadate IS NOT DISTINCT FROM k.datadate"""
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        CREATE TABLE dup_keys AS
        SELECT gvkey, iid, datadate
        FROM read_parquet('{data}')
        GROUP BY gvkey, iid, datadate
        HAVING count(*) > 1
        """)
        if con.execute("SELECT count(*) FROM dup_keys").fetchone()[0] == 0:
            return
        con.register("exchanges", comp_exchanges(paths).select(["exchg", "exch_main"]))
        # row order is not needed (see gen_comp_dsf)
        con.execute("SET preserve_insertion_order = false")
        deduped = file_path.with_name(f"{file_path.stem}_deduped.parquet")
        con.execute(f"""
        COPY (
            WITH kept AS (
                SELECT DISTINCT ON (gvkey, iid, datadate) *
                FROM (
                    SELECT t.*, e.exch_main AS _exch_main
                    FROM read_parquet('{data}') AS t
                    SEMI JOIN dup_keys AS k ON {same_key}
                    LEFT JOIN exchanges AS e USING (exchg)
                )
                ORDER BY gvkey, iid, datadate,
                    -- a row gen_secd_data keeps
                    COALESCE(prc_local IS NOT NULL AND curcdd IS NOT NULL
                             AND prcstd IN (3, 4, 10), FALSE) DESC,
                    -- gen_returns_df's rule, so prices and the return come from one row
                    prcstd DESC NULLS LAST,
                    _exch_main DESC NULLS LAST,
                    dolvol DESC NULLS LAST,
                    COLUMNS(* EXCLUDE (gvkey, iid, datadate))
            )
            SELECT t.*
            FROM read_parquet('{data}') AS t
            ANTI JOIN dup_keys AS k ON {same_key}
            UNION ALL
            SELECT * EXCLUDE (_exch_main) FROM kept
        ) TO '{deduped.as_posix()}' (FORMAT PARQUET)
        """)
    deduped.replace(file_path)


def gen_secd_data(
    paths: DataPaths, dsf_path: Path | None = None, out_path: Path | None = None
) -> None:
    """
    Description:
        Aggregate daily Compustat (__comp_dsf) to month-end security data (SECD-like monthly),
        resolving multiple daily rows and computing monthly highs/lows/divs/volume.

    Steps:
        1) Read dsf_path (default __comp_dsf.parquet) in place with DuckDB.
        2) Compute monthly aggregates per {gvkey, iid, eom} over all daily rows, at adjusted units:
        - prc_highm/prc_lowm: month max/min using pre-adjusted local price with ajexdi.
        - div_*m: sum of monthly dividends (by type) adjusted.
        - cshtrm: sum of adjusted share turnover; dolvolm: sum of USD dollar volume.
        3) Keep valid rows (local price/currency present, prcstd in {3,4,10}) on the last valid
        datadate in the month; scale the aggregates by each row's ajexdi.
        - source=1 to mark SECD pipeline.
        4) Write to out_path (default secd_data.parquet), sorted by gvkey, iid, eom.

    Output:
        Parquet: secd_data.parquet (monthly aggregates from daily Compustat pipeline).
    """
    dsf = (dsf_path or paths.interim_dir / "__comp_dsf.parquet").as_posix()
    out = (out_path or paths.interim_dir / "secd_data.parquet").as_posix()
    valid = "prc_local IS NOT NULL AND curcdd IS NOT NULL AND prcstd IN (3, 4, 10)"
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            WITH monthly AS (
                SELECT
                    gvkey,
                    iid,
                    eom,
                    GREATEST(MAX(prc / ajexdi), MAX(prc_high / ajexdi)) AS prc_high_adj,
                    LEAST(MIN(prc / ajexdi), MIN(prc_low / ajexdi)) AS prc_low_adj,
                    SUM(div_tot / ajexdi) AS div_tot_adj,
                    SUM(div_cash / ajexdi) AS div_cash_adj,
                    SUM(div_spc / ajexdi) AS div_spc_adj,
                    SUM(cshtrd / ajexdi) AS cshtr_adj,
                    SUM(dolvol) AS dolvol,
                    MAX(datadate) FILTER (WHERE {valid}) AS max_date
                FROM read_parquet('{dsf}')
                GROUP BY gvkey, iid, eom
            )
            SELECT
                d.* EXCLUDE (cshtrd, div_tot, div_cash, div_spc, dolvol, prc_high, prc_low),
                m.prc_high_adj * d.ajexdi AS prc_high,
                m.prc_low_adj * d.ajexdi AS prc_low,
                m.div_tot_adj * d.ajexdi AS div_tot,
                m.div_cash_adj * d.ajexdi AS div_cash,
                m.div_spc_adj * d.ajexdi AS div_spc,
                m.cshtr_adj * d.ajexdi AS cshtrm,
                m.dolvol,
                1 AS source
            FROM read_parquet('{dsf}') AS d
            -- IS NOT DISTINCT FROM: NULL keys form one group, as in GROUP BY
            JOIN monthly AS m
                ON d.gvkey IS NOT DISTINCT FROM m.gvkey
                AND d.iid IS NOT DISTINCT FROM m.iid
                AND d.eom IS NOT DISTINCT FROM m.eom
                AND d.datadate = m.max_date
            WHERE {valid}
            ORDER BY d.gvkey, d.iid, d.eom
        ) TO '{out}' (FORMAT PARQUET)
        """)


def gen_secm_data(paths: DataPaths):
    """
    Description:
        Build Compustat SECM-derived monthly records (direct monthly pricing),
        harmonize units, convert to USD, and output month-end rows.

    Steps:
        1) Build daily FX in Polars (DuckDB reads the frame directly); read SECM and firm-shares
        in place with DuckDB.
        2) In CTE:
        - Map SECM fields to local price/hi/low/ajex, compute cshoc fallback from firm-shares,
            adjust NASDAQ cshtrm by historical factors.
        - Join FX for trading and dividend currencies; compute ri_local.
        3) Project to final fields: USD prc, prc_high/low, ME, dolvol, RI, total dividends (cash/special null),
        prcstd=10, source=0, and eom=last_day(datadate).
        4) Write to secm_data.parquet.

    Output:
        Parquet: secm_data.parquet (monthly Compustat SECM-based observations in USD).
    """
    secm = (paths.raw_tables_dir / "comp_secm.parquet").as_posix()
    firm_shares2 = (paths.interim_dir / "__firm_shares2.parquet").as_posix()
    out = (paths.interim_dir / "secm_data.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.register("fx", compustat_fx(paths).rename({"datadate": "date"}))
        con.execute(f"""
        COPY (
        WITH base AS (
        SELECT
            a.gvkey, a.iid, a.datadate, last_day(a.datadate) AS eom, a.tpci, a.exchg, a.dvpsxm,
            a.curcdm       AS curcdd,
            a.prccm        AS prc_local,
            a.prchm        AS prc_high_local,
            a.prclm        AS prc_low_local,
            a.ajexm        AS ajexdi,
            coalesce(a.cshom/1e6, a.csfsm/1e3, a.cshoq, b.csho_fund * b.ajex_fund / a.ajexm) AS cshoc,
            CASE
            WHEN a.exchg = 14 AND a.datadate <  DATE '2001-02-01' THEN a.cshtrm/2
            WHEN a.exchg = 14 AND a.datadate <= DATE '2001-12-31' THEN a.cshtrm/1.8
            WHEN a.exchg = 14 AND a.datadate <= DATE '2003-12-31' THEN a.cshtrm/1.6
            ELSE a.cshtrm
            END AS cshtrm,
            CASE WHEN a.curcdm    = 'USD' THEN 1 ELSE c.fx END AS fx,
            CASE WHEN a.curcddvm  = 'USD' THEN 1 ELSE d.fx END AS fx_div,
            a.prccm / a.ajexm * a.trfm AS ri_local
        FROM read_parquet('{secm}') AS a
        LEFT JOIN read_parquet('{firm_shares2}') AS b
            ON a.gvkey    = b.gvkey  AND a.datadate = b.ddate
        LEFT JOIN fx AS c
            ON a.curcdm   = c.curcdd AND a.datadate = c.date
        LEFT JOIN fx AS d
            ON a.curcddvm = d.curcdd AND a.datadate = d.date
        )
        SELECT
        gvkey    , iid   , datadate, eom   , tpci    , exchg, curcdd,
        prc_local, ajexdi, cshoc   , cshtrm, ri_local, fx,
        0 AS source,
        10 as prcstd,
        prc_high_local * fx AS prc_high,
        prc_low_local  * fx AS prc_low,
        prc_local      * fx                AS prc,
        prc_local      * fx * cshoc        AS me,
        cshtrm         * fx * prc_local    AS dolvol,
        ri_local       * fx                AS ri,
        dvpsxm         * fx_div            AS div_tot,
        NULL::DOUBLE                       AS div_cash,
        NULL::DOUBLE                       AS div_spc
        FROM base
        ) TO '{out}' (FORMAT PARQUET)
        """)


def gen_comp_msf(paths: DataPaths):
    """
    Description:
        Merge SECD-based and SECM-based monthly datasets into a single Compustat MSF-like file.
        Prefer SECD (source=1) when both sources exist for the same {gvkey,iid,eom}.

    Steps:
        1) Build secd_data.parquet from the daily data (gen_secd_data); secm_data.parquet
           comes from gen_comp_dsf.
        2) Merge the two (_merge_secd_secm).

    Output:
        Parquet: __comp_msf.parquet (monthly Compustat security master in USD).
    """
    gen_secd_data(paths)
    _merge_secd_secm(
        paths,
        paths.interim_dir / "secd_data.parquet",
        paths.interim_dir / "secm_data.parquet",
        paths.interim_dir / "__comp_msf.parquet",
    )


def _merge_secd_secm(paths: DataPaths, secd_path: Path, secm_path: Path, out_path: Path) -> None:
    """
    Description:
        Merge SECD-based and SECM-based monthly records, one row per {gvkey, iid, eom}.

    Steps:
        1) Read both in place; select a common column set and cast types consistently.
        2) UNION the two sources; for each {gvkey,iid,eom} window count n rows.
        3) Keep either the single row (n=1) or, if n=2, prefer source=1 (SECD).
        4) Drop helper columns and deduplicate on {gvkey, iid, eom}, keeping the
           row with the latest datadate (closest to month-end), then the highest prcstd.

    Output:
        Parquet at out_path.
    """
    common_vars = [
        "gvkey",
        "iid",
        "datadate",
        "eom",
        "tpci",
        "exchg",
        "curcdd",
        "prc_local",
        "prc_high",
        "prc_low",
        "ajexdi",
        "cshoc",
        "ri_local",
        "fx",
        "prc",
        "me",
        "cshtrm",
        "dolvol",
        "ri",
        "div_tot",
        "div_cash",
        "div_spc",
        "prcstd",
        "source",
    ]
    cols = ", ".join(
        f"CAST({c} AS DOUBLE) AS {c}" if c in ("ajexdi", "prc_local") else c for c in common_vars
    )
    secd = secd_path.as_posix()
    secm = secm_path.as_posix()
    out = out_path.as_posix()
    # Deterministic dedup (issue #69): keep the latest datadate per {gvkey, iid, eom},
    # then the highest prcstd, the prepare_comp_sf rule.
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            WITH counted AS (
                SELECT *, COUNT(gvkey) OVER (PARTITION BY gvkey, iid, eom) AS n
                FROM (
                    SELECT {cols} FROM read_parquet('{secd}')
                    UNION ALL
                    SELECT {cols} FROM read_parquet('{secm}')
                )
            )
            SELECT * EXCLUDE (n, source)
            FROM counted
            WHERE n = 1 OR (n = 2 AND source = 1)
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY gvkey, iid, eom ORDER BY datadate DESC, prcstd DESC
            ) = 1
        ) TO '{out}' (FORMAT PARQUET)
        """)


def _screen_panel(paths: DataPaths, daily_path: Path) -> pl.LazyFrame:
    """
    Description:
        The stock-months the Compustat correction screens: the month-end rows comp_msf would
        hold if daily_path were the daily data, with QUNIT and the exchange country.

    Steps:
        1) Month-end rows of daily_path (gen_secd_data), merged with secm_data.parquet
           (_merge_secd_secm).
        2) Attach QUNIT from the daily month-end row (null for SECM rows and North
           America) and excntry from the exchange.

    Output:
        LazyFrame over interim scratch files (removed with the __corr_* spill files).
    """
    secd = paths.interim_dir / "__corr_monthly_secd.parquet"
    merged = paths.interim_dir / "__corr_monthly_panel.parquet"
    gen_secd_data(paths, daily_path, secd)
    _merge_secd_secm(paths, secd, paths.interim_dir / "secm_data.parquet", merged)
    keys = ["gvkey", "iid", "datadate"]
    return (
        pl.scan_parquet(merged)
        .join(pl.scan_parquet(secd).select(*keys, "qunit"), on=keys, how="left", nulls_equal=True)
        .with_columns(pl.col("exchg").cast(pl.Int64))
        .join(
            comp_exchanges(paths).lazy().select(pl.col("exchg").cast(pl.Int64), "excntry"),
            on="exchg",
            how="left",
        )
    )


def comp_exchanges(paths: DataPaths):
    """
    Description:
        Build an exchange→country lookup with “main exchange” flag for Compustat exchanges.

    Steps:
        1) Define a list of special exchange codes that should not be flagged as main.
        2) Using __ex_country1 (exchg→excntry pairs):
        a) SQL: for each exchg, if it maps to multiple countries label 'multi national',
            else use its single country.
        b) Join to comp_r_ex_codes for descriptions/codes; cast exchg to int64.
        3) Compute exch_main = 1 when (excntry ≠ 'multi national') and exchg not in special_exchanges; else 0.
        4) Return the resulting Polars DataFrame.

    Output:
        DataFrame mapping exchg → {excntry, exchgdesc/exchgcd if present, exch_main}.
    """
    special_exchanges = [
        0,
        1,
        2,
        3,
        4,
        15,
        16,
        17,
        18,
        21,
        13,
        19,
        20,
        127,
        150,
        157,
        229,
        263,
        269,
        281,
        283,
        290,
        320,
        326,
        341,
        342,
        347,
        348,
        349,
        352,
    ]
    # 15, 16, 17, 18, 21 US exchanges not in NYSE, Amex and NASDAQ
    # 150 AIAF Mercado De Renta Fija --> Spanish exchange for trading debt securities https://practiceguides.chambers.com/practice-guides/capital-markets-debt-2019/spain/1-debt-marketsexchanges
    # 349 BATS Chi-X Europe --> Trades stocks from various european exchanges. Should we keep it?
    # 352 CHI-X Australia --> Only Trades securities listed on ASX (exchg=106). Should we keep it?
    SQL_query = """
        SELECT DISTINCT exchg,
            CASE
                WHEN COUNT(DISTINCT excntry) > 1 THEN 'multi national'
                ELSE MAX(excntry)
            END AS excntry
        FROM frame
        WHERE excntry IS NOT NULL AND exchg IS NOT NULL
        GROUP BY exchg
        """
    exch_exp = (
        pl.when(
            (col("excntry") != "multi national") & (col("exchg").is_in(special_exchanges).not_())
        )
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias("exch_main")
    )
    comp_r_ex_codes = pl.read_parquet(
        paths.interim_dir / "raw_data_dfs" / "comp_r_ex_codes.parquet"
    )
    __ex_country = pl.read_parquet(paths.interim_dir / "raw_data_dfs" / "__ex_country1.parquet")
    __ex_country = (
        pl.SQLContext(frame=__ex_country)
        .execute(SQL_query)
        .collect()
        .sort("exchg")
        .join(comp_r_ex_codes, how="left", left_on="exchg", right_on="exchgcd")
        .with_columns(col("exchg").cast(pl.Int64))
        .with_columns(exch_exp)
    )
    return __ex_country


def add_primary_sec(paths: DataPaths, data_path, datevar, file_name):
    """
    Description:
        Flag primary securities: iid equals the primary iid that Compustat's primary-issue
        history (ROW/USA/CAN) records for the date, or the company header's when no history
        record covers the date.

    Steps:
        1) Per (gvkey, iid, datevar), range-join the three histories and the header on the
           key columns only; primary_sec = 1 if iid matches any region.
        2) Join primary_sec back onto the full rows, keep one row per (gvkey, iid, datevar)
           and write file_name sorted by (gvkey, iid, datevar). The daily input is already
           unique (drop_duplicate_security_dates); this catches a key repeated by a later
           join or on the monthly path. Of rows sharing a key, keep the one with a valid
           price (prc_local and curcdd present, prcstd in {3, 4, 10}), then the highest
           prcstd, then a main exchange (exch_main), then the highest dolvol; any remaining
           tie goes to the first row in the order of all columns, as in
           drop_duplicate_security_dates.

    Output:
        Parquet at file_name: one row per (gvkey, iid, datevar) of the input, plus an
        integer column primary_sec ∈ {0,1}.
    """
    raw_data_dfs = paths.interim_dir / "raw_data_dfs"
    data = Path(data_path).as_posix()
    prihistrow, prihistusa, prihistcan, header = (
        (raw_data_dfs / f"{name}.parquet").as_posix()
        for name in ("__prihistrow", "__prihistusa", "__prihistcan", "__header")
    )
    with _duckdb_connect(paths) as con:
        # insertion-order preservation is irrelevant under an explicit ORDER BY and only
        # inflates the sort's memory
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"""
        COPY (
            WITH flags AS (
                -- overlapping history records can match a security-date more than once
                -- with conflicting answers; primary wins (issue #69)
                SELECT
                    a.gvkey, a.iid, a.{datevar},
                    MAX(CASE WHEN a.iid IN (
                            COALESCE(b.prihistrow, e.prirow),
                            COALESCE(c.prihistusa, e.priusa),
                            COALESCE(d.prihistcan, e.prican))
                        THEN 1 ELSE 0 END) AS primary_sec
                FROM read_parquet('{data}') AS a
                LEFT JOIN read_parquet('{prihistrow}') AS b
                    ON a.gvkey = b.gvkey
                    AND a.{datevar} BETWEEN b.effdate AND COALESCE(b.thrudate, DATE '2262-04-11')
                LEFT JOIN read_parquet('{prihistusa}') AS c
                    ON a.gvkey = c.gvkey
                    AND a.{datevar} BETWEEN c.effdate AND COALESCE(c.thrudate, DATE '2262-04-11')
                LEFT JOIN read_parquet('{prihistcan}') AS d
                    ON a.gvkey = d.gvkey
                    AND a.{datevar} BETWEEN d.effdate AND COALESCE(d.thrudate, DATE '2262-04-11')
                LEFT JOIN read_parquet('{header}') AS e
                    ON a.gvkey = e.gvkey
                GROUP BY a.gvkey, a.iid, a.{datevar}
            ),
            dup_keys AS (
                SELECT gvkey, iid, {datevar}
                FROM read_parquet('{data}')
                GROUP BY gvkey, iid, {datevar}
                HAVING count(*) > 1
            ),
            -- of rows sharing a key, keep one by the rule in the docstring; ordering every
            -- column is costly, so only the rows of duplicated keys go through it
            deduped AS (
                SELECT t.*
                FROM read_parquet('{data}') AS t
                -- IS NOT DISTINCT FROM: NULL keys form one group, as in GROUP BY
                ANTI JOIN dup_keys AS k
                    ON t.gvkey IS NOT DISTINCT FROM k.gvkey
                    AND t.iid IS NOT DISTINCT FROM k.iid
                    AND t.{datevar} IS NOT DISTINCT FROM k.{datevar}
                UNION ALL
                (SELECT DISTINCT ON (t.gvkey, t.iid, t.{datevar}) t.*
                 FROM read_parquet('{data}') AS t
                 SEMI JOIN dup_keys AS k
                     ON t.gvkey IS NOT DISTINCT FROM k.gvkey
                     AND t.iid IS NOT DISTINCT FROM k.iid
                     AND t.{datevar} IS NOT DISTINCT FROM k.{datevar}
                 ORDER BY gvkey, iid, {datevar},
                     -- a row gen_secd_data keeps
                     COALESCE(prc_local IS NOT NULL AND curcdd IS NOT NULL
                              AND prcstd IN (3, 4, 10), FALSE) DESC,
                     -- gen_returns_df's rule, so prices and the return come from one row
                     prcstd DESC NULLS LAST,
                     exch_main DESC NULLS LAST,
                     dolvol DESC NULLS LAST,
                     COLUMNS(* EXCLUDE (gvkey, iid, {datevar})))
            )
            SELECT deduped.*, flags.primary_sec
            FROM deduped
            JOIN flags
                ON deduped.gvkey IS NOT DISTINCT FROM flags.gvkey
                AND deduped.iid IS NOT DISTINCT FROM flags.iid
                AND deduped.{datevar} IS NOT DISTINCT FROM flags.{datevar}
            ORDER BY deduped.gvkey, deduped.iid, deduped.{datevar}
        ) TO '{Path(file_name).as_posix()}' (FORMAT PARQUET)
        """)


def load_rf_and_exchange_data(paths: DataPaths):
    """
    Description:
        Load auxiliary monthly T-bill returns, Fama–French RF, and exchange→country mapping.

    Steps:
        1) Read crsp_mcti_t30ret and create merge_aux = MMYY(caldt); drop caldt.
        2) Read ff_factors_monthly and create merge_aux = MMYY(date); drop date.
        3) Build exchange mapping via comp_exchanges().

    Output:
        Tuple of (crsp_mcti LazyFrame, ff_factors_monthly LazyFrame, exchanges DataFrame).
    """
    crsp_mcti = (
        pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "crsp_mcti_t30ret.parquet")
        .with_columns(merge_aux=gen_MMYY_column("caldt"))
        .drop("caldt")
    )
    ff_factors_monthly = (
        pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "ff_factors_monthly.parquet")
        .with_columns(merge_aux=gen_MMYY_column("date"))
        .drop("date")
    )
    __exchanges = comp_exchanges(paths)
    return crsp_mcti, ff_factors_monthly, __exchanges


def gen_returns_df(paths: DataPaths, freq):
    """
    Description:
        Compute returns (USD and local), return-lag gaps, and currency-switch fixes
        from Compustat security files (__comp_?sf.parquet).

    Steps:
        1) Determine ret_lag_dif: monthly via MMYY difference; daily via day difference.
        2) Filter valid rows (ri not null; prcstd in {3,4,10}); deduplicate on
           {gvkey,iid,datadate} keeping highest prcstd (best data quality); sort.
        3) Compute ret and ret_local as pct_change of ri and ri_local over (gvkey,iid).
        4) If iid unchanged but currency changed, set ret_local = ret (reset local base).
        5) Null-out ±∞/NaN returns; select core columns and collect.

    Output:
        Polars DataFrame with {gvkey,iid,datadate,ret,ret_local,ret_lag_dif}.
    """
    ret_lag_dif_exp = (
        (gen_MMYY_column("datadate") - gen_MMYY_column("datadate", 1)).over(["gvkey", "iid"])
        if freq == "m"
        else (
            (col("datadate") - col("datadate").shift(1)).over(["gvkey", "iid"]) / 86_400_000_000
        ).cast(pl.Int64)
    )

    base = pl.scan_parquet(paths.interim_dir / f"__comp_{freq}sf.parquet")
    __returns = (
        # Deterministic dedup: keep highest prcstd (Compustat data-quality ranking:
        # 3=bid/ask avg, 4=official close, 10=last available price).
        # Investigation (issue #69) found 0 duplicates in current monthly and daily
        # data, but the original .unique() was non-deterministic. The upstream
        # FULL OUTER JOIN in gen_comp_dsf() could produce duplicates if NA and
        # Global Compustat have differing computed values for the same security-date.
        base.filter((col("ri").is_not_null()) & (col("prcstd").is_in([3, 4, 10])))
        .sort(["gvkey", "iid", "datadate", "prcstd"])
        .unique(["gvkey", "iid", "datadate"], keep="last")
        .sort(["gvkey", "iid", "datadate"])
        .with_columns(
            ret=col("ri").pct_change().over(["gvkey", "iid"]),
            ret_local=col("ri_local").pct_change().over(["gvkey", "iid"]),
            ret_lag_dif=ret_lag_dif_exp,
            lagged_iid=col("iid").shift(1).over(["gvkey", "iid"]),
            lagged_curcdd=col("curcdd").shift(1).over(["gvkey", "iid"]),
        )
        .with_columns(
            ret_local=pl.when(
                (col("iid") == col("lagged_iid")) & (col("curcdd") != col("lagged_curcdd"))
            )
            .then(col("ret"))
            .otherwise(col("ret_local"))
        )
        .with_columns(
            # null inf/nan and implausible returns > 1000% (ret <= 10 filter):
            # a return this large after the price correction is a likely
            # uncorrected data error rather than a real price move.
            ret_local=pl.when(
                col("ret_local").is_infinite() | col("ret_local").is_nan() | (col("ret_local") > 10)
            )
            .then(None)
            .otherwise(col("ret_local")),
            ret=pl.when(col("ret").is_infinite() | col("ret").is_nan() | (col("ret") > 10))
            .then(None)
            .otherwise(col("ret")),
        )
        .select(["gvkey", "iid", "datadate", "ret", "ret_local", "ret_lag_dif"])
    )
    return __returns.collect()


def gen_delist_df(paths: DataPaths, __returns):
    """
    Description:
        Build an gvkey,iid-level delisting date/return table from last valid return and Compustat security info.

    Steps:
        1) From __returns, keep final nonzero/non-null ret_local per (gvkey,iid).
        2) Join __sec_info to get secstat/dlrsni; keep inactive (secstat='I').
        3) Map delisting code {02,03} → dlret = -0.30 else 0.0; rename columns.

    Output:
        DataFrame {gvkey,iid,date_delist,dlret} for use in delisting adjustments.
    """
    __sec_info = pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "__sec_info.parquet")
    __delist = (
        __returns.lazy()
        .filter((col("ret_local").is_not_null()) & (col("ret_local") != 0.0))
        .select(["gvkey", "iid", "datadate"])
        .sort(["gvkey", "iid", "datadate"])
        .unique(["gvkey", "iid"], keep="last")
        .join(__sec_info, how="left", on=["gvkey", "iid"])
        .rename({"datadate": "date_delist"})
        .filter(col("secstat") == "I")
        .with_columns(
            dlret=pl.when(col("dlrsni").is_in(["02", "03"]))
            .then(pl.lit(-0.3))
            .otherwise(pl.lit(0.0))
        )
        .select(["gvkey", "iid", "date_delist", "dlret"])
    )
    return __delist.collect()


def gen_temporary_sf(paths: DataPaths, freq, __returns, __delist):
    """
    Description:
        Merge base price file with returns and delist info; apply delisting
        returns on the delisting date and truncate after delisting.

    Steps:
        1) Join base (Compustat sf) with __returns and __delist on identifiers.
        2) Keep rows where datadate ≤ date_delist or date_delist is null.
        3) On delist date, compound dlret into both ret and ret_local.
        4) Drop raw RI and delist helper columns.

    Output:
        Polars LazyFrame with returns adjusted for delisting.
    """
    base = pl.scan_parquet(paths.interim_dir / f"__comp_{freq}sf.parquet")
    temp_sf = (
        base.join(__returns.lazy(), how="left", on=["gvkey", "iid", "datadate"])
        .join(__delist.lazy(), how="left", on=["gvkey", "iid"])
        .filter((col("datadate") <= col("date_delist")) | (col("date_delist").is_null()))
        .with_columns(
            ret=pl.when(col("datadate") == col("date_delist"))
            .then((1 + col("ret")) * (1 + col("dlret")) - 1)
            .otherwise(col("ret")),
            ret_local=pl.when(col("datadate") == col("date_delist"))
            .then((1 + col("ret_local")) * (1 + col("dlret")) - 1)
            .otherwise(col("ret_local")),
        )
        .drop(["ri", "ri_local", "date_delist", "dlret"])
    )
    return temp_sf


def add_rf_and_exchange_data_to_temporary_sf(paths: DataPaths, freq, temp_sf):
    """
    Description:
        Append T-bill / RF and exchange metadata to the temp security file; compute excess returns.

    Steps:
        1) Add merge_aux = MMYY(datadate); left-join T-bill (t30ret) and FF RF on merge_aux.
        2) Compute ret_exc = ret − (t30ret or rf)/scale, with scale=1 (m) or 21 (d).
        3) Cast exchg to int64 and join exchange-country mapping.

    Output:
        Polars LazyFrame temp_sf with ret_exc and exchange info attached.
    """
    crsp_mcti, ff_factors_monthly, __exchanges = load_rf_and_exchange_data(paths)
    scale = 1 if (freq == "m") else 21
    temp_sf = (
        temp_sf.with_columns(merge_aux=gen_MMYY_column("datadate"))
        .join(crsp_mcti, how="left", on="merge_aux")
        .join(ff_factors_monthly, how="left", on="merge_aux")
        .with_columns(ret_exc=col("ret") - pl.coalesce(["t30ret", "rf"]) / scale)
        .drop(["merge_aux", "rf", "t30ret"])
        .with_columns(col("exchg").cast(pl.Int64))
        .join(__exchanges.lazy(), how="left", on=["exchg"])
    )
    return temp_sf


def process_comp_sf1(paths: DataPaths, freq):
    """
    Description:
        Full pipeline to build Compustat monthly or daily security files with returns,
        excess returns, exchange flags, and primary_sec indicator.  For daily
        frequency, also computes the Lou, Polk, and Skouras (2019) overnight /
        intraday decomposition in both USD and local currency:

            ret_intraday       = prc / prc_open - 1
            ret_overnight      = (1 + ret) / (1 + ret_intraday) - 1
            ret_intraday_local = ret_intraday   # FX cancels in open/close ratio
            ret_overnight_local = (1 + ret_local) / (1 + ret_intraday_local) - 1

        so that (1 + ret_intraday)(1 + ret_overnight) = (1 + ret) and
        (1 + ret_intraday_local)(1 + ret_overnight_local) = (1 + ret_local).

    Steps:
        1) If monthly, run gen_comp_msf() to ensure comp_msf/parquets exist.
        2) Compute __returns → gen_delist_df → gen_temporary_sf.
        3) Add RF/exchange metadata; write __comp_sf2.parquet.
        4) For daily, compute LPS (2019) overnight/intraday return decomposition
           (USD and local) when prc_open is available.
        5) Call add_primary_sec(...) to add primary_sec and write final comp_{freq}sf.parquet.

    Output:
        comp_msf.parquet or comp_dsf.parquet with enriched fields (ret_exc,
        primary_sec, and for daily: ret_intraday, ret_overnight,
        ret_intraday_local, ret_overnight_local).
    """
    if freq == "m":
        gen_comp_msf(paths)
    __returns = gen_returns_df(paths, freq)
    __delist = gen_delist_df(paths, __returns)
    __comp_sf2 = gen_temporary_sf(paths, freq, __returns, __delist)
    __comp_sf2 = add_rf_and_exchange_data_to_temporary_sf(paths, freq, __comp_sf2)

    if freq == "d" and "prc_open" in __comp_sf2.collect_schema().names():
        __comp_sf2 = (
            __comp_sf2.with_columns(
                ret_intraday=pl.when((col("prc_open") > 0) & (col("prc") > 0))
                .then(col("prc") / col("prc_open") - 1)
                .otherwise(fl_none()),
            )
            .with_columns(
                ret_overnight=pl.when(col("ret_intraday").is_not_null() & col("ret").is_not_null())
                .then((1 + col("ret")) / (1 + col("ret_intraday")) - 1)
                .otherwise(fl_none()),
                ret_intraday_local=col("ret_intraday"),
            )
            .with_columns(
                ret_overnight_local=pl.when(
                    col("ret_intraday_local").is_not_null() & col("ret_local").is_not_null()
                )
                .then((1 + col("ret_local")) / (1 + col("ret_intraday_local")) - 1)
                .otherwise(fl_none()),
            )
        )

    __comp_sf2.sink_parquet(paths.interim_dir / "__comp_sf2.parquet")
    add_primary_sec(
        paths,
        paths.interim_dir / "__comp_sf2.parquet",
        "datadate",
        paths.interim_dir / f"comp_{freq}sf.parquet",
    )


def gen_MMYY_column(var, shift=None):
    """
    Description:
        Create an integer YYYY*12+MM index (optionally using lagged date).

    Steps:
        1) If shift is None: use var; else use var shifted by 1 over its group (as provided by caller).
        2) Compute year*12 + month; cast to Int32.

    Output:
        Polars expression yielding a month index (MMYY integer).
    """
    if shift is None:
        return (col(var).dt.year() * 12 + col(var).dt.month()).cast(pl.Int32)
    else:
        return (col(var).shift(1).dt.year() * 12 + col(var).shift(1).dt.month()).cast(pl.Int32)


def add_MMYY_column_drop_original(df, var):
    """
    Description:
        Convenience helper to add merge_aux = MMYY(var) and drop var.

    Steps:
        1) with_columns(merge_aux = gen_MMYY_column(var)).
        2) drop original date column var.

    Output:
        LazyFrame with merge_aux month index.
    """
    return df.with_columns(merge_aux=gen_MMYY_column(var)).drop(var)


@measure_time
def prepare_crsp_sf(paths: DataPaths, freq):
    """
    Description:
        Clean and finalize the CRSP security-file panel (monthly or daily) produced by gen_crsp_sf.
        This step adds trading-volume diagnostics, dividend totals, delisting-return adjustments,
        excess returns (over T-bill / RF), and company-level market equity, using the CIZ delist
        fields (DelReasonType/DelActionType/DelPaymentType/DelStatusType).  For daily frequency,
        also computes the Lou, Polk, and Skouras (2019) overnight / intraday decomposition in both
        USD and local currency.  The intraday leg uses prc_close (dlyclose, the actual closing
        trade) rather than prc (dlyprc, which may be a bid–ask midpoint):

            ret_intraday       = prc_close / prc_open - 1
            ret_overnight      = (1 + ret) / (1 + ret_intraday) - 1
            ret_intraday_local = ret_intraday   # FX cancels; for CRSP, ret_local == ret
            ret_overnight_local = (1 + ret) / (1 + ret_intraday_local) - 1

        so that (1 + ret_intraday)(1 + ret_overnight) = (1 + ret).  For CRSP (USD),
        ret_overnight_local equals ret_overnight because ret_local equals ret.

    Steps:
        1) Read raw_data_dfs/__crsp_sf_{freq}.parquet; cast key numeric columns; apply NASDAQ volume adjustment.
        2) Compute dollar volume and infer dividend totals from (ret − retx) scaled by lagged price and split factors.
        3) Join CRSP delists (crsp_{freq}sedelist); impute missing delret = −0.30 for “bad delist”
           buckets defined by CIZ codes; set ret=0 when ret is missing but delret exists; compound
           ret with delret unless MthDelFlg (del_flag) is A/P/V, meaning the delisting return is
           already in MthRet. Monthly joins on (permno, MMYY); daily on exact (permno, date).
        4) Join risk-free proxies (CRSP T-bill and FF RF) and compute excess return ret_exc; compute company ME by summing ME across permnos within permco-date.
        5) If daily, compute LPS (2019) overnight/intraday returns (USD and local).
        6) If monthly, rescale vol and dolvol for unit alignment.
        7) Drop helper columns and, if daily, CRSP's DlyDelFlg = Y rows; deduplicate by (permno, date),
           sort, and write crsp_{freq}sf.parquet.

    Output:
        Writes crsp_msf.parquet (freq="m") or crsp_dsf.parquet (freq="d") with cleaned returns,
        ret_exc, and for daily: ret_intraday, ret_overnight, ret_intraday_local, ret_overnight_local.
    """
    assert freq in ("m", "d")

    merge_vars = ["permno", "merge_aux"] if (freq == "m") else ["permno", "date"]

    __crsp_sf = (
        pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / f"__crsp_sf_{freq}.parquet")
        .with_columns(
            [
                col(var).cast(pl.Float64)
                for var in [
                    "prc",
                    "cfacshr",
                    "ret",
                    "retx",
                    "prc_high",
                    "prc_low",
                    "prc_open",
                    "prc_close",
                    "prc_prev",
                ]
            ]
            + [col("vol").cast(pl.Int64)]
        )
        .with_columns(
            adj_trd_vol_NASDAQ(
                "date",
                "vol",
                (pl.col("primaryexch") == "Q") & (pl.col("conditionaltype") == "RW"),
            )
        )
        .sort(["permno", "date"])
        .with_columns(
            dolvol=col("prc").abs() * col("vol"),
            div_tot=pl.when(col("cfacshr").shift(1).over("permno") != 0)
            .then(
                (
                    (col("ret") - col("retx"))
                    * col("prc").shift(1)
                    * (col("cfacshr") / col("cfacshr").shift(1))
                ).over("permno")
            )
            .otherwise(fl_none()),
            permno=col("permno").cast(pl.Int64),
            merge_aux=gen_MMYY_column("date"),
        )
    )

    crsp_mcti = add_MMYY_column_drop_original(
        pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "crsp_mcti_t30ret.parquet"), "caldt"
    )
    ff_factors_monthly = add_MMYY_column_drop_original(
        pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "ff_factors_monthly.parquet"), "date"
    )

    me_company_exp = (
        pl.when(pl.count("me").over(["permco", "date"]) != 0)
        .then(pl.coalesce(["me", 0.0]).sum().over(["permco", "date"]))
        .otherwise(fl_none())
    )

    scale = 1 if (freq == "m") else 21
    ret_exc_exp = col("ret") - pl.coalesce(["t30ret", "rf"]) / scale

    # CIZ flag-conditional delisting-return adjustment (Xia 2026, SSRN 7243220).
    #
    # Monthly — MthDelFlg (propagated as del_flag), per CRSP's flag metadata:
    #   A/P/V — delisting return already included in MthRet → skip compounding,
    #           except a V month whose MthRetX is just the price change to the
    #           delisting date (MthPrc / MthPrevPrc - 1): the delisting return is
    #           missing from it, so it is compounded as for G
    #   M     — excluded because the delisting return is missing → compound
    #           (+ −0.30 imputation for bad-delist buckets)
    #   G     — excluded because it is more than 10 days from the delisting
    #           date → compound
    #   N     — security active this period; delret is null after the join, so
    #           compounding is a no-op
    #   null  — no flag; compounded like N
    #
    # Daily — DlyDelFlg (propagated as del_flag):
    #   Y — post-delisting row on deldlydt whose DlyRet is the delisting return.
    #       It is off the main exchange (exch_main = 0) and is dropped below.
    #   N — last trading day (delistingdt): sedelist joins here and delret (or
    #       the −0.30 imputation) is compounded, so the delisting return is
    #       counted once in world_dsf.

    # --- sedelist join (frequency-specific key) ---
    if freq == "m":
        crsp_sedelist = pl.scan_parquet(
            paths.interim_dir / "raw_data_dfs" / "crsp_msedelist.parquet"
        ).with_columns(gen_MMYY_column("delistingdt").alias("merge_aux"))
    else:
        crsp_sedelist = pl.scan_parquet(
            paths.interim_dir / "raw_data_dfs" / "crsp_dsedelist.parquet"
        ).rename({"delistingdt": "date"})

    __crsp_sf = __crsp_sf.join(crsp_sedelist, how="left", on=merge_vars)

    # --- validate del_flag values ---
    if freq == "m":
        _KNOWN_DEL_FLAGS = {"A", "P", "M", "G", "N", "V"}
        _flag_label = "MthDelFlg"
    else:
        _KNOWN_DEL_FLAGS = {"Y", "N"}
        _flag_label = "DlyDelFlg"

    _observed_flags = (
        __crsp_sf.select(col("del_flag").drop_nulls().unique()).collect().to_series().to_list()
    )
    _unexpected = set(_observed_flags) - _KNOWN_DEL_FLAGS
    if _unexpected:
        warnings.warn(
            f"Unexpected {_flag_label} values {sorted(_unexpected)!r} in CRSP stock file; "
            "these will be compounded with delret (not in exclusion list). "
            "Review CRSP documentation and update the gate if needed.",
            stacklevel=2,
        )

    c1 = col("delret").is_null()

    # CIZ replacement for legacy "dlstcd == 500"
    c2 = (
        (col("delreasontype") == "UNAV")
        & (col("delactiontype") == "GDR")
        & (col("delpaymenttype") == "PRCF")
        & (col("delstatustype") == "VCL")
    )

    # CIZ replacement for legacy "dlstcd between 520 and 584"
    c3 = (
        (col("delactiontype") == "GDR")
        & (col("delpaymenttype") == "PRCF")
        & (col("delstatustype") == "VCL")
        & col("delreasontype").is_in(
            [
                "MVOT",  # Move to OTC
                "MTMK",  # Market Makers
                "SHLD",  # Shareholders
                "LP",  # Low Price
                "INSC",  # Insufficient Capital
                "INSF",  # Insufficient Float
                "CORQ",  # Company Request
                "DERE",  # Deregistration
                "BKPY",  # Bankruptcy
                "OFFRE",  # Offer Rescinded
                "DELQ",  # Delinquent
                "FARG",  # Failure to Register
                "EQRQ",  # Equity Requirements
                "DEEX",  # Denied Exception
                "FING",  # Financial Guidelines
            ]
        )
    )

    c4 = c1 & (c2 | c3)

    c5 = col("ret").is_null()
    c6 = col("delret").is_not_null()
    c7 = c5 & c6

    # Compound unless MthDelFlg says the delisting return is already in MthRet;
    # a null flag compounds (a no-op when no sedelist row joins).
    price_change = col("prc").abs() / col("prc_prev").abs() - 1
    v_without_delret = (col("del_flag") == "V") & (
        (col("retx") - price_change).abs() < CRSP_V_PRICE_CHANGE_TOL
    )
    needs_compound = ~col("del_flag").is_in(["A", "P", "V"]).fill_null(False) | (
        v_without_delret.fill_null(False)
    )
    __crsp_sf = (
        __crsp_sf
        # impute missing delret to -0.30 for "bad delist" buckets
        .with_columns(
            delret=pl.when(needs_compound & c4).then(pl.lit(-0.3)).otherwise(col("delret"))
        )
        # if ret missing but delret exists, set ret=0 so compounding works
        .with_columns(ret=pl.when(needs_compound & c7).then(pl.lit(0.0)).otherwise(col("ret")))
        # compound ret with delret unless MthDelFlg says MthRet includes it
        .with_columns(
            ret=pl.when(needs_compound)
            .then((col("ret") + 1) * (pl.coalesce(["delret", 0.0]) + 1) - 1)
            .otherwise(col("ret"))
        )
    )

    __crsp_sf = (
        __crsp_sf
        # rf joins
        .join(crsp_mcti, how="left", on="merge_aux")
        .join(ff_factors_monthly, how="left", on="merge_aux")
        .with_columns(ret_exc=ret_exc_exp, me_company=me_company_exp)
    )

    # LPS (2019) overnight/intraday return decomposition (daily only).
    # prc_close is the actual closing trade price (dlyclose), distinct from
    # prc (dlyprc) which may be a bid-ask midpoint.
    if freq == "d":
        __crsp_sf = (
            __crsp_sf.with_columns(
                ret_intraday=pl.when((col("prc_close") > 0) & (col("prc_open") > 0))
                .then(col("prc_close") / col("prc_open") - 1)
                .otherwise(fl_none()),
            )
            .with_columns(
                ret_overnight=pl.when(col("ret_intraday").is_not_null() & col("ret").is_not_null())
                .then((1 + col("ret")) / (1 + col("ret_intraday")) - 1)
                .otherwise(fl_none()),
                ret_intraday_local=col("ret_intraday"),
            )
            .with_columns(
                ret_overnight_local=pl.when(
                    col("ret_intraday_local").is_not_null() & col("ret").is_not_null()
                )
                .then((1 + col("ret")) / (1 + col("ret_intraday_local")) - 1)
                .otherwise(fl_none()),
            )
        )

    if freq == "m":
        __crsp_sf = __crsp_sf.with_columns(
            [(col(var) * 100).alias(var) for var in ["vol", "dolvol"]]
        )

    drop_cols = [
        "rf",
        "t30ret",
        "merge_aux",
        "del_flag",
        "prc_prev",
        "delret",
        "delreasontype",
        "delactiontype",
        "delpaymenttype",
        "delstatustype",
    ]
    if freq == "m":
        drop_cols.append("delistingdt")
    else:
        # delret is already compounded into the last trading day
        __crsp_sf = __crsp_sf.filter(pl.col("del_flag").ne_missing("Y"))

    __crsp_sf = __crsp_sf.drop(drop_cols).unique(["permno", "date"]).sort(["permno", "date"])

    __crsp_sf.collect().write_parquet(paths.interim_dir / f"crsp_{freq}sf.parquet")


@measure_time
def combine_crsp_comp_sf(paths: DataPaths) -> None:
    """
    Description:
        Create unified monthly and daily security datasets by combining CRSP and Compustat,
        determining the main observation per id/eom, and writing outputs.

    Steps:
        1) Connect to DuckDB (persistent file for out-of-core processing).
        2) Create monthly world table: normalize CRSP/Comp → UNION ALL → LEAD(ret_exc).
        3) Derive obs_main: prefer CRSP when multiple observations per (gvkey, iid, eom).
        4) Write __msf_world.parquet with deterministic dedup (primary_sec preferred
           on tie via ROW_NUMBER).
        5) Write world_dsf.parquet: normalize daily → UNION ALL → join obs_main → dedup.
        6) Clean up DuckDB file.

    Note on the dedup tie-break (ORDER BY source_crsp DESC, primary_sec DESC):
        CRSP rows use raw permno as id (5-digit ints), while Compustat rows construct
        ids as '1'/'2'/'3' || gvkey || iid[0:2] (9+ digit bigints). These id spaces
        never overlap, so any (id, eom) partition is either entirely CRSP or entirely
        Compustat — a "mixed" partition where source_crsp varies cannot exist.
        That makes `source_crsp DESC` effectively a no-op today; it is kept only to
        document the intended preference hierarchy and to remain correct if a future
        change unifies the id schemes.

        The tie-break that actually does the work is `primary_sec DESC`, and it
        only matters within Compustat partitions. When multiple Compustat rows share
        the same (id, eom) and disagree on primary_sec, preferring primary_sec=1
        gives the principled answer — "if any candidate row says this security is
        primary at this date, treat it as primary" — and makes the output
        deterministic across engines and row orderings.

    Output:
        '__msf_world.parquet' and 'world_dsf.parquet' ready for downstream processing.
    """
    (paths.interim_dir / "aux_combine_sf.ddb").unlink(missing_ok=True)
    con = duckdb.connect(str(paths.interim_dir / "aux_combine_sf.ddb"))
    crsp_msf_path = (paths.interim_dir / "crsp_msf.parquet").as_posix()
    comp_msf_path = (paths.interim_dir / "comp_msf.parquet").as_posix()
    crsp_dsf_path = (paths.interim_dir / "crsp_dsf.parquet").as_posix()
    comp_dsf_path = (paths.interim_dir / "comp_dsf.parquet").as_posix()
    msf_world_out = (paths.interim_dir / "__msf_world.parquet").as_posix()
    world_dsf_out = (paths.interim_dir / "world_dsf.parquet").as_posix()
    try:
        # Monthly: normalize CRSP/Comp, UNION ALL, compute ret_exc_lead1m
        con.execute(f"""
            CREATE TABLE sf_world_m AS
            WITH crsp_msf_norm AS (
                SELECT
                    permno AS id, permno, permco, gvkey, iid,
                    'USA' AS excntry,
                    exch_main::INT AS exch_main,
                    common::INT AS common,
                    1 AS primary_sec,
                    bidask::INT AS bidask,
                    primaryexch,
                    conditionaltype,
                    crsp_nyse::INT AS crsp_nyse,
                    NULL::VARCHAR AS comp_tpci,
                    NULL::BIGINT AS comp_exchg,
                    'USD' AS curcd,
                    1.0 AS fx,
                    date,
                    last_day(date) AS eom,
                    cfacshr AS adjfct,
                    shrout AS shares,
                    me, me_company, prc,
                    prc AS prc_local,
                    prc_high, prc_low, dolvol,
                    vol AS tvol,
                    ret,
                    ret AS ret_local,
                    ret_exc,
                    1::BIGINT AS ret_lag_dif,
                    div_tot,
                    NULL::DOUBLE AS div_cash,
                    NULL::DOUBLE AS div_spc,
                    1 AS source_crsp
                FROM read_parquet('{crsp_msf_path}')
            ),
            comp_msf_norm AS (
                SELECT
                    CAST(
                        CASE
                            WHEN iid LIKE '%W%' THEN '3' || gvkey || SUBSTRING(iid, 1, 2)
                            WHEN iid LIKE '%C%' THEN '2' || gvkey || SUBSTRING(iid, 1, 2)
                            ELSE '1' || gvkey || SUBSTRING(iid, 1, 2)
                        END AS BIGINT
                    ) AS id,
                    NULL::BIGINT AS permno,
                    NULL::BIGINT AS permco,
                    gvkey, iid, excntry,
                    exch_main::INT AS exch_main,
                    CASE WHEN tpci = '0' THEN 1 ELSE 0 END AS common,
                    primary_sec::INT AS primary_sec,
                    CASE WHEN prcstd = 4 THEN 1 ELSE 0 END AS bidask,
                    NULL::VARCHAR AS primaryexch,
                    NULL::VARCHAR AS conditionaltype,
                    0 AS crsp_nyse,
                    tpci AS comp_tpci,
                    exchg::BIGINT AS comp_exchg,
                    curcdd AS curcd,
                    fx,
                    datadate AS date,
                    eom,
                    ajexdi AS adjfct,
                    cshoc AS shares,
                    me,
                    me AS me_company,
                    prc, prc_local, prc_high, prc_low, dolvol,
                    cshtrm AS tvol,
                    ret, ret_local, ret_exc,
                    ret_lag_dif::BIGINT AS ret_lag_dif,
                    div_tot, div_cash, div_spc,
                    0 AS source_crsp
                FROM read_parquet('{comp_msf_path}')
            )
            SELECT *,
                CASE
                    WHEN LEAD(ret_lag_dif, 1) OVER (PARTITION BY id ORDER BY eom) != 1
                    THEN NULL
                    ELSE LEAD(ret_exc, 1) OVER (PARTITION BY id ORDER BY eom)
                END AS ret_exc_lead1m
            FROM (
                SELECT * FROM crsp_msf_norm
                UNION ALL
                SELECT * FROM comp_msf_norm
            ) unioned
        """)

        # Derive obs_main: prefer CRSP when multiple obs per (gvkey, iid, eom).
        # Deduplicate to (id, eom) before the join to avoid transient row inflation.
        con.execute("""
            CREATE TABLE obs_main AS
            SELECT id, eom, MAX(obs_main) AS obs_main
            FROM (
                SELECT id, eom,
                    CAST(CASE
                        WHEN cnt IN (0, 1) THEN 1
                        WHEN cnt > 1 AND source_crsp = 1 THEN 1
                        ELSE 0
                    END AS INT) AS obs_main
                FROM (
                    SELECT id, source_crsp, eom,
                        COUNT(gvkey) OVER (PARTITION BY gvkey, iid, eom) AS cnt
                    FROM sf_world_m
                ) sub
            ) dedup
            GROUP BY id, eom
        """)

        # Write monthly output with deterministic dedup (prefer CRSP)
        con.execute(f"""
            COPY (
                SELECT
                    id, permno, permco, gvkey, iid, excntry, exch_main, common,
                    primary_sec, bidask, primaryexch, conditionaltype, crsp_nyse, comp_tpci, comp_exchg,
                    curcd, fx, date, eom, adjfct, shares, me, me_company, prc, prc_local,
                    prc_high, prc_low, dolvol, tvol, ret, ret_local, ret_exc, ret_lag_dif,
                    div_tot, div_cash, div_spc, source_crsp, ret_exc_lead1m, obs_main
                FROM (
                    -- source_crsp DESC is a no-op today (CRSP/Comp ids don't collide);
                    -- primary_sec DESC is the real tie-break: when Compustat rows
                    -- disagree on primary_sec for the same (id, eom), prefer the
                    -- primary one. See combine_crsp_comp_sf docstring for details.
                    SELECT a.*, b.obs_main,
                        ROW_NUMBER() OVER (
                            PARTITION BY a.id, a.eom
                            ORDER BY a.source_crsp DESC, a.primary_sec DESC
                        ) AS _rn
                    FROM sf_world_m a
                    LEFT JOIN obs_main b ON a.id = b.id AND a.eom = b.eom
                ) ranked
                WHERE _rn = 1
                ORDER BY id, eom
            ) TO '{msf_world_out}' (FORMAT PARQUET)
        """)

        # Free monthly table memory; keep obs_main for daily step
        con.execute("DROP TABLE sf_world_m")

        # Daily: normalize CRSP/Comp, UNION ALL, join obs_main, dedup, write
        con.execute(f"""
            COPY (
                WITH crsp_dsf_norm AS (
                    SELECT
                        permno AS id,
                        'USA' AS excntry,
                        exch_main::INT AS exch_main,
                        common::INT AS common,
                        1 AS primary_sec,
                        bidask::INT AS bidask,
                        'USD' AS curcd,
                        1.0 AS fx,
                        date,
                        last_day(date) AS eom,
                        cfacshr AS adjfct,
                        shrout AS shares,
                        me, dolvol,
                        vol AS tvol,
                        prc, prc_high, prc_low,
                        ret AS ret_local,
                        ret, ret_exc,
                        ret_intraday, ret_overnight,
                        ret_intraday_local, ret_overnight_local,
                        1::BIGINT AS ret_lag_dif,
                        1 AS source_crsp
                    FROM read_parquet('{crsp_dsf_path}')
                ),
                comp_dsf_norm AS (
                    SELECT
                        CAST(
                            CASE
                                WHEN iid LIKE '%W%' THEN '3' || gvkey || SUBSTRING(iid, 1, 2)
                                WHEN iid LIKE '%C%' THEN '2' || gvkey || SUBSTRING(iid, 1, 2)
                                ELSE '1' || gvkey || SUBSTRING(iid, 1, 2)
                            END AS BIGINT
                        ) AS id,
                        excntry,
                        exch_main::INT AS exch_main,
                        CASE WHEN tpci = '0' THEN 1 ELSE 0 END AS common,
                        primary_sec::INT AS primary_sec,
                        CASE WHEN prcstd = 4 THEN 1 ELSE 0 END AS bidask,
                        curcdd AS curcd,
                        fx,
                        datadate AS date,
                        last_day(datadate) AS eom,
                        ajexdi AS adjfct,
                        cshoc AS shares,
                        me, dolvol,
                        cshtrd AS tvol,
                        prc, prc_high, prc_low,
                        ret_local, ret, ret_exc,
                        ret_intraday, ret_overnight,
                        ret_intraday_local, ret_overnight_local,
                        ret_lag_dif::BIGINT AS ret_lag_dif,
                        0 AS source_crsp
                    FROM read_parquet('{comp_dsf_path}')
                ),
                sf_world_d AS (
                    SELECT * FROM crsp_dsf_norm
                    UNION ALL
                    SELECT * FROM comp_dsf_norm
                ),
                ranked AS (
                    -- See dedup tie-break note in monthly block above.
                    SELECT a.*, b.obs_main,
                        ROW_NUMBER() OVER (
                            PARTITION BY a.id, a.date
                            ORDER BY a.source_crsp DESC, a.primary_sec DESC
                        ) AS _rn
                    FROM sf_world_d a
                    LEFT JOIN obs_main b ON a.id = b.id AND a.eom = b.eom
                )
                SELECT
                    id, excntry, exch_main, common, primary_sec, bidask, curcd, fx,
                    date, eom, adjfct, shares, me, dolvol, tvol, prc, prc_high, prc_low,
                    ret_local, ret, ret_exc, ret_intraday, ret_overnight,
                    ret_intraday_local, ret_overnight_local,
                    ret_lag_dif, source_crsp, obs_main
                FROM ranked
                WHERE _rn = 1
                ORDER BY id, date
            ) TO '{world_dsf_out}' (FORMAT PARQUET)
        """)
    finally:
        con.close()
        (paths.interim_dir / "aux_combine_sf.ddb").unlink(missing_ok=True)


@measure_time
def compound_overnight_intraday(paths: DataPaths) -> None:
    """
    Description:
        Compound daily overnight/intraday returns (USD and local) to monthly
        and join onto world_msf.  This implements the monthly aggregation of
        the LPS (2019) decomposition: ret_X_m = prod(1 + ret_X_d) - 1 for
        X in {intraday, overnight, intraday_local, overnight_local}.  Also
        computes one-month-ahead leads (_lead1m) mirroring the ret_exc_lead1m
        logic.

    Steps:
        1) Read world_dsf.parquet with ret_intraday, ret_overnight,
           ret_intraday_local, and ret_overnight_local.
        2) For each (id, eom) group, compound daily returns to monthly.
        3) Left-join onto world_msf (__msf_world.parquet).
        4) Compute lead columns gated by ret_lag_dif == 1.
        5) Overwrite __msf_world.parquet.

    Output:
        Overwrites __msf_world.parquet with ret_intraday, ret_overnight,
        ret_intraday_local, ret_overnight_local, and their _lead1m variants.
    """
    msf_path = paths.interim_dir / "__msf_world.parquet"

    oi_cols = [
        "ret_intraday",
        "ret_overnight",
        "ret_intraday_local",
        "ret_overnight_local",
    ]

    monthly_oi = (
        pl.scan_parquet(paths.interim_dir / "world_dsf.parquet")
        .select(["id", "eom"] + oi_cols)
        .group_by(["id", "eom"])
        .agg(
            [
                pl.when(col(c).is_null().any())
                .then(fl_none())
                .otherwise((col(c) + 1).product() - 1)
                .alias(c)
                for c in oi_cols
            ]
        )
    )

    msf = (
        pl.scan_parquet(msf_path)
        .join(monthly_oi, on=["id", "eom"], how="left")
        .sort(["id", "eom"])
        .with_columns(
            [
                pl.when(col("ret_lag_dif").shift(-1).over("id") == 1)
                .then(col(c).shift(-1).over("id"))
                .otherwise(fl_none())
                .alias(f"{c}_lead1m")
                for c in oi_cols
            ]
        )
    )
    msf.collect().write_parquet(msf_path)


@measure_time
def crsp_industry(paths: DataPaths):
    """
    Description:
        Generate a daily panel of CRSP SIC/NAICS codes per permno based on name-date spans.

    Steps:
        1) Read permno0; nullify sic==0; build date ranges from secinfostartdt to secinfoenddt.
        2) Explode to daily rows; keep distinct (permno,date); sort.
        3) Write to crsp_ind.parquet.

    Output:
        Parquet crsp_ind.parquet with {permno,permco,date,sic,naics}.
    """
    permno0 = pl.scan_parquet(paths.interim_dir / "raw_data_dfs" / "permno0.parquet")
    permno0 = (
        permno0.with_columns(
            sic=pl.when(col("sic") == 0).then(pl.lit(None).cast(pl.Int64)).otherwise(col("sic"))
        )
        .with_columns(date=pl.date_ranges("secinfostartdt", "secinfoenddt"))
        .explode("date")
        .select(["permno", "permco", "date", "sic", "naics"])
        .unique(["permno", "date"])
        .sort(["permno", "date"])
    )
    permno0.collect().write_parquet(paths.interim_dir / "crsp_ind.parquet")


def comp_hgics(paths: DataPaths, lib):
    """
    Description:
        Expand Compustat GICS history (national/global) to a daily panel with forward-filled
        terminal dates and write separate outputs.

    Steps:
        1) Load raw file (national/global), sorted by (gvkey, indfrom); replace null gics
           with -999 sentinel.
        2) Compute row counts and terminal rows (latest indfrom per gvkey); set open-ended
           indthru to (max(indfrom) or END_DATE).
        3) Create date ranges [indfrom, indthru]; explode; unique per (gvkey,date).
        4) Write to na_hgics.parquet or g_hgics.parquet.

    Output:
        Parquet with {gvkey,date,gics} expanded to daily frequency.
    """
    raw_data_dfs = paths.interim_dir / "raw_data_dfs"
    file_paths = {
        "raw data": {
            "national": raw_data_dfs / "comp_hgics_na.parquet",
            "global": raw_data_dfs / "comp_hgics_gl.parquet",
        },
        "output": {
            "national": paths.interim_dir / "na_hgics.parquet",
            "global": paths.interim_dir / "g_hgics.parquet",
        },
    }
    data = pl.scan_parquet(file_paths["raw data"][lib]).sort(["gvkey", "indfrom"])
    if data.limit(1).collect().is_empty():
        warnings.warn(
            f"comp_hgics: {lib} GICS input is empty "
            f"({file_paths['raw data'][lib]}); "
            "downstream comp_ind.parquet will have null GICS for all firms "
            "unless the other side (national/global) provides coverage.",
            stacklevel=2,
        )
    data = data.with_columns(
        gics=pl.when(col("gics").is_null()).then(-999).otherwise(col("gics")),
        n=pl.len().over("gvkey"),
        n_aux=pl.cum_count("gvkey").over("gvkey"),
    )
    indthru_date = pl.max_horizontal(pl.col("indfrom").max(), pl.lit(END_DATE))
    c1 = col("n") == col("n_aux")
    c2 = col("indthru").is_null()
    data = (
        data.with_columns(indthru=pl.when(c1 & c2).then(indthru_date).otherwise(col("indthru")))
        .select(["gvkey", pl.date_ranges("indfrom", "indthru").alias("date"), "gics"])
        .explode("date")
        .unique(subset=["gvkey", "date"])
        .sort(["gvkey", "date"])
    )
    data.sink_parquet(file_paths["output"][lib])


def hgics_join(paths: DataPaths):
    """
    Description:
        Merge national and global GICS daily panels, preferring local (national) where available.

    Steps:
        1) Ensure comp_hgics('global') and comp_hgics('national') are created.
        2) Full join on (gvkey,date) with coalesce of gics fields.
        3) Deduplicate and sort; write comp_hgics.parquet.

    Output:
        Parquet comp_hgics.parquet with consolidated GICS per (gvkey,date).
    """
    comp_hgics(paths, "global")
    comp_hgics(paths, "national")
    global_data = pl.scan_parquet(paths.interim_dir / "g_hgics.parquet")
    local_data = pl.scan_parquet(paths.interim_dir / "na_hgics.parquet")
    gjoin = local_data.join(global_data, on=["gvkey", "date"], how="full", coalesce=True)
    gjoin = (
        gjoin.select(["gvkey", "date", pl.coalesce(["gics", "gics_right"]).alias("gics")])
        .unique(["gvkey", "date"])
        .sort(["gvkey", "date"])
    )
    gjoin.sink_parquet(paths.interim_dir / "comp_hgics.parquet")


def comp_sic_naics(paths: DataPaths):
    """
    Description:
        Combine and reconcile Compustat SIC/NAICS from US and Global datasets into a
        continuous daily series per gvkey, resolving duplicates and filling daily gaps.

    Steps:
        1) Load NA and GL tables; drop a known problematic row; outer-join on (gvkey,datadate).
        2) Coalesce ids/dates/codes; order to prefer the lowest non-null SIC, then non-null
           NAICS on SIC ties; select distinct per (gvkey,date).
        3) Convert to daily spans by joining to next datadate; expand date ranges [datadate,end_date).
        4) Handle single-date rows; project to {gvkey,date,sic,naics}; deduplicate, sort.
        5) Write comp_other.parquet.

    Output:
        Parquet comp_other.parquet with daily SIC/NAICS per gvkey.
    """
    na = (paths.interim_dir / "raw_data_dfs" / "sic_naics_na.parquet").as_posix()
    gl = (paths.interim_dir / "raw_data_dfs" / "sic_naics_gl.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        comp5 = con.sql(f"""
                WITH comp2 AS (
                SELECT *
                FROM read_parquet('{na}')
                WHERE NOT (
                    gvkey   = '175650'
                    AND datadate = DATE '2005-12-31'
                    AND naics IS NULL
                )
                ),

                comp4 AS (
                SELECT
                    a.gvkey    AS gvkeya,
                    a.datadate AS datea,
                    a.sic      AS sica,
                    a.naics    AS naicsa,
                    b.gvkey    AS gvkeyb,
                    b.datadate AS dateb,
                    b.sic      AS sicb,
                    b.naics    AS naicsb
                FROM comp2 AS a
                FULL OUTER JOIN read_parquet('{gl}') AS b
                ON a.gvkey    = b.gvkey
                AND a.datadate = b.datadate
                ),

                t AS (
                SELECT
                    LPAD(COALESCE(gvkeya, gvkeyb), 6, '0') AS gvkey,
                    COALESCE(datea, dateb)            AS date,
                    COALESCE(sica, sicb)              AS sic,
                    COALESCE(naicsa, naicsb)          AS naics
                FROM comp4
                ORDER BY
                    gvkey,
                    date,
                    sic DESC
                )
                SELECT DISTINCT ON (gvkey, date)
                    t.gvkey,
                    t.date as datadate,
                    t.sic,
                    t.naics
                FROM t
                ORDER BY
                t.gvkey,
                t.date,
                t.sic,
                t.naics NULLS LAST
        """).pl()
    comp = (
        comp5.lazy()
        .sort(["gvkey", "datadate"])
        .with_columns(end_date=col("datadate").shift(-1).over("gvkey"))
        .with_columns(
            end_date=pl.when(col("end_date").is_null())
            .then(col("datadate"))
            .otherwise(col("end_date"))
        )
        # A gvkey's last record has end_date == datadate, so its left-closed range is empty;
        # explode() drops empty lists under Polars 2, so that record gets its date directly.
        .with_columns(
            date=pl.when(col("datadate") == col("end_date"))
            .then(pl.concat_list("datadate"))
            .otherwise(pl.date_ranges("datadate", "end_date", closed="left"))
        )
        .explode("date")
        .select(["gvkey", "date", "sic", "naics"])
        .unique(["gvkey", "date"])
        .sort(["gvkey", "date"])
    )
    comp.sink_parquet(paths.interim_dir / "comp_other.parquet")


@measure_time
def comp_industry(paths: DataPaths):
    """
    Description:
        Merge daily GICS and SIC/NAICS into a single daily Compustat industry file with a
        continuous daily date axis; days between observations carry null industry codes.

    Steps:
        1) Run comp_sic_naics() and hgics_join(); scan both panels lazily.
        2) Full-outer-join on (gvkey,date); compute aux_date = next date − 1 day to detect gaps.
        3) Emit interior gap days [date+1, aux_date] with null codes (only the gap-start day
           carries values, matching the historical SQL gap-fill behaviour).
        4) Concatenate joined rows with gap rows; sort; sink comp_ind.parquet.

    Output:
        Parquet comp_ind.parquet with {gvkey,date,gics,sic,naics} daily.
    """
    comp_sic_naics(paths)
    hgics_join(paths)
    comp_gics = pl.scan_parquet(paths.interim_dir / "comp_hgics.parquet")
    comp_other = pl.scan_parquet(paths.interim_dir / "comp_other.parquet")
    joined = (
        comp_gics.join(comp_other, on=["gvkey", "date"], how="full", coalesce=True)
        # Null dates (from GICS records with null indfrom) were silently dropped by the
        # historical SQL: both `WHERE date <> aux_date` and `WHERE date = aux_date`
        # evaluate to NULL for them, excluding the rows from every output branch.
        .filter(pl.col("date").is_not_null())
        .sort(["gvkey", "date"])
        .with_columns(
            aux_date=pl.coalesce(
                pl.col("date").shift(-1).over("gvkey") - pl.duration(days=1),
                pl.col("date"),
            )
        )
    )
    schema = joined.collect_schema()
    # Interior days of each gap get null industry codes: the historical SQL left-joined
    # gap_dates on the exact date, so only the gap-start day (already present in the
    # joined panel) carried values.
    gap_rows = (
        joined.filter(pl.col("date") != pl.col("aux_date"))
        .select(
            "gvkey",
            pl.date_ranges(pl.col("date") + pl.duration(days=1), "aux_date").alias("date"),
            *[pl.lit(None, dtype=schema[c]).alias(c) for c in ["gics", "sic", "naics"]],
        )
        .explode("date")
    )
    out = pl.concat([joined.select(["gvkey", "date", "gics", "sic", "naics"]), gap_rows]).sort(
        ["gvkey", "date"]
    )
    out.sink_parquet(paths.interim_dir / "comp_ind.parquet")


def _parse_siccodes_file(filename: str, label: str) -> pl.DataFrame:
    """Parse a single Fama-French Siccodes text file into a SIC→category DataFrame.

    Each file contains numbered industry categories with SIC code ranges.
    Returns a DataFrame with columns ``sic`` (Int64) and *label* (Int32).
    """
    header_re = re.compile(r"^\s*(\d+)\s+\S+.*$")
    range_re = re.compile(r"^\s*(\d{4})-(\d{4})(?:\b.*)?$")

    result: dict[int, list[int]] = {}
    current_category: int | None = None

    with open(filename, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.rstrip()

            header_match = header_re.match(line)
            if header_match:
                current_category = int(header_match.group(1))
                result[current_category] = []
                continue

            range_match = range_re.match(line)
            if range_match and current_category is not None:
                start = int(range_match.group(1))
                end = int(range_match.group(2))
                result[current_category].extend(range(start, end + 1))

    rows = [{label: ff, "sic": sic_list} for ff, sic_list in result.items()]

    return (
        pl.DataFrame(
            rows,
            schema={"sic": pl.List(pl.Int64), label: pl.Int32},
            orient="row",
        )
        .sort(label)
        .explode("sic")
        .drop_nulls()
    )


@measure_time
def ff_ind_class(paths: DataPaths, data_path: str) -> None:
    """
    Description:
        Assign Fama-French 49 industry classification based on SIC codes.

    Steps:
        1) Parse data/raw/Siccodes49.txt to build a SIC→FF49 mapping.
           Only SIC codes explicitly listed receive non-null values.
        2) Left-join the input data on 'sic' to attach the ff49 column.
        3) Write __msf_world3.parquet.

    Output:
        Parquet __msf_world3.parquet with added ff49 column (Int32).
    """
    # The parser can handle other Fama-French classifications
    # (e.g., Siccodes5.txt through Siccodes48.txt).
    from .paths import get_siccodes_path

    mapping = _parse_siccodes_file(str(get_siccodes_path()), label="ff49").lazy()
    data = pl.scan_parquet(data_path)
    data.join(mapping, on="sic", how="left").collect().write_parquet(
        paths.interim_dir / "__msf_world3.parquet"
    )


@measure_time
def nyse_size_cutoffs(paths: DataPaths, data_path):
    """
    Description:
        Compute NYSE market equity cutoffs (1%,20%,50%,80%) by month.

    Steps:
        1) Load parquet lazily, filter to NYSE common stocks.
        2) Group by eom, count obs.
        3) Apply QUANTILE_DISC for cutoffs.
        4) Collect and save.

    Output:
        'nyse_cutoffs.parquet' with [eom, n, nyse_p1, nyse_p20, nyse_p50, nyse_p80].
    """
    nyse_sf = pl.scan_parquet(data_path).sql("""
            SELECT
                eom,
                COUNT(*)                    AS n,
                QUANTILE_DISC(me, 0.01)     AS nyse_p1,
                QUANTILE_DISC(me, 0.20)     AS nyse_p20,
                QUANTILE_DISC(me, 0.50)     AS nyse_p50,
                QUANTILE_DISC(me, 0.80)     AS nyse_p80
            FROM self
            WHERE  crsp_nyse   = 1
                AND obs_main   = 1
                AND exch_main  = 1
                AND primary_sec= 1
                AND common     = 1
                AND me IS NOT NULL
            GROUP BY eom
            ORDER BY eom
            """)
    nyse_sf.sink_parquet(paths.interim_dir / "nyse_cutoffs.parquet")


@measure_time
def classify_stocks_size_groups(paths: DataPaths):
    """
    Description:
        Join world MSF with NYSE size cutoffs and classify stocks into size buckets.

    Steps:
        1) Read 'nyse_cutoffs.parquet' and '__msf_world3.parquet' lazily.
        2) Left-join on eom; compute size_grp via ME vs NYSE p1/p20/p50/p80 (fallback to 'mega' if cutoffs missing).
        3) Drop cutoff columns; collect and save.

    Output:
        Writes 'world_msf.parquet' with size_grp per row.
    """
    nyse_cutoffs = pl.scan_parquet(paths.interim_dir / "nyse_cutoffs.parquet")
    __msf_world = pl.scan_parquet(paths.interim_dir / "__msf_world3.parquet")
    world_msf = (
        __msf_world.join(nyse_cutoffs, how="left", on="eom")
        .with_columns(
            size_grp=pl.when(col("me").is_null())
            .then(None)
            .when(col("nyse_p80").is_null())
            .then(pl.lit("mega"))  # This is just to match SAS excactly
            .when(col("me") >= col("nyse_p80"))
            .then(pl.lit("mega"))
            .when(col("me") >= col("nyse_p50"))
            .then(pl.lit("large"))
            .when(col("me") >= col("nyse_p20"))
            .then(pl.lit("small"))
            .when(col("me") >= col("nyse_p1"))
            .then(pl.lit("micro"))
            .otherwise(pl.lit("nano"))
        )
        .drop([i for i in nyse_cutoffs.collect_schema().names() if i not in ["eom"]])
    )
    world_msf.collect().write_parquet(paths.interim_dir / "world_msf.parquet")


@measure_time
def return_cutoffs(paths: DataPaths, freq, crsp_only):
    """
    Description:
        Compute return percentile cutoffs by period (monthly or daily), optionally CRSP-only.

    Steps:
        1) Select group vars and output path from freq; scan 'world_{freq}sf.parquet'.
        2) Optional CRSP filter; require common/main/primary, exclude ZWE, non-null ret_exc.
        3) Group by eom and aggregate counts + percentiles for ret, ret_local, ret_exc.
        4) Sort, collect, save.

    Output:
        Writes 'return_cutoffs.parquet' (monthly) or 'return_cutoffs_daily.parquet' (daily).
    """
    group_vars = "eom"
    res_path = (
        paths.interim_dir / "return_cutoffs.parquet"
        if freq == "m"
        else paths.interim_dir / "return_cutoffs_daily.parquet"
    )
    data = pl.scan_parquet(paths.interim_dir / f"world_{freq}sf.parquet").filter(
        (col("common") == 1)
        & (col("obs_main") == 1)
        & (col("exch_main") == 1)
        & (col("primary_sec") == 1)
        & (col("excntry") != "ZWE")
        & (col("ret_exc").is_not_null())
        & ((col("source_crsp") == 1) if crsp_only == 1 else pl.lit(True))
    )
    data = data.sql(f"""
            SELECT
                {group_vars},
                COUNT(ret)                                AS n,

                -- ret percentiles
                QUANTILE_DISC(ret,        0.001)          AS ret_0_1,
                QUANTILE_DISC(ret,        0.01)           AS ret_1,
                QUANTILE_DISC(ret,        0.99)           AS ret_99,
                QUANTILE_DISC(ret,        0.999)          AS ret_99_9,

                -- ret_local percentiles
                QUANTILE_DISC(ret_local,  0.001)          AS ret_local_0_1,
                QUANTILE_DISC(ret_local,  0.01)           AS ret_local_1,
                QUANTILE_DISC(ret_local,  0.99)           AS ret_local_99,
                QUANTILE_DISC(ret_local,  0.999)          AS ret_local_99_9,

                -- ret_exc percentiles
                QUANTILE_DISC(ret_exc,    0.001)          AS ret_exc_0_1,
                QUANTILE_DISC(ret_exc,    0.01)           AS ret_exc_1,
                QUANTILE_DISC(ret_exc,    0.99)           AS ret_exc_99,
                QUANTILE_DISC(ret_exc,    0.999)          AS ret_exc_99_9

            FROM self
            GROUP BY {group_vars}
            ORDER BY {group_vars}
            """)
    if freq == "d":
        data = data.with_columns(
            year=pl.col("eom").dt.year(),
            month=pl.col("eom").dt.month(),
        )
    data.sink_parquet(res_path)


@measure_time
def add_ret_exc_wins(
    paths: DataPaths, freq: str, lower: float = 0.001, upper: float = 0.999
) -> None:
    """
    Description:
        Add a winsorized excess return column (ret_exc_wins) to the world security file.
        Compustat returns (source_crsp == 0) are clipped to the [lower, upper] percentiles
        of ret_exc using precomputed cutoffs from return_cutoffs{,_daily}.parquet.
        CRSP returns are left unchanged.

    Steps:
        1) Validate lower/upper and map them to precomputed cutoff column names.
        2) Read world_{freq}sf.parquet; drop ret_exc_wins if already present (idempotency).
        3) Left-join precomputed cutoffs from return_cutoffs{,_daily}.parquet on eom (monthly)
           or year/month (daily), keeping the file's row order.
        4) Build ret_exc_wins via pl.when: clip Compustat rows to [lower_col, upper_col],
           leave CRSP rows and nulls unchanged.
        5) Sink to a temporary file, then replace the original with it.

    Output:
        Overwrites 'world_{freq}sf.parquet' with ret_exc_wins added.
    """
    if not (0 <= lower < upper <= 1):
        raise ValueError(
            f"Percentile bounds must satisfy 0 <= lower < upper <= 1, got {lower=}, {upper=}"
        )

    percentile_to_column = {
        0.001: "ret_exc_0_1",
        0.01: "ret_exc_1",
        0.99: "ret_exc_99",
        0.999: "ret_exc_99_9",
    }
    if lower not in percentile_to_column or upper not in percentile_to_column:
        raise ValueError(
            f"lower/upper must be one of {sorted(percentile_to_column)} "
            f"(matching precomputed cutoffs in return_cutoffs.parquet); "
            f"got {lower=}, {upper=}"
        )
    lower_col = percentile_to_column[lower]
    upper_col = percentile_to_column[upper]

    data_path = paths.interim_dir / f"world_{freq}sf.parquet"
    cutoffs_path = (
        paths.interim_dir / "return_cutoffs.parquet"
        if freq == "m"
        else paths.interim_dir / "return_cutoffs_daily.parquet"
    )
    group_vars = ["eom"] if freq == "m" else ["year", "month"]

    data = pl.scan_parquet(data_path)
    if "ret_exc_wins" in data.collect_schema().names():
        data = data.drop("ret_exc_wins")

    if freq == "d":
        data = data.with_columns(
            year=pl.col("date").dt.year(),
            month=pl.col("date").dt.month(),
        )

    cutoffs = pl.scan_parquet(cutoffs_path).select([*group_vars, lower_col, upper_col])

    drop_cols = [lower_col, upper_col]
    if freq == "d":
        drop_cols += ["year", "month"]

    result = (
        data.join(cutoffs, on=group_vars, how="left", maintain_order="left")
        .with_columns(
            ret_exc_wins=pl.when((pl.col("source_crsp") == 0) & pl.col("ret_exc").is_not_null())
            .then(pl.col("ret_exc").clip(pl.col(lower_col), pl.col(upper_col)))
            .otherwise(pl.col("ret_exc"))
        )
        .drop(drop_cols)
    )
    tmp_path = data_path.with_name(f"{data_path.stem}_tmp.parquet")
    result.sink_parquet(tmp_path)
    tmp_path.replace(data_path)


def load_mkt_returns_params(freq):
    """
    Description:
        Provide parameter defaults (column names, lags, groups, columns) by frequency.

    Steps:
        1) Set dt column, max lag, path suffix, group vars based on freq ('d' vs other).
        2) Return common-stocks column list.

    Output:
        Tuple: (dt_col, max_date_lag, path_aux, group_vars, comm_stocks_cols).
    """
    dt_col = "date" if freq == "d" else "eom"
    max_date_lag = 14 if freq == "d" else 1
    path_aux = "_daily" if freq == "d" else ""
    group_vars = ["eom"]
    comm_stocks_cols = [
        "source_crsp",
        "id",
        "date",
        "eom",
        "excntry",
        "obs_main",
        "exch_main",
        "primary_sec",
        "common",
        "ret_lag_dif",
        "me",
        "dolvol",
        "ret",
        "ret_local",
        "ret_exc",
    ]
    return dt_col, max_date_lag, path_aux, group_vars, comm_stocks_cols


def add_cutoffs_and_winsorize(df, wins_data_path, group_vars, dt_col):
    """
    Description:
        Attach precomputed return cutoffs and winsorize ret, ret_local, ret_exc.

    Steps:
        1) Read winsor cutoff parquet; select group vars + needed thresholds.
        2) Left-join cutoffs on group vars (eom).
        3) Winsorize high (99.9) then low (0.1) for each return series.

    Output:
        Polars LazyFrame/DataFrame with winsorized returns and cutoff columns joined.
    """
    wins_data = pl.scan_parquet(wins_data_path)

    on_clause = " AND ".join([f"a.{k} = b.{k}" for k in group_vars])

    ctx = pl.SQLContext()
    ctx.register("df", df)
    ctx.register("wins_data", wins_data)

    result = ctx.execute(f"""
    SELECT
        a.*
        REPLACE(
            CASE WHEN a.source_crsp = 0 AND a.ret IS NOT NULL
                 THEN GREATEST(b.ret_0_1, LEAST(a.ret, b.ret_99_9))
                 ELSE a.ret
            END AS ret,

            CASE WHEN a.source_crsp = 0 AND a.ret_local IS NOT NULL
                 THEN GREATEST(b.ret_local_0_1, LEAST(a.ret_local, b.ret_local_99_9))
                 ELSE a.ret_local
            END AS ret_local,

            CASE WHEN a.source_crsp = 0 AND a.ret_exc IS NOT NULL
                 THEN GREATEST(b.ret_exc_0_1, LEAST(a.ret_exc, b.ret_exc_99_9))
                 ELSE a.ret_exc
            END AS ret_exc
        )
    FROM df AS a
    LEFT JOIN wins_data AS b
        ON {on_clause}
    """)
    return result


def sas_sum_agg(name):
    """
    Description:
        SAS-like SUM aggregate that returns NULL when no rows; else sum(col).

    Steps:
        1) Check count(col) > 0.
        2) If true, return sum(col); else NULL.

    Output:
        Polars expression yielding SUM(col) or NULL.
    """
    return pl.when(pl.col(name).count() > 0).then(pl.sum(name)).otherwise(None)


def apply_stock_filter_and_compute_indexes(df, dt_col, max_date_lag):
    """
    Description:
        Filter to eligible common stocks and compute value/eq-weighted market returns by country/date.

    Steps:
        1) Filter on main/exchange/primary/common, date-lag ≤ max_date_lag, me_lag1 & ret_local non-null.
        2) Create aux = ret*me_lag1 variants.
        3) Group by [excntry, dt_col] and aggregate counts, sums, VW/EW returns.

    Output:
        LazyFrame/DataFrame aggregated at country-date with VW/EW returns and counts.
    """
    c1 = (
        (col("obs_main") == 1)
        & (col("exch_main") == 1)
        & (col("primary_sec") == 1)
        & (col("common") == 1)
        & (col("ret_lag_dif") <= max_date_lag)
        & (col("me_lag1").is_not_null())
        & (col("ret_local").is_not_null())
    )
    df = (
        df.filter(c1)
        .with_columns(
            aux1=col("ret_local") * col("me_lag1"),
            aux2=col("ret") * col("me_lag1"),
            aux3=col("ret_exc") * col("me_lag1"),
            aux4=col("ret_exc") * col("me_cap_lag1"),
        )
        .group_by(["excntry", dt_col])
        .agg(
            stocks=pl.len(),
            me_lag1=sas_sum_agg("me_lag1"),
            dolvol_lag1=sas_sum_agg("dolvol_lag1"),
            mkt_vw_lcl=sas_sum_agg("aux1") / sas_sum_agg("me_lag1"),
            mkt_ew_lcl=pl.mean("ret_local"),
            mkt_vw=sas_sum_agg("aux2") / sas_sum_agg("me_lag1"),
            mkt_ew=pl.mean("ret"),
            mkt_vw_exc=sas_sum_agg("aux3") / sas_sum_agg("me_lag1"),
            mkt_ew_exc=pl.mean("ret_exc"),
            mkt_vw_cap_exc=sas_sum_agg("aux4") / sas_sum_agg("me_cap_lag1"),
        )
    )
    return df


def drop_non_trading_days(df, n_col, dt_col, over_vars, thresh_fraction):
    """
    Description:
        Remove thin-trading days by country-month (or given window) based on stock coverage.

    Steps:
        1) Derive eom from dt_col; compute max_stocks over over_vars.
        2) Keep rows where n_col / max_stocks ≥ thresh_fraction.
        3) Drop helper columns.

    Output:
        Frame filtered to sufficiently traded dates.
    """
    added_eom = "eom" not in df.collect_schema().names()
    if added_eom:
        df = df.with_columns(eom=pl.col(dt_col).dt.month_end())
    df = (
        df.with_columns(max_stocks=pl.max(n_col).over(over_vars))
        .filter((col(n_col) / col("max_stocks")) >= thresh_fraction)
        .drop(["max_stocks"] + (["eom"] if added_eom else []))
    )
    return df


@measure_time
def market_returns(paths: DataPaths, data_path, freq, wins_comp, wins_data_path, nyse_cutoffs_path):
    """
    Description:
        Build country-level market returns (daily or monthly), optional winsorization, and save to disk.

    Steps:
        1) Load params from freq; scan data; keep common-stock fields; sort by [id, dt].
        2) Add lags me_lag1, dolvol_lag1 per id.
        3) If wins_comp, join cutoffs and winsorize returns.
        4) Join NYSE P80 cutoffs and compute me_cap_lag1.
        5) Apply stock filters & compute VW/EW country returns (including capped VW).
        6) If daily, drop low-coverage trading days.
        7) Sort and write to ``paths.interim_dir / f"market_returns{path_aux}.parquet"``
           (``path_aux`` is ``""`` for monthly and ``"_daily"`` for daily).

    Output:
        Parquet file of country × date market returns.
    """
    dt_col, max_date_lag, path_aux, group_vars, comm_stocks_cols = load_mkt_returns_params(freq)
    __common_stocks = (
        pl.scan_parquet(data_path)
        .select(comm_stocks_cols)
        .unique()
        .sort(["id", dt_col])
        .with_columns(
            me_lag1=col("me").shift(1).over("id"),
            dolvol_lag1=col("dolvol").shift(1).over("id"),
        )
    )
    if wins_comp == 1:
        __common_stocks = add_cutoffs_and_winsorize(
            __common_stocks, wins_data_path, group_vars, dt_col
        )
    nyse = pl.scan_parquet(nyse_cutoffs_path).select(["eom", "nyse_p80"])
    __common_stocks = __common_stocks.join(nyse, on="eom", how="left").with_columns(
        me_cap_lag1=pl.min_horizontal(col("me_lag1"), col("nyse_p80"))
    )
    __common_stocks = apply_stock_filter_and_compute_indexes(__common_stocks, dt_col, max_date_lag)
    if freq == "d":
        __common_stocks = drop_non_trading_days(
            __common_stocks, "stocks", dt_col, ["excntry", "eom"], 0.25
        )
    __common_stocks.sort(["excntry", dt_col]).collect().write_parquet(
        paths.interim_dir / f"market_returns{path_aux}.parquet"
    )


def prefer_global(
    global_rows: pl.LazyFrame, na_rows: pl.LazyFrame, keys: list[str]
) -> pl.LazyFrame:
    """
    Description:
        Stack Compustat Global and North America rows, keeping the Global row where both
        report the same key.

    Steps:
        1) Drop NA rows whose key also appears in the Global rows (null key values match).
        2) Stack the Global rows and the remaining NA rows.

    Output:
        LazyFrame of all Global rows plus the NA rows for keys that Global does not report.
        Duplicates within one source are kept.
    """
    na_only = na_rows.join(global_rows, on=keys, how="anti", nulls_equal=True)
    return pl.concat([global_rows, na_only], how="diagonal_relaxed")


def quarterize(df: pl.LazyFrame, var_list: list[str]) -> pl.LazyFrame:
    """
    Description:
        Convert quarterly Compustat year-to-date values to quarterly flows.

    Steps:
        1) Set aside rows without a fiscal quarter (fqtr missing). Compustat keeps these from a firm's
           old fiscal calendar after it changes its fiscal year-end. One is kept as a transition
           quarter when it is the only row on its datadate and its fiscal year (gvkey, fyr, fyearq)
           has no rows with a fiscal quarter; the others are dropped.
        2) Keep one row per [gvkey,fyr,fyearq,fqtr]: the earliest datadate.
        3) var_q is the year-to-date value in Q1 and the change from the previous fiscal quarter
           when that quarter is present in the same fiscal year; otherwise missing.
        4) Add the transition quarters with missing flows: a year-to-date value without a fiscal
           quarter has no previous quarter to difference against.

    Output:
        Quarterly panel with flow variables var_q for each input in var_list, sorted by
        [gvkey,fyr,fyearq,fqtr,datadate] and unique on [gvkey,fyr,fyearq,fqtr] apart from the
        transition quarters.
    """
    fy = ["gvkey", "fyr", "fyearq"]
    transition = (
        col("fqtr").is_null()
        & (pl.len().over("gvkey", "datadate") == 1)
        & col("fqtr").is_null().all().over(fy)
    )
    regular = (
        df.filter(col("fqtr").is_not_null())
        .sort([*fy, "fqtr", "datadate"])
        .unique([*fy, "fqtr"], keep="first", maintain_order=True)
        .with_columns(
            pl.when(col("fqtr") == 1)
            .then(col(var).cast(pl.Float64))
            .when(col("fqtr").shift(1).over(fy) == col("fqtr") - 1)
            .then(col(var).cast(pl.Float64).diff().over(fy))
            .alias(f"{var}_q")
            for var in var_list
        )
    )
    transition_rows = df.filter(transition).with_columns(
        fl_none().alias(f"{var}_q") for var in var_list
    )
    return pl.concat([regular, transition_rows]).sort([*fy, "fqtr", "datadate"])


def one_row_per_date(df: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        Keep one quarterly row per (gvkey, datadate). Two rows share a date when a firm changes its
        fiscal year-end and both its old and new fiscal calendars report the same quarter. The row of
        the established calendar, whose current run of reports started first, is kept: it is the
        series the firm was reporting on, which usually carries the four-quarter sums, and the choice
        uses only dates up to the one being decided.

    Steps:
        1) Per (gvkey, fyr), split the dates into runs that break at a gap of more than
           CALENDAR_RUN_MAX_GAP_DAYS, so semiannual reporting or one missing quarter (181-184 days)
           doesn't end a run, and find where each row's run started.
        2) Per (gvkey, datadate), keep the row whose run started first, then the highest fyr, then the
           Global row, then the last raw row (n).

    Output:
        LazyFrame unique on (gvkey, datadate).
    """
    new_run = (pl.col("datadate").diff().dt.total_days() > CALENDAR_RUN_MAX_GAP_DAYS).fill_null(
        True
    )
    return (
        df.sort(["gvkey", "fyr", "datadate"])
        .with_columns(run=new_run.cum_sum().over("gvkey", "fyr"))
        .with_columns(run_start=pl.col("datadate").min().over("gvkey", "fyr", "run"))
        .sort(
            ["gvkey", "datadate", "run_start", "fyr", pl.col("source") == "GLOBAL", "n"],
            descending=[False, False, True, False, False, False],
        )
        .unique(["gvkey", "datadate"], keep="last")
        .drop("run", "run_start")
    )


def ttm(var):
    """
    Description:
        4-quarter trailing total (TTM) as sum of current and previous 3 lags.

    Steps:
        1) Compute var + lag1 + lag2 + lag3.

    Output:
        Polars expression for TTM of var.
    """
    return col(var) + col(var).shift(1) + col(var).shift(2) + col(var).shift(3)


def cumulate_4q(df: pl.LazyFrame, var_list: list[str]) -> pl.LazyFrame:
    """
    Description:
        Create 4-quarter cumulative (TTM) level variables and enforce continuity checks.
        Assumes df is unique on (gvkey, fyr, fyearq, fqtr) and sorted by those columns, so the
        three rows before a row are the firm's preceding fiscal quarters whenever they exist.
        The transition quarters kept by quarterize (fqtr missing) get no sum: their fiscal year
        has no other rows, so they never sit inside a run of four consecutive quarters.

    Steps:
        1) For each *q in var_list, name the TTM variable by stripping the trailing 'q'.
        2) Keep ttm(*q) only if the four rows share gvkey/fyr/currency, their fqtr values sum
           to 10, and they are consecutive fiscal quarters (4*fyearq + fqtr rises by 3 over the
           three rows). The rise of 3 implies the fqtr sum, which is kept to match SAS.
        3) Otherwise null, except at fqtr == 4, which takes the year-to-date value (*y).
        4) Drop the *q and *y inputs.

    Output:
        Frame with validated 4Q cumulative variables for each input (e.g., sales, oibdp).
    """
    qidx = 4 * pl.col("fyearq") + pl.col("fqtr")
    consecutive = (
        (pl.col("gvkey") == pl.col("gvkey").shift(3))
        & (pl.col("fyr") == pl.col("fyr").shift(3))
        & (pl.col("curcdq") == pl.col("curcdq").shift(3))
        & (ttm("fqtr") == 10)
        & (qidx - qidx.shift(3) == 3)
    )
    return df.with_columns(
        [
            pl.coalesce(
                pl.when(consecutive).then(ttm(var)),
                pl.when(pl.col("fqtr") == 4).then(pl.col(f"{var[:-1]}y")),
            ).alias(var[:-1])
            for var in var_list
        ]
    ).drop(var_list + [f"{var[:-1]}y" for var in var_list])


def load_raw_fund_table_and_filter(filename, start_date, source_str, mode):
    """
    Description:
        Load Compustat FUND[A/Q] parquet and filter by format, population, consolidation, and start date.

    Steps:
        1) Choose filters by mode: mode=1 → INDL/FS + HIST_STD + popsrc=I; else INDL + STD + popsrc=D.
        2) Scan parquet, add row index, apply filters (consol='C', datadate ≥ start_date).
        3) Tag rows with source string.

    Output:
        LazyFrame of filtered accounting rows with 'source'.
    """
    c1 = (col("indfmt").is_in(["INDL", "FS"])) if mode == 1 else (col("indfmt") == "INDL")
    datafmt_val = "HIST_STD" if mode == 1 else "STD"
    popsrc_val = "I" if mode == 1 else "D"
    df = (
        pl.scan_parquet(filename)
        .with_row_index("n")
        .filter(
            c1
            & (col("datafmt") == datafmt_val)
            & (col("popsrc") == popsrc_val)
            & (col("consol") == "C")
            & (col("datadate") >= start_date)
        )
        .with_columns(source=pl.lit(source_str))
    )
    return df


def apply_indfmt_filter(df: pl.LazyFrame, keys: list[str]) -> pl.LazyFrame:
    """
    Description:
        Keep one report format per key: the INDL rows if the key has any, else all its rows (FS).
        Quarterly data are keyed by (gvkey, datadate, fyr), so the format is chosen within each
        fiscal calendar and only one_row_per_date picks between calendars. The annual frame has
        no fyr column and is keyed by (gvkey, datadate).

    Steps:
        1) Keep rows with indfmt == 'INDL', and every row of a key without an INDL row.
        2) Drop indfmt.

    Output:
        Frame with one format per key.
    """
    is_indl = pl.col("indfmt") == "INDL"
    return df.filter(is_indl | ~is_indl.any().over(keys)).drop("indfmt")


def add_csho_gr1(df: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        Add csho_gr1 and csho_c_gr1, the one-year growth in split-adjusted shares outstanding,
        within one source's annual reports. csho_gr1 adjusts with Compustat's ajex (csho_adj),
        csho_c_gr1 with adjex_c (csho_c_adj), the factor Stambaugh and Yuan (2017) use; Global
        has no adjex_c, so there csho_c_adj is csho_adj. NA and Global count shares in different
        units for some firms (ADR units vs home-market shares), so the growth is taken before
        prefer_global combines the two sources. Assumes one report per (gvkey, datadate) in df:
        the read filters fix the rest of Compustat's key, and Global keeps one format per date.

    Steps:
        1) Sort by [gvkey, datadate]; the previous report is used only if its fyear is exactly
           one lower.
        2) csho_gr1 = csho_adj / previous csho_adj - 1 when both are positive; csho_c_gr1 the
           same from csho_c_adj.
        3) Drop the inputs csho_adj, csho_c_adj and fyear.

    Output:
        df with csho_gr1 and csho_c_gr1 in place of csho_adj, csho_c_adj and fyear.
    """
    consecutive = pl.col("fyear").diff().over("gvkey") == 1
    shares = {"csho_gr1": "csho_adj", "csho_c_gr1": "csho_c_adj"}
    return (
        df.sort(["gvkey", "datadate"])
        .with_columns(
            pl.when(consecutive).then(pl.col(adj).shift(1).over("gvkey")).alias(f"{adj}_lag")
            for adj in shares.values()
        )
        .with_columns(
            (safe_div(adj, f"{adj}_lag", name, 8) - 1).alias(name) for name, adj in shares.items()
        )
        .drop(["fyear", *shares.values(), *(f"{adj}_lag" for adj in shares.values())])
    )


def add_fx_and_convert_vars(df, fx_df, vars, freq):
    """
    Description:
        Join FX rates and convert selected variables to USD; normalize currency code.
        Rows without an FX rate on their datadate (null currency code, or a currency with no
        rate on that date) are dropped: kept, they would have null USD values and replace
        the firm's previous valid report.

    Steps:
        1) Pick currency column by freq: annual→curcd, quarterly→curcdq.
        2) Inner-join FX on [datadate, currency], keeping row order; keep original cols + 'fx'.
        3) Multiply listed vars by fx; set currency column to 'USD'; drop fx.

    Output:
        Frame with the rows that have an FX rate, specified vars converted to USD and
        currency code set to USD.
    """
    if freq == "annual":
        fx_var = "curcd"
    else:
        fx_var = "curcdq"
    aux = (
        df.join(
            fx_df,
            left_on=["datadate", fx_var],
            right_on=["datadate", "curcdd"],
            how="inner",
            maintain_order="left",
        )
        .select(df.collect_schema().names() + ["fx"])
        .with_columns(
            [(col(var) * col("fx")).alias(var) for var in vars] + [pl.lit("USD").alias(fx_var)]
        )
        .drop("fx")
    )
    return aux


def load_mkt_equity_data(filename, alias=True):
    """
    Description:
        Load market equity by gvkey–eom and optionally alias the column name.

    Steps:
        1) Scan parquet; require gvkey, primary/common/main flags, me_company non-null.
        2) Select [gvkey, eom, me_company → (me_fiscal|me_company)].
        3) Group [gvkey, eom] and take max(me).

    Output:
        LazyFrame with one ME value per (gvkey, eom).
    """
    col_name = "me_fiscal" if alias else "me_company"
    df = (
        pl.scan_parquet(filename)
        .filter(
            (col("gvkey").is_not_null())
            & (col("primary_sec") == 1)
            & (col("me_company").is_not_null())
            & (col("common") == 1)
            & (col("obs_main") == 1)
        )
        .select(["gvkey", "eom", col("me_company").alias(col_name)])
        .group_by(["gvkey", "eom"])
        .agg(col(col_name).max())
    )
    return df


@measure_time
def standardized_accounting_data(
    paths: DataPaths, coverage, convert_to_usd, me_data_path, include_helpers_vars, start_date
):
    """
    Description:
        Build standardized annual/quarterly accounting panels (NA, Global, or World), optionally USD-converted; attach ME; write Parquet.

    Steps:
        1) Inspect FUNDQ schemas; define target income/CF/BS/other vars; collect quarterly suffix vars (…q/…y).
        2) Load & filter raw GLOBAL and/or NA (annual/quarterly) via helper; add computed fields (e.g., ni, niq, ppegtq); drop vars as needed; apply INDFMT resolver;
           add annual csho_gr1 and csho_c_gr1 (add_csho_gr1), which need the same source's
           previous report.
        3) If world: concat NA+GLOBAL; where both report the same firm-period (annual: gvkey, datadate;
           quarterly: gvkey, fyr, fyearq, fqtr), keep the GLOBAL row.
        4) If convert_to_usd: join FX and convert listed vars (annual & quarterly).
        5) Load ME and join to annual/quarterly panels.
        6) Quarterly: drop rows without fqtr, except transition quarters at a fiscal year-end change, and quarterize …y → …y_q, coalesce to …q; create ni_qtr/nix_qtr/sale_qtr/ocf_qtr; cumulate 4Q flows with continuity checks; normalize currency codes; de-dupe to one row per (gvkey, datadate), keeping the established fiscal calendar. Add the annual-only items (e.g., emp, csho_gr1) as nulls. Keep the announcement date rdq (null in Global, which has none).
        7) Annual: add empty quarterly helpers (ni_qtr, nix_qtr, ..., rdq); join ME; sort.
        8) Optionally add helper variables.
        9) Unique by (gvkey, datadate), drop row index, sort, and write 'acc_std_ann.parquet' and 'acc_std_qtr.parquet'.

    Output:
        Two Parquet files: 'acc_std_ann.parquet' (annual) and 'acc_std_qtr.parquet' (quarterly) standardized accounting data.
        Minority interest is carried as mib, mibt and mibn: since 2009 Compustat reports the
        redeemable (mib) and non-redeemable (mibn) parts separately, with mibt their total.
    """
    g_fundq_cols = (
        pl.scan_parquet(paths.raw_tables_dir / "comp_g_fundq.parquet").collect_schema().names()
    )
    fundq_cols = (
        pl.scan_parquet(paths.raw_tables_dir / "comp_fundq.parquet").collect_schema().names()
    )
    # Compustat Accounting Vars to Extract
    avars_inc = [
        "sale",
        "revt",
        "gp",
        "ebitda",
        "oibdp",
        "ebit",
        "oiadp",
        "pi",
        "ib",
        "ni",
        "mii",
        "cogs",
        "xsga",
        "xopr",
        "xrd",
        "xad",
        "xlr",
        "dp",
        "xi",
        "do",
        "xido",
        "xint",
        "spi",
        "nopi",
        "txt",
        "dvt",
    ]
    avars_cf = [
        "oancf",
        "ibc",
        "dpc",
        "xidoc",
        "capx",
        "wcapt",  # Operating
        "fincf",
        "fiao",
        "txbcof",
        "ltdch",
        "dltis",
        "dltr",
        "dlcch",
        "purtshr",
        "prstkc",
        "sstk",
        "dv",
        "dvc",
    ]  # Financing
    avars_bs = [
        "at",
        "act",
        "aco",
        "che",
        "invt",
        "rect",
        "ivao",
        "ivst",
        "ppent",
        "ppegt",
        "intan",
        "ao",
        "gdwl",
        "re",  # Assets
        "lt",
        "lct",
        "dltt",
        "dlc",
        "txditc",
        "txdb",
        "itcb",
        "txp",
        "ap",
        "lco",
        "lo",
        "seq",
        "ceq",
        "pstkrv",
        "pstkl",
        "pstk",
        "mib",
        "mibt",
        "mibn",
        "icapt",
    ]  # Liabilities
    # Variables in avars_other are not measured in currency units, and only available in annual data
    avars_other = ["emp"]
    avars = avars_inc + avars_cf + avars_bs
    # finding which variables of interest are available in the quarterly data
    combined_columns = g_fundq_cols + fundq_cols
    # Sorted: a set's iteration order changes between Python processes, and with it the column
    # order of acc_std_qtr.
    qvars_q = sorted(
        {
            aux_var
            for aux_var in combined_columns
            if aux_var[:-1].lower() in avars and aux_var.endswith("q")
        }
    )  # different from above to get only unique values
    qvars_y = sorted(
        {
            aux_var
            for aux_var in combined_columns
            if aux_var[:-1].lower() in avars and aux_var.endswith("y")
        }
    )
    qvars = qvars_q + qvars_y
    if coverage in ["global", "world"]:
        # Annual global data:
        vars_not_in_query = ["gp", "pstkrv", "pstkl", "itcb", "xad", "txbcof", "ni"]
        query_vars = [var for var in (avars + avars_other) if var not in vars_not_in_query]
        g_funda = load_raw_fund_table_and_filter(
            paths.raw_tables_dir / "comp_g_funda.parquet", start_date, "GLOBAL", 1
        )
        __gfunda = (
            g_funda.with_columns(
                ni=(col("ib") + pl.coalesce("xi", 0) + pl.coalesce("do", 0)).cast(pl.Float64),
                csho_adj=(pl.col("cshoi") * pl.col("ajexi")).cast(pl.Float64),
            )
            .with_columns(csho_c_adj=col("csho_adj"))
            .select(
                ["gvkey", "datadate", "n", "indfmt", "curcd", "source", "ni", "fyear"]
                + ["csho_adj", "csho_c_adj"]
                + [fl_none().alias(i) for i in ["gp", "pstkrv", "pstkl", "itcb", "xad", "txbcof"]]
                + query_vars
            )
            .pipe(apply_indfmt_filter, ["gvkey", "datadate"])
            .pipe(add_csho_gr1)
        )
        # Quarterly global data:
        vars_not_in_query = [
            "icaptq",
            "niy",
            "txditcq",
            "txpq",
            "xidoq",
            "xidoy",
            "xrdq",
            "xrdy",
            "txbcofy",
            "niq",
            "ppegtq",
            "doq",
            "doy",
        ]
        query_vars = [var for var in qvars if var not in vars_not_in_query]
        g_fundq = load_raw_fund_table_and_filter(
            paths.raw_tables_dir / "comp_g_fundq.parquet", start_date, "GLOBAL", 1
        )
        __gfundq = (
            g_fundq.with_columns(
                niq=(col("ibq") + pl.coalesce("xiq", 0.0)).cast(pl.Float64),
                ppegtq=(col("ppentq") + col("dpactq")).cast(pl.Float64),
            )
            .select(
                [
                    "gvkey",
                    "datadate",
                    "n",
                    "indfmt",
                    "fyr",
                    "fyearq",
                    "fqtr",
                    "curcdq",
                    "source",
                    "niq",
                    "ppegtq",
                    pl.lit(None, dtype=pl.Date).alias("rdq"),
                ]
                + [
                    fl_none().alias(i)
                    for i in [
                        "icaptq",
                        "niy",
                        "txditcq",
                        "txpq",
                        "xidoq",
                        "xidoy",
                        "xrdq",
                        "xrdy",
                        "txbcofy",
                    ]
                ]
                + query_vars
            )
            .pipe(apply_indfmt_filter, ["gvkey", "datadate", "fyr"])
        )
    if coverage in ["na", "world"]:
        # Annual north american data:
        vars_not_in_query = ["wcapt", "ltdch", "purtshr"]
        query_vars = [var for var in (avars + avars_other) if var not in vars_not_in_query]
        funda = load_raw_fund_table_and_filter(
            paths.raw_tables_dir / "comp_funda.parquet", start_date, "NA", 2
        )
        __funda = (
            funda.with_columns(
                csho_adj=(pl.col("csho") * pl.col("ajex")).cast(pl.Float64),
                csho_c_adj=(pl.col("csho") * pl.col("adjex_c")).cast(pl.Float64),
            )
            .select(
                ["gvkey", "datadate", "n", "curcd", "source", "fyear", "csho_adj", "csho_c_adj"]
                + [fl_none().alias(i) for i in ["wcapt", "ltdch", "purtshr"]]
                + query_vars
            )
            .pipe(add_csho_gr1)
        )
        # Quarterly north american data:
        vars_not_in_query = [
            "dvtq",
            "gpq",
            "dvty",
            "gpy",
            "ltdchy",
            "purtshry",
            "wcapty",
        ]
        query_vars = [var for var in qvars if var not in vars_not_in_query]
        fundq = load_raw_fund_table_and_filter(
            paths.raw_tables_dir / "comp_fundq.parquet", start_date, "NA", 2
        )
        __fundq = fundq.select(
            ["gvkey", "datadate", "n", "fyr", "fyearq", "fqtr", "curcdq", "source", "rdq"]
            + [
                fl_none().alias(i)
                for i in ["dvtq", "gpq", "dvty", "gpy", "ltdchy", "purtshry", "wcapty"]
            ]
            + query_vars
        )
    if coverage == "world":
        __wfunda = prefer_global(__gfunda, __funda, ["gvkey", "datadate"])
        __wfundq = prefer_global(__gfundq, __fundq, ["gvkey", "fyr", "fyearq", "fqtr"])
    else:
        pass
    if coverage == "na":
        aname, qname = __funda, __fundq
    elif coverage == "global":
        # G_FUNDQ has no doq or doy; in world coverage, the NA rows bring them in prefer_global.
        aname = __gfunda
        qname = __gfundq.with_columns(fl_none().alias("doq"), fl_none().alias("doy"))
    else:
        aname, qname = __wfunda, __wfundq

    if convert_to_usd == 1:
        fx = compustat_fx(paths).lazy()
        __compa = add_fx_and_convert_vars(aname, fx, avars, "annual")
        __compq = add_fx_and_convert_vars(qname, fx, qvars, "quarterly")
    else:
        __compa, __compq = aname, qname

    __me_data = load_mkt_equity_data(me_data_path)

    yrl_vars = [
        "cogsq",
        "xsgaq",
        "xintq",
        "dpq",
        "txtq",
        "xrdq",
        "dvq",
        "spiq",
        "saleq",
        "revtq",
        "xoprq",
        "oibdpq",
        "oiadpq",
        "ibq",
        "niq",
        "xidoq",
        "nopiq",
        "miiq",
        "piq",
        "xiq",
        "xidocq",
        "capxq",
        "oancfq",
        "ibcq",
        "dpcq",
        "wcaptq",
        "prstkcq",
        "sstkq",
        "purtshrq",
        "dsq",
        "dltrq",
        "ltdchq",
        "dlcchq",
        "fincfq",
        "fiaoq",
        "txbcofq",
        "dvtq",
    ]
    bs_vars = [
        "seqq",
        "ceqq",
        "pstkq",
        "icaptq",
        "mibq",
        "mibtq",
        "mibnq",
        "gdwlq",
        "req",
        "atq",
        "actq",
        "invtq",
        "rectq",
        "ppegtq",
        "ppentq",
        "aoq",
        "acoq",
        "intanq",
        "cheq",
        "ivaoq",
        "ivstq",
        "ltq",
        "lctq",
        "dlttq",
        "dlcq",
        "txpq",
        "apq",
        "lcoq",
        "loq",
        "txditcq",
        "txdbq",
    ]
    __compq = __compq.with_columns(
        [
            col(var).cast(pl.Int64)
            for var in ["fyr", "fyearq", "fqtr"]
            if var in __compq.collect_schema().names()
        ]
    )

    __compq = (
        __compq.pipe(quarterize, var_list=qvars_y)
        .with_columns(
            [
                pl.coalesce([f"{var[:-1]}q", f"{var[:-1]}y_q"]).alias(f"{var[:-1]}q")
                for var in qvars_y
                if f"{var[:-1]}q" in __compq.collect_schema().names()
            ]
            + [
                col(f"{var[:-1]}y_q").alias(f"{var[:-1]}q")
                for var in qvars_y
                if f"{var[:-1]}q" not in __compq.collect_schema().names()
            ]
        )
        .drop([f"{var[:-1]}y_q" for var in qvars_y])
        .with_columns(
            ni_qtr=col("ibq"),
            nix_qtr=col("niq"),
            sale_qtr=col("saleq"),
            ocf_qtr=pl.coalesce(
                ["oancfq", (col("ibq") + col("dpq") - pl.coalesce([col("wcaptq"), 0]))]
            ),
            dsy=fl_none(),
            dsq=fl_none(),
        )
        .sort(["gvkey", "fyr", "fyearq", "fqtr", "n"])
        .pipe(cumulate_4q, var_list=yrl_vars)
        .rename(
            {
                **dict(zip(bs_vars, [aux[:-1] for aux in bs_vars], strict=True)),
                **{"curcdq": "curcd"},
            }
        )
        .pipe(one_row_per_date)
        .drop(["fyr", "fyearq", "fqtr"])
        .join(
            __me_data,
            how="left",
            left_on=["gvkey", "datadate"],
            right_on=["gvkey", "eom"],
        )
        .with_columns(
            [
                fl_none().alias(i)
                for i in [
                    "gp",
                    "dltis",
                    "do",
                    "dvc",
                    "ebit",
                    "ebitda",
                    "itcb",
                    "pstkl",
                    "pstkrv",
                    "xad",
                    "xlr",
                    "emp",
                    "csho_gr1",
                    "csho_c_gr1",
                ]
            ]
        )
        .sort(["gvkey", "curcd", "datadate", "source", "n"])
    )

    __compa = (
        __compa.with_columns(
            ni_qtr=fl_none(),
            nix_qtr=fl_none(),
            sale_qtr=fl_none(),
            ocf_qtr=fl_none(),
            rdq=pl.lit(None, dtype=pl.Date),
            fqtr=pl.lit(None).cast(pl.Int64),
            fyearq=pl.lit(None).cast(pl.Int64),
            fyr=pl.lit(None).cast(pl.Int64),
        )
        .join(
            __me_data,
            how="left",
            left_on=["gvkey", "datadate"],
            right_on=["gvkey", "eom"],
        )
        .sort(["gvkey", "curcd", "datadate", "source", "n"])
    )

    if include_helpers_vars == 1:
        __compq = add_helper_vars(paths, __compq)
        __compa = add_helper_vars(paths, __compa)

    # Annual data have no same-source (gvkey, datadate) duplicates; prefer_global would keep them
    # and this unique would pick one arbitrarily.
    __compa.unique(["gvkey", "datadate"]).drop("n").sort(
        ["gvkey", "datadate"]
    ).collect().write_parquet(paths.interim_dir / "acc_std_ann.parquet")
    __compq.unique(["gvkey", "datadate"]).drop("n").sort(
        ["gvkey", "datadate"]
    ).collect().write_parquet(paths.interim_dir / "acc_std_qtr.parquet")


def expand(data, id_vars, start_date, end_date, freq="day", new_date_name="date"):
    """
    Description:
        Expand each row into a daily/monthly date panel between start_date and end_date.

    Steps:
        1) Build pl.date_ranges with interval 1d or 1mo; explode to one row per date.
        2) If monthly, snap dates to month-end.
        3) Drop source date columns, de-dup on id_vars + date, sort.

    Output:
        Expanded frame with a 'date' (or custom) column at the chosen frequency.
    """
    freq_range = "1d" if (freq == "day") else "1mo"
    expanded_df = (
        data.with_columns(
            pl.date_ranges(start=start_date, end=end_date, interval=freq_range).alias(new_date_name)
        )
        .explode(new_date_name)
        .drop([start_date, end_date])
    )
    if freq == "month":
        expanded_df = expanded_df.with_columns(col(new_date_name).dt.month_end())
    expanded_df = expanded_df.unique(id_vars + [new_date_name]).sort(id_vars + [new_date_name])
    return expanded_df


def sum_sas(col1, col2):
    """
    Description:
        SAS-style sum: if either input exists, sum with 0-fill; else NULL.

    Steps:
        1) Check non-null flags for both inputs.
        2) Return coalesce(col1,0) + coalesce(col2,0) when any non-null; otherwise NULL.

    Output:
        Polars expression with nullable sum.
    """
    c1 = col(col1).is_not_null()
    c2 = col(col2).is_not_null()
    return (
        pl.when(c1 | c2)
        .then(pl.coalesce([col1, 0.0]) + pl.coalesce([col2, 0.0]))
        .otherwise(fl_none())
    )


def sub_sas(col1, col2):
    """
    Description:
        SAS-style subtraction: if either input exists, subtract with 0-fill; else NULL.

    Steps:
        1) Check non-null flags for both inputs.
        2) Return coalesce(col1,0) − coalesce(col2,0) when any non-null; otherwise NULL.

    Output:
        Polars expression with nullable difference.
    """
    c1 = col(col1).is_not_null()
    c2 = col(col2).is_not_null()
    return (
        pl.when(c1 | c2)
        .then(pl.coalesce([col1, 0.0]) - pl.coalesce([col2, 0.0]))
        .otherwise(fl_none())
    )


def add_helper_vars(paths: DataPaths, data):
    """
    Description:
        Generate monthly-complete accounting panels per (gvkey,curcd), join originals, and compute a rich set of helper *_x variables.

    Steps:
        1) Register data with DuckDB; build monthly grid from min/max datadate; left-join raw rows;
           deduplicate per date, keeping Global over NA, then the lowest row index n.
        2) Bring grid to Polars; sanitize key vars; construct building blocks (sale_x, debt_x, pstk_x, opex_x, etc.).
        3) Derive financial aggregates (seq_x, nwc_x, be_x/bev_x, ebitda_x/ebit_x/op_x/ope_x, oa_x/ol_x/noa_x, etc.).
           be_x adds txditc_x only for periods ending before BE_DEFERRED_TAX_END_YEAR.
           ope_x counts a missing xint as 0.
        4) Compute flows/changes (cowc_x, nncoa_x, oacc_x, tacc_x, netis_x, dbnetis_x) with 12-month diffs where available; guard with early-count rules.
        5) Finalize financing/cashflow measures (ocf_x, cop_x, fcf_x, fincf_x); drop helpers.

    Output:
        LazyFrame with monthly-complete panel and standardized helper variables (…_x) for downstream ratios/factors.
    """
    with _duckdb_connect(paths) as con:
        con.register("data", data.rename({"at": "at_var"}).collect())
        helpers2 = con.sql("""
        WITH comp_dates1 AS (
        SELECT
            gvkey,
            curcd,
            MIN(datadate) AS start_date,
            MAX(datadate) AS end_date
        FROM data
        GROUP BY gvkey, curcd
        ),

        comp_dates2 AS (
        SELECT
        c.gvkey,
        c.curcd,
        (gs.month_start
            + INTERVAL '1 month'
            - INTERVAL '1 day'
        )::DATE AS datadate
        FROM comp_dates1 AS c
        CROSS JOIN LATERAL
        generate_series(
            date_trunc('month', c.start_date),
            date_trunc('month', c.end_date),
            INTERVAL '1 month'
        ) AS gs(month_start)
        ),

        helpers1_base AS (
        SELECT
        a.gvkey,
        a.curcd,
        a.datadate,
        b.* EXCLUDE (gvkey, curcd, datadate),
        (b.gvkey IS NOT NULL)::INTEGER AS data_available
        FROM comp_dates2 AS a
        LEFT JOIN data AS b
        USING (gvkey, curcd, datadate)
        ),

        helpers1 AS (
        SELECT
        *
        FROM helpers1_base
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY gvkey, curcd, datadate
            ORDER BY datadate, source <> 'GLOBAL', n
            ) = 1
        )

        SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY gvkey, curcd
            ORDER BY datadate
        ) AS count
        FROM helpers1
        ORDER BY gvkey, curcd, datadate
        """).pl()

    c1 = (
        (col("dltis").is_null())
        & (col("dltr").is_null())
        & (col("ltdch").is_null())
        & (col("count") <= 12)
    )
    c2 = (col("dlcch").is_null()) & (col("count") <= 12)
    sort_vars = ["gvkey", "curcd", "datadate"]

    base = helpers2.rename({"at_var": "at"}).lazy()
    base = base.sort(sort_vars).with_columns(
        [
            pl.when(col(var) >= 0).then(col(var)).otherwise(fl_none()).alias(var)
            for var in ["at", "sale", "revt", "dv", "che"]
        ]
    )
    helpers = (
        base.with_columns(
            sale_x=pl.coalesce(["sale", "revt"]),
            debt_x=sum_sas("dltt", "dlc"),
            pstk_x=pl.coalesce(["pstkrv", "pstkl", "pstk"]),
            opex_x=pl.coalesce(["xopr", col("cogs") + col("xsga")]),
            eqis_x=col("sstk"),
            div_x=pl.coalesce(["dvt", "dv"]),
            eqbb_x=sum_sas("prstkc", "purtshr"),
            xido_x=pl.coalesce(["xido", (col("xi") + pl.coalesce(["do", 0.0]))]),
            ca_x=pl.coalesce(["act", col("rect") + col("invt") + col("che") + col("aco")]),
            cl_x=pl.coalesce([col("lct"), col("ap") + col("dlc") + col("txp") + col("lco")]),
            fna_x=pl.coalesce(["ivst", 0.0]) + pl.coalesce(["ivao", 0.0]),
            ppeinv_x=col("ppegt") + col("invt"),
            lnoa_x=col("ppent") + col("intan") + col("ao") - col("lo") + col("dp"),
            txditc_x=pl.coalesce(["txditc", sum_sas("txdb", "itcb")]),
        )
        .with_columns(
            gp_x=pl.coalesce(["gp", col("sale_x") - col("cogs")]),
            eqnetis_x=sub_sas("eqis_x", "eqbb_x"),
            eqpo_x=col("div_x") + col("eqbb_x"),
            seq_x=pl.coalesce(
                ["seq", col("ceq") + pl.coalesce(["pstk_x", 0]), col("at") - col("lt")]
            ),
            ncl_x=col("lt") - col("cl_x"),
            coa_x=col("ca_x") - col("che"),
            col_x=col("cl_x") - pl.coalesce(["dlc", 0.0]),
            ncol_x=col("lt") - col("cl_x") - col("dltt"),
            fnl_x=col("debt_x") + pl.coalesce(["pstk_x", 0.0]),
            nwc_x=col("ca_x") - col("cl_x"),
            caliq_x=pl.coalesce([col("ca_x") - col("invt"), col("che") + col("rect")]),
            netdebt_x=col("debt_x") - pl.coalesce([col("che"), pl.lit(0.0)]),
        )
        .with_columns(
            ebitda_x=pl.coalesce(
                [
                    "ebitda",
                    "oibdp",
                    col("sale_x") - col("opex_x"),
                    col("gp_x") - col("xsga"),
                ]
            ),
            eqnpo_x=col("div_x") - col("eqnetis_x"),
            at_x=pl.coalesce(
                [
                    "at",
                    col("seq_x")
                    + col("dltt")
                    + pl.coalesce(["lct", 0.0])
                    + pl.coalesce(["lo", 0.0])
                    + pl.coalesce(["txditc", 0.0]),
                ]
            ),
            cowc_x=col("coa_x") - col("col_x"),
            ol_x=col("col_x") + col("ncol_x"),
            nfna_x=col("fna_x") - col("fnl_x"),
            be_x=col("seq_x")
            + pl.when(col("datadate").dt.year() < BE_DEFERRED_TAX_END_YEAR)
            .then(pl.coalesce([col("txditc_x"), pl.lit(0.0)]))
            .otherwise(pl.lit(0.0))
            - pl.coalesce([col("pstk_x"), pl.lit(0)]),
            bev_x=pl.coalesce(
                [
                    col("icapt") + pl.coalesce(["dlc", 0.0]) - pl.coalesce(["che", 0.0]),
                    col("netdebt_x") + col("seq_x") + pl.coalesce(["mib", 0.0]),
                ]
            ),
        )
        .with_columns(
            ebit_x=pl.coalesce(["ebit", "oiadp", col("ebitda_x") - col("dp")]),
            op_x=col("ebitda_x") + pl.coalesce(["xrd", 0.0]),
            ope_x=col("ebitda_x") - pl.coalesce([col("xint"), 0.0]),
            nca_x=col("at_x") - col("ca_x"),
            ncoa_x=col("at_x") - col("ca_x") - pl.coalesce(["ivao", 0]),
            aliq_x=col("che")
            + 0.75 * col("coa_x")
            + 0.5 * (col("at_x") - col("ca_x") - pl.coalesce(["intan", 0.0])),
            be_x=pl.when(col("be_x") > 0).then("be_x").otherwise(fl_none()),
            bev_x=pl.when(col("bev_x") > 0).then("bev_x").otherwise(fl_none()),
        )
        .with_columns(
            pi_x=pl.coalesce(
                [
                    "pi",
                    (
                        col("ebit_x")
                        - col("xint")
                        + pl.coalesce(["spi", 0.0])
                        + pl.coalesce(["nopi", 0.0])
                    ),
                ]
            ),
            oa_x=col("coa_x") + col("ncoa_x"),
            nncoa_x=col("ncoa_x") - col("ncol_x"),
        )
        .with_columns(
            ni_x=pl.coalesce(
                [
                    "ib",
                    (col("ni") - col("xido_x")),
                    (col("pi_x") - col("txt") - pl.coalesce(["mii", 0.0])),
                ]
            ),
            noa_x=col("oa_x") - col("ol_x"),
        )
        .sort(sort_vars)
        .with_columns(
            # noa_x with long-term investments in operating assets (Hirshleifer et al. 2004);
            # Stambaugh-Yuan's ceq + pstk + mib + dlc + dltt - che when noa_x is missing
            noai_x=pl.when(col("ceq").is_not_null() & col("dlc").is_not_null()).then(
                pl.coalesce(
                    col("noa_x") + pl.coalesce(["ivao", 0.0]),
                    col("ceq")
                    + pl.coalesce(["pstk", 0.0])
                    + pl.coalesce(["mib", 0.0])
                    + col("dlc")
                    + col("dltt")
                    - col("che"),
                )
            ),
            nix_x=pl.coalesce(
                [
                    "ni",
                    (col("ni_x") + pl.coalesce(["xido_x", 0.0])),
                    col("ni_x") + col("xi") + col("do"),
                ]
            ),
            oacc_x=pl.when(col("count") > 12)
            .then(
                pl.coalesce(
                    [
                        col("ni_x") - col("oancf"),
                        col("cowc_x").diff(n=12) + col("nncoa_x").diff(n=12),
                    ]
                )
            )
            .otherwise(fl_none()),
            acc_x=pl.when(col("count") > 12)
            .then(col("cowc_x").diff(n=12) + col("txp").diff(n=12) - col("dp"))
            .otherwise(fl_none()),
            dltnetis_x=pl.when(c1)
            .then(fl_none())
            .otherwise(pl.coalesce([sub_sas("dltis", "dltr"), "ltdch", col("dltt").diff(n=12)])),
            dstnetis_x=pl.when(c2)
            .then(fl_none())
            .otherwise(pl.coalesce(["dlcch", col("dlc").diff(n=12)])),
        )
        .sort(sort_vars)
        .with_columns(
            fi_x=col("nix_x") + col("xint"),
            tacc_x=pl.when(col("count") > 12)
            .then(col("oacc_x") + col("nfna_x").diff(n=12))
            .otherwise(fl_none()),
            ocf_x=pl.coalesce(
                [
                    "oancf",
                    col("ni_x") - col("oacc_x"),
                    col("ni_x") + col("dp") - pl.coalesce(["wcapt", 0.0]),
                ]
            ),
            cop_x=col("ebitda_x") + pl.coalesce(["xrd", 0.0]) - col("oacc_x"),
            dbnetis_x=sum_sas("dstnetis_x", "dltnetis_x"),
        )
        .with_columns(
            netis_x=col("eqnetis_x") + col("dbnetis_x"),
            fcf_x=col("ocf_x") - col("capx"),
        )
        .with_columns(
            fincf_x=pl.coalesce(
                [
                    "fincf",
                    (
                        col("netis_x")
                        - col("dv")
                        + pl.coalesce(["fiao", 0.0])
                        + pl.coalesce(["txbcof", 0.0])
                    ),
                ]
            )
        )
        .drop("count")
    )
    return helpers


def var_growth(var_gr, horizon):
    """
    Description:
        Multi-period growth of var_gr over `horizon` months, guarding for coverage.

    Steps:
        1) Build name: strip '_x' → '{base}_gr{horizon/12}'.
        2) Compute (var / var.shift(horizon)) − 1.
        3) Keep only if var.shift(horizon) > 0 and count > horizon.

    Output:
        Polars expression aliasing the growth column.
    """
    name_gr = var_gr.replace("_x", "")
    name_gr = f"{name_gr}_gr{int(horizon / 12)}"
    name_gr_exp = (col(var_gr) / col(var_gr).shift(horizon)) - 1
    c1 = (col(var_gr).shift(horizon) > 0) & (col("count") > horizon)
    name_gr_col = pl.when(c1).then(name_gr_exp).otherwise(fl_none()).alias(name_gr)
    return name_gr_col


def chg_to_assets(var_gr, horizon):
    """
    Description:
        Change in var_gr over `horizon` months scaled by current assets.

    Steps:
        1) Name as '{base}_gr{horizon/12}a'.
        2) Compute var.diff(horizon) / at_x.
        3) Keep only if at_x > 0 and count > horizon.

    Output:
        Polars expression for asset-scaled change.
    """
    name_gr = var_gr.replace("_x", "")
    name_gr = f"{name_gr}_gr{int(horizon / 12)}a"
    # name_gr_exp = ((col(var_gr) - col(var_gr).shift(horizon))/col('at_x'))
    name_gr_exp = col(var_gr).diff(horizon) / col("at_x")
    c1 = (col("at_x") > 0) & (col("count") > horizon)
    name_gr_col = pl.when(c1).then(name_gr_exp).otherwise(fl_none()).alias(name_gr)
    return name_gr_col


def chg_to_lagassets(var_gr):
    """
    Description:
        12-month change in var_gr scaled by lagged assets.

    Steps:
        1) Name as '{base}_gr1a'.
        2) Compute (var − var.shift(12)) / at_x.shift(12).
        3) Keep only if at_x.shift(12) > 0 and count > 12.

    Output:
        Polars expression for change / lagged assets.
    """
    name_gr = var_gr.replace("_x", "")
    name_gr = f"{name_gr}_gr1a"
    name_gr_exp = (col(var_gr) - col(var_gr).shift(12)) / col("at_x").shift(12)
    c1 = (col("at_x").shift(12) > 0) & (col("count") > 12)
    return pl.when(c1).then(name_gr_exp).otherwise(fl_none()).alias(name_gr)


def chg_to_exp(var):
    """
    Description:
        Change relative to 12–24M trailing average of var.

    Steps:
        1) Name as '{base}_ce'.
        2) Denominator = mean(var.shift(12), var.shift(24)).
        3) Return var / denom − 1 when denom > 0 and count > 24.

    Output:
        Polars expression for change-to-expected metric.
    """
    new_name = var.replace("_x", "")
    new_name = f"{new_name}_ce"
    c1 = (col(var).shift(12) + col(var).shift(24)) > 0
    c2 = col("count") > 24
    num = col(var)
    den = (col(var).shift(12) + col(var).shift(24)) / 2
    return pl.when(c1 & c2).then(num / den - 1).otherwise(fl_none()).alias(new_name)


def chg_to_avgassets(var):
    """
    Description:
        12-month change in var scaled by average of current and lagged assets.

    Steps:
        1) Name as '{base}_gr1a'.
        2) Compute (var − var.shift(12)) / (at_x + at_x.shift(12)).
        3) Keep only if denominator > 0 and count > 12.

    Output:
        Polars expression for change / avg assets.
    """
    new_name = var.replace("_x", "")
    new_name = f"{new_name}_gr1a"
    c1 = (col("at_x") + col("at_x").shift(12)) > 0
    c2 = col("count") > 12
    num = col(var) - col(var).shift(12)
    den = col("at_x") + col("at_x").shift(12)
    return pl.when(c1 & c2).then(num / den).otherwise(fl_none()).alias(new_name)


def standardized_unexpected(df, var, qtrs, qtrs_min):
    """
    Description:
        Standardized unexpected change of var vs. rolling 3q×qtrs history.

    Steps:
        1) Compute __chg = var − var.shift(12) per (gvkey,curcd).
        2) Build aux list of past __chg at 3-month steps over 3*qtrs; get mean, std, n.
        3) Keep mean/std only if n > qtrs_min; shift mean/std by 3 months for forecasting.
        4) SU = (Δ12 − mean.shift(3)) / std.shift(3); require count > 12 + 3*qtrs.
        5) Drop helper columns.

    Output:
        DataFrame with '{base}_su' standardized surprise column.
    """

    name = var.replace("_x", "")
    name = f"{name}_su"
    c1 = col("__chg_n") > qtrs_min
    aux_std = (
        pl.when(col("__chg_std").shift(3) != 0).then(col("__chg_std").shift(3)).otherwise(fl_none())
    )
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns((col(var) - col(var).shift(12)).over(["gvkey", "curcd"]).alias("__chg"))
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            aux=pl.concat_list(
                [col("__chg").shift(i).over(["gvkey", "curcd"]) for i in range(0, (3 * qtrs), 3)]
            ).list.drop_nulls()
        )
        .with_columns(
            __chg_mean=col("aux").list.mean(),
            __chg_n=col("aux").list.len(),
            __chg_std=col("aux").list.eval(pl.element().std()),
        )
        .explode("__chg_std")
        .with_columns(
            __chg_mean=pl.when(c1).then(col("__chg_mean")).otherwise(fl_none()),
            __chg_std=pl.when(c1).then(col("__chg_std")).otherwise(fl_none()),
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            ((col(var) - col(var).shift(12) - col("__chg_mean").shift(3)) / aux_std)
            .over(["gvkey", "curcd"])
            .alias(name)
        )
        .with_columns(
            pl.when(col("count") > (12 + qtrs * 3)).then(col(name)).otherwise(fl_none()).alias(name)
        )
        .drop(["__chg", "__chg_mean", "__chg_std", "__chg_n", "aux"])
    )
    return df


def volq(df, name, var, qtrs, qtrs_min):
    """
    Description:
        Quarterly volatility of var over qtrs quarters (3*qtrs months).

    Steps:
        1) Build list of var shifted at 3-month steps for 3*qtrs window.
        2) Compute list std and length; keep if count > (qtrs−1)*3 and n ≥ qtrs_min.
        3) Drop helpers.

    Output:
        DataFrame with a '{name}' volatility column.
    """
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            aux=pl.concat_list(
                [col(var).shift(i).over(["gvkey", "curcd"]) for i in range(0, (3 * qtrs), 3)]
            ).list.drop_nulls()
        )
        .with_columns([col("aux").list.std().alias(name), col("aux").list.len().alias("__n")])
        .with_columns(
            pl.when((col("count") > ((qtrs - 1) * 3)) & (col("__n") >= qtrs_min))
            .then(col(name))
            .otherwise(fl_none())
            .alias(name)
        )
        .drop(["__n", "aux"])
    )
    return df


def vola(df, name, var, yrs, yrs_min):
    """
    Description:
        Annual volatility of var over yrs years (12*yrs months).

    Steps:
        1) Build list of var shifted at 12-month steps for 12*yrs window.
        2) Compute list std and length; keep if count > (yrs−1)*12 and n ≥ yrs_min.
        3) Drop helpers.

    Output:
        DataFrame with a '{name}' annualized volatility column.
    """
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            aux=pl.concat_list(
                [col(var).shift(i).over(["gvkey", "curcd"]) for i in range(0, (12 * yrs), 12)]
            ).list.drop_nulls()
        )
        .with_columns([col("aux").list.std().alias(name), col("aux").list.len().alias("__n")])
        .with_columns(
            pl.when((col("count") > ((yrs - 1) * 12)) & (col("__n") >= yrs_min))
            .then(col(name))
            .otherwise(fl_none())
            .alias(name)
        )
        .drop(["__n", "aux"])
    )
    return df


def earnings_variability(df, esm_h=5):
    """
    Description:
        Ratio of earnings volatility: std(ROA) / std(CROA) over esm_h years.

    Steps:
        1) Compute __roa = ni_x/at_x and __croa = ocf_x/at_x.
        2) Build annual lists over 12*esm_h months; get std and count for each.
        3) earnings_variability = __roa_std / __croa_std where counts ≥ esm_h and __croa_std>0.
        4) Drop helpers.

    Output:
        DataFrame with 'earnings_variability' column.
    """
    c1 = (
        (col("count") > (12 * esm_h))
        & (col("__croa_std") > 0)
        & (col("__roa_n") >= esm_h)
        & (col("__croa_n") >= esm_h)
    )
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            [
                safe_div("ni_x", "at_x", "__roa", 6),
                safe_div("ocf_x", "at_x", "__croa", 6),
            ]
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            aux1=pl.concat_list(
                [col("__roa").shift(i).over(["gvkey", "curcd"]) for i in range(0, (12 * esm_h), 12)]
            ).list.drop_nulls(),
            aux2=pl.concat_list(
                [
                    col("__croa").shift(i).over(["gvkey", "curcd"])
                    for i in range(0, (12 * esm_h), 12)
                ]
            ).list.drop_nulls(),
        )
        .with_columns(
            __roa_std=col("aux1").list.eval(pl.element().std()),
            __roa_n=col("aux1").list.len(),
            __croa_std=col("aux2").list.eval(pl.element().std()),
            __croa_n=col("aux2").list.len(),
        )
        .explode(["__roa_std", "__croa_std"])
        .with_columns(safe_div("__roa_std", "__croa_std", "earnings_variability"))
        .with_columns(
            earnings_variability=pl.when(c1).then(col("earnings_variability")).otherwise(fl_none())
        )
        .drop(
            [
                "__roa",
                "__croa",
                "__roa_n",
                "__croa_n",
                "__roa_std",
                "__croa_std",
                "aux1",
                "aux2",
            ]
        )
    )
    return df


def roe_and_g_exps(i, g_c, g_ar1, roe_c, roe_ar1):
    """
    Description:
        Helpers for AR(1) projections of growth (g) and ROE.

    Steps:
        1) Return expressions: __g{i} = g_c + g_ar1*__g{i-1}; __roe{i} = roe_c + roe_ar1*__roe{i-1}.

    Output:
        List of Polars expressions for next-step __g and __roe.
    """
    return [
        (g_c + g_ar1 * col(f"__g{i - 1}")).alias(f"__g{i}"),
        (roe_c + roe_ar1 * col(f"__roe{i - 1}")).alias(f"__roe{i}"),
    ]


def be_and_cd_exps(i):
    """
    Description:
        Helpers to roll forward book equity and compute cash dividends per period.

    Steps:
        1) __be{i} = __be{i-1} * (1 + __g{i})
        2) __cd{i} = __be{i-1} * (__roe{i} − __g{i})

    Output:
        List of Polars expressions for next-step __be and __cd.
    """

    return [
        (col(f"__be{i - 1}") * (1 + col(f"__g{i}"))).alias(f"__be{i}"),
        (col(f"__be{i - 1}") * (col(f"__roe{i}") - col(f"__g{i}"))).alias(f"__cd{i}"),
    ]


def equity_duration_cd(
    df, horizon=10, r=0.12, roe_mean=0.12, roe_ar1=0.57, g_mean=0.06, g_ar1=0.24
):
    """
    Description:
        Cash-dividend-based equity duration over a finite horizon with AR(1) ROE/g.

    Steps:
        1) Initialize __roe0 = ni_x / be_x.shift(12), __g0 = sale growth, __be0 = be_x (guard with counts>12).
        2) For t=1..horizon: project __g{t}, __roe{t}; update __be{t}, __cd{t}.
        3) Compute ed_cd   = Σ CD_t / (1+r)^t and ed_cd_w = Σ t*CD_t / (1+r)^t.
        4) Flag ed_err if any projected __be_t < 0; set ed_constant = horizon + (1+r)/r.
        5) Drop projection helper columns.

    Output:
        Columns: ed_cd, ed_cd_w, ed_constant, ed_err (and existing data).
    """

    c1 = (col("count") > 12) & (col("be_x").shift(12) > 1)
    c2 = (col("count") > 12) & (col("sale_x").shift(12) > 1)
    roe_c = roe_mean * (1 - roe_ar1)
    g_c = g_mean * (1 - g_ar1)
    roe0_exp = pl.when(c1).then(col("ni_x") / col("be_x").shift(12)).otherwise(fl_none())
    g0_exp = pl.when(c2).then(col("sale_x") / col("sale_x").shift(12) - 1).otherwise(fl_none())
    be0_exp = col("be_x")
    df = df.sort(["gvkey", "curcd", "datadate"]).with_columns(
        __roe0=roe0_exp, __g0=g0_exp, __be0=be0_exp
    )
    for t in range(1, horizon + 1):
        df = df.with_columns(roe_and_g_exps(t, g_c, g_ar1, roe_c, roe_ar1))
    for t in range(1, horizon + 1):
        df = df.with_columns(be_and_cd_exps(t))

    ed_cd_w_exp = sum(t * col(f"__cd{t}") / ((1 + r) ** t) for t in range(1, horizon + 1))
    ed_cd_exp = sum(col(f"__cd{t}") / ((1 + r) ** t) for t in range(1, horizon + 1))
    c_aux = pl.any_horizontal([col(f"__be{t}") < 0 for t in range(1, horizon + 1)])
    ed_err_exp = pl.when(c_aux).then(pl.lit(1.0)).otherwise(pl.lit(0.0))
    # c_aux = pl.any_horizontal(pl.col(r"^__be\d+$") < 0) Much cooler but not safe in case there are any other __be columns from before
    df = df.with_columns(
        ed_constant=(pl.lit(horizon) + ((1 + r) / r)),
        ed_cd_w=ed_cd_w_exp,
        ed_cd=ed_cd_exp,
        ed_err=ed_err_exp,
    )

    cols_to_drop = [
        y
        for x in [[f"__roe{i}", f"__g{i}", f"__be{i}", f"__cd{i}"] for i in range(0, horizon + 1)]
        for y in x
    ]
    cols_to_drop.remove("__cd0")
    df = df.drop(cols_to_drop)
    return df


def pitroski_f(df, name="f_score"):
    """
    Description:
        Compute Pitroski F-score from profitability, leverage/liquidity, and operating efficiency.

    Steps:
        1) Profitability: ROA, ΔROA, CFO>0, Accruals (CFO−ROA).
        2) Leverage/Liquidity: Δleverage (↓), Δcurrent ratio (↑), no equity issuance.
        3) Efficiency: Δgross margin (↑), Δasset turnover (↑).
        4) Score each condition as 1/0 with data-availability guards; sum to name.

    Output:
        DataFrame with '{name}' integer score and helpers removed.
    """

    c1 = col("count") > 12
    c2 = col("at_x").shift(12) > 0
    c3 = col("at_x") > 0
    c4 = col("cl_x") > 0
    c5 = col("cl_x").shift(12) > 0
    c6 = col("sale_x") > 0
    c7 = col("sale_x").shift(12) > 0
    c8 = col("count") > 24
    c9 = col("at_x").shift(24) > 0
    col_exp = (pl.coalesce([col("__f_eqis"), 0]) == 0).cast(pl.Int32) + (col("__f_lev") < 0).cast(
        pl.Int32
    )
    for var_name in [
        "__f_roa",
        "__f_croa",
        "__f_droa",
        "__f_acc",
        "__f_liq",
        "__f_gm",
        "__f_aturn",
    ]:
        col_exp += (col(var_name) > 0).cast(pl.Int32)
    df = (
        df.sort(["gvkey", "curcd"])
        .with_columns(
            __f_roa=pl.when(c1 & c2).then(col("ni_x") / col("at_x").shift(12)).otherwise(fl_none()),
            __f_croa=pl.when(c1 & c2)
            .then(col("ocf_x") / col("at_x").shift(12))
            .otherwise(fl_none()),
        )
        .sort(["gvkey", "curcd"])
        .with_columns(
            __f_droa=pl.when(c1)
            .then(col("__f_roa") - col("__f_roa").shift(12))
            .otherwise(fl_none()),
            __f_acc=col("__f_croa") - col("__f_roa"),
            __f_lev=pl.when(c1 & c2 & c3)
            .then(col("dltt") / col("at_x") - (col("dltt") / col("at_x")).shift(12))
            .otherwise(fl_none()),
            __f_liq=pl.when(c1 & c4 & c5)
            .then(col("ca_x") / col("cl_x") - (col("ca_x") / col("cl_x")).shift(12))
            .otherwise(fl_none()),
            __f_eqis=col("eqis_x"),
            __f_gm=pl.when(c1 & c6 & c7)
            .then(col("gp_x") / col("sale_x") - (col("gp_x") / col("sale_x")).shift(12))
            .otherwise(fl_none()),
            __f_aturn=pl.when(c2 & c8 & c9)
            .then(
                (col("sale_x") / col("at_x").shift(12))
                - (col("sale_x").shift(12) / col("at_x").shift(24))
            )
            .otherwise(fl_none()),
        )
        .with_columns(col_exp.alias(name))
        .drop(
            [
                "__f_roa",
                "__f_croa",
                "__f_droa",
                "__f_acc",
                "__f_lev",
                "__f_liq",
                "__f_eqis",
                "__f_gm",
                "__f_aturn",
            ]
        )
    )
    return df


def ohlson_o(df, name="o_score"):
    """
    Description:
        Ohlson (1980) Model 1 O-score, with total liabilities in leverage and pretax income
        as funds from operations, as in Ohlson (1980) and Dichev (1998); size is not deflated.

    Steps:
        1) Build features: lev=lt/at_x, roe=nix_x/at_x, cacl=cl_x/ca_x, lat=log(at_x),
        wc=(ca_x−cl_x)/at_x, ffo=pi_x/lt, neg_eq=1[lt>at_x], neg_earn=1[both nix_x<0], nich=(Δnix)/( |nix|+|nix₋₁| ).
        2) Apply linear index: −1.32 −0.407*lat +6.03*lev −1.43*wc +0.076*cacl −1.72*neg_eq −2.37*roe −1.83*ffo +0.285*neg_earn −0.521*nich.

    Output:
        DataFrame with '{name}' continuous score.
    """

    c1 = (col("count") > 12) & (col("nix_x").is_not_null()) & (col("nix_x").shift(12).is_not_null())
    c2 = (col("count") > 12) & (col("nix_x").abs() + col("nix_x").shift(12).abs() != 0)
    exp_aux1 = ((col("nix_x") < 0) & (col("nix_x").shift(12) < 0)).cast(pl.Float64)
    exp_aux2 = (col("nix_x") - col("nix_x").shift(12)) / (
        col("nix_x").abs() + col("nix_x").shift(12).abs()
    )
    col1 = (pl.when(c1).then(exp_aux1).otherwise(fl_none())).alias("__o_neg_earn")
    col2 = (pl.when(c2).then(exp_aux2).otherwise(fl_none())).alias("__o_nich")
    col3 = safe_div("lt", "at_x", "__o_lev", 3)
    col4 = safe_div("nix_x", "at_x", "__o_roe", 3)
    col5 = safe_div("cl_x", "ca_x", "__o_cacl", 3)
    col6 = (pl.when(col("at_x") > 0).then(col("at_x").log()).otherwise(fl_none())).alias("__o_lat")
    col7 = (
        pl.when(col("at_x") > 0)
        .then((col("ca_x") - col("cl_x")) / col("at_x"))
        .otherwise(fl_none())
    ).alias("__o_wc")
    col8 = (pl.when(col("lt") > 0).then(col("pi_x") / col("lt")).otherwise(fl_none())).alias(
        "__o_ffo"
    )
    col9 = (
        pl.when((col("lt").is_not_null()) & (col("at_x").is_not_null()))
        .then((col("lt") > col("at_x")).cast(pl.Int32))
        .otherwise(fl_none())
    ).alias("__o_neg_eq")
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns([col1, col2, col3, col4, col5, col6, col7, col8, col9])
        .with_columns(
            (
                -1.32
                - 0.407 * col("__o_lat")
                + 6.03 * col("__o_lev")
                - 1.43 * col("__o_wc")
                + 0.076 * col("__o_cacl")
                - 1.72 * col("__o_neg_eq")
                - 2.37 * col("__o_roe")
                - 1.83 * col("__o_ffo")
                + 0.285 * col("__o_neg_earn")
                - 0.521 * col("__o_nich")
            ).alias(name)
        )
    )
    return df


def altman_z(df, name="z_score"):
    """
    Description:
        Altman Z-score combining five standardized components.

    Steps:
        1) Compute components: WC/TA, RE/TA, EBITDA/TA, ME/LT, Sales/TA.
        2) Z = 1.2*WC/TA + 1.4*RE/TA + 3.3*EBITDA/TA + 0.6*ME/LT + 1.0*Sales/TA.
        3) Drop helper columns.

    Output:
        DataFrame with '{name}' Z-score.
    """

    df = (
        df.with_columns(
            [
                pl.when(col("at_x") > 0)
                .then((col("ca_x") - col("cl_x")) / col("at_x"))
                .otherwise(fl_none())
                .alias("__z_wc"),
                safe_div("re", "at_x", "__z_re", 3),
                safe_div("ebitda_x", "at_x", "__z_eb", 3),
                safe_div("me_fiscal", "lt", "__z_me", 3),
                safe_div("sale_x", "at_x", "__z_sa", 3),
            ]
        )
        .with_columns(
            (
                1.2 * col("__z_wc")
                + 1.4 * col("__z_re")
                + 3.3 * col("__z_eb")
                + 0.6 * col("__z_me")
                + 1.0 * col("__z_sa")
            ).alias(name)
        )
        .drop(["__z_wc", "__z_re", "__z_eb", "__z_sa", "__z_me"])
    )
    return df


def intrinsic_value(df, name="intrinsic_value", r=0.12):
    """
    Description:
        One-step intrinsic value via payout-adjusted ROE and residual-income terms.

    Steps:
        1) __iv_po = div_x / nix_x if nix_x>0 else div_x / (at_x*0.06) if at_x≠0.
        2) __iv_roe = nix_x / avg(be_x, be_x_lag12) when count>12 and be>0.
        3) __iv_be1 = (1 + (1−__iv_po)*__iv_roe) * be_x.
        4) name = be_x + ((__iv_roe−r)/(1+r))*be_x + ((__iv_roe−r)/((1+r)*r))*__iv_be1; clip to >0.

    Output:
        DataFrame with '{name}' intrinsic value and helpers removed.
    """

    c1 = col("count") > 12
    c2 = col("be_x") + col("be_x").shift(12) > 0
    iv_po_exp = (
        pl.when(col("nix_x") > 0)
        .then(col("div_x") / col("nix_x"))
        .when(col("at_x") != 0)
        .then(col("div_x") / (col("at_x") * 0.06))
        .otherwise(fl_none())
    ).alias("__iv_po")
    iv_roe_exp = (
        pl.when(c1 & c2)
        .then(col("nix_x") / ((col("be_x") + col("be_x").shift(12)) / 2))
        .otherwise(fl_none())
    ).alias("__iv_roe")
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns([iv_roe_exp, iv_po_exp])
        .with_columns(__iv_be1=((1 + (1 - col("__iv_po")) * col("__iv_roe")) * col("be_x")))
        .with_columns(
            (
                col("be_x")
                + (((col("__iv_roe") - r) / (1 + r)) * col("be_x"))
                + (((col("__iv_roe") - r) / ((1 + r) * r)) * col("__iv_be1"))
            ).alias(name)
        )
        .with_columns(pl.when(col(name) > 0).then(col(name)).otherwise(fl_none()).alias(name))
        .drop(["__iv_po", "__iv_roe", "__iv_be1"])
    )
    return df


def kz_index(df, name="kz_index"):
    """
    Description:
        Kaplan–Zingales (KZ) index from five firm variables.

    Steps:
        1) Build: __kz_cf=(ni_x+dp)/ppent_lag; __kz_dv=div_x/ppent_lag; __kz_cs=che/ppent_lag (need count>12, ppent_lag>0).
        2) __kz_q=(at_x+me_fiscal−be_x)/at_x (need at_x>0).
        3) __kz_db=debt_x/(debt_x+seq_x) (den≠0).
        4) KZ = −1.002*cf + 0.283*q + 3.139*db − 39.368*dv − 1.315*cs.

    Output:
        DataFrame with '{name}' continuous KZ score.
    """
    c1 = (col("count") > 12) & (col("ppent").shift(12) > 0)
    c2 = col("at_x") > 0
    c3 = (col("debt_x") + col("seq_x")) != 0
    col1 = (
        pl.when(c1).then((col("ni_x") + col("dp")) / col("ppent").shift(12)).otherwise(fl_none())
    ).alias("__kz_cf")
    col2 = (pl.when(c1).then(col("div_x") / col("ppent").shift(12)).otherwise(fl_none())).alias(
        "__kz_dv"
    )
    col3 = (pl.when(c1).then(col("che") / col("ppent").shift(12)).otherwise(fl_none())).alias(
        "__kz_cs"
    )
    col4 = (
        pl.when(c2)
        .then((col("at_x") + col("me_fiscal") - col("be_x")) / col("at_x"))
        .otherwise(fl_none())
    ).alias("__kz_q")
    col5 = (
        pl.when(c3).then(col("debt_x") / (col("debt_x") + col("seq_x"))).otherwise(fl_none())
    ).alias("__kz_db")
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns([col1, col2, col3, col4, col5])
        .with_columns(
            (
                -1.002 * col("__kz_cf")
                + 0.283 * col("__kz_q")
                + 3.139 * col("__kz_db")
                - 39.368 * col("__kz_dv")
                - 1.315 * col("__kz_cs")
            ).alias(name)
        )
    )
    return df


# Make this be able to take a list of variables and horizons to only sort once for the whole list rather than once per variable.
def chg_var1_to_var2(df, name, var1, var2, horizon):
    """
    Description:
        Horizon change in the ratio var1/var2, guarded for coverage and den≤0.

    Steps:
        1) __x = var1/var2 when var2>0 else NULL.
        2) Sort; compute Δhorizon(__x) when count>horizon.
        3) Drop helper.

    Output:
        DataFrame with '{name}' change over the specified horizon.
    """
    df = (
        df.with_columns(__x=pl.when(col(var2) <= 0).then(None).otherwise(col(var1) / col(var2)))
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            pl.when(col("count") <= horizon)
            .then(None)
            .otherwise(col("__x").diff(horizon))
            .alias(name)
        )
        .drop("__x")
    )
    return df


def compute_earnings_persistence(paths: DataPaths, data_path, __n, __min) -> pl.DataFrame:
    """
    Description:
        Earnings persistence: AR(1) of NI/AT (annual steps) with rolling cohorts.

    Steps:
        1) Read gvkey,curcd,datadate,ni_x,at_x in place; create __ni_at=ni_x/at_x (at_x>0).
        2) Keep obs with __ni_at and its 12-month lag; build calendar cohorts by month for N years.
        3) For each (gvkey,curcd,calc_date,grp) with ≥ __min obs, run OLS __ni_at on lag.
        4) Aggregate to slope (ni_ar1) and residual std (ni_ivol). ni_ar1 is null when
           the lagged NI/AT does not vary in the window (regr_slope returns NaN). The
           regressions and the std read their rows in datadate order: unordered, the float
           sums follow DuckDB's thread scheduling and the low bits change between runs. The
           order is total only if datadate is unique per (gvkey, curcd), which holds for
           acc_std_ann/acc_std_qtr (deduplicated on gvkey, datadate). Both ni_ar1 and
           ni_ivol are null when the std of lagged NI/AT in the window is at or below
           NI_AT_MIN_STD, and ni_ar1 also when the slope is NaN (a NaN input).

    Output:
        DataFrame with [gvkey, curcd, datadate, ni_ar1, ni_ivol].
    """

    months = 12 * __n
    data = Path(data_path).as_posix()
    with _duckdb_connect(paths) as con:
        result = con.sql(f"""
    WITH raw_table AS (
      SELECT gvkey, curcd, datadate, ni_x, at_x
      FROM read_parquet('{data}')
    ),
    base AS (
      SELECT
        gvkey,
        curcd,
        datadate,
        CASE WHEN at_x > 0 THEN ni_x / at_x END AS __ni_at,
        ROW_NUMBER() OVER (PARTITION BY gvkey, curcd ORDER BY datadate) AS rn
      FROM raw_table
    ),
    base_data AS (
    SELECT
      gvkey,
      curcd,
      datadate,
      __ni_at,
      CASE WHEN rn > 12
           THEN LAG(__ni_at, 12) OVER (PARTITION BY gvkey, curcd ORDER BY datadate)
      END AS __ni_at_l1
    FROM base
    QUALIFY __ni_at IS NOT NULL AND __ni_at_l1 IS NOT NULL
    ORDER BY gvkey, curcd, datadate
    ),

    dates_apply AS (
    SELECT
      datadate,
      (ROW_NUMBER() OVER (ORDER BY datadate) % {months}) AS grp
    FROM (SELECT DISTINCT datadate FROM base_data)
    ),

    calc_dates AS (
    SELECT
      a.datadate,
      b.datadate AS calc_date,
      b.grp      AS calc_grp
    FROM dates_apply a
    JOIN dates_apply b
      ON a.datadate > make_date(EXTRACT(YEAR FROM b.datadate) - {__n}, 12, 31)
     AND a.datadate <= b.datadate
     AND EXTRACT(MONTH FROM a.datadate) = EXTRACT(MONTH FROM b.datadate)
    ),

    calc_data AS (
    SELECT
      a.*,
      c.calc_date,
      c.calc_grp
    FROM base_data a
    JOIN calc_dates c
      ON a.datadate = c.datadate
    QUALIFY COUNT(*) OVER (
      PARTITION BY a.gvkey, a.curcd, c.calc_date
    ) >= {__min}
    ORDER BY a.gvkey, c.calc_date
    ),

    fit AS (
      SELECT
        gvkey,
        curcd,
        calc_grp,
        calc_date,
        datadate,
        __ni_at,
        __ni_at_l1,
        regr_slope(__ni_at, __ni_at_l1 ORDER BY datadate) OVER (
          PARTITION BY gvkey, curcd, calc_grp, calc_date
        ) AS slope,
        regr_intercept(__ni_at, __ni_at_l1 ORDER BY datadate) OVER (
          PARTITION BY gvkey, curcd, calc_grp, calc_date
        ) AS intercept,
        stddev_samp(__ni_at_l1 ORDER BY datadate) OVER (
          PARTITION BY gvkey, curcd, calc_grp, calc_date
        ) AS x_sd
      FROM calc_data
      WHERE __ni_at IS NOT NULL AND __ni_at_l1 IS NOT NULL
    ),
    resids AS (
      SELECT
        gvkey,
        curcd,
        calc_grp,
        calc_date,
        datadate,
        slope,
        x_sd,
        (__ni_at - (intercept + slope * __ni_at_l1)) AS resid
      FROM fit
    )
    SELECT
      gvkey,
      curcd,
      calc_date as datadate,
      CASE WHEN x_sd > {NI_AT_MIN_STD} AND NOT isnan(slope) THEN slope END AS ni_ar1,
      CASE WHEN x_sd > {NI_AT_MIN_STD} THEN stddev_samp(resid ORDER BY datadate) END AS ni_ivol,
    FROM resids
    GROUP BY gvkey, curcd, calc_grp, calc_date, slope, x_sd
    HAVING COUNT(*) >= {__min}
    ORDER BY gvkey, curcd, calc_date
    """).pl()
    return result


def scale_me(var):
    """
    Description:
        Scale a flow/level by market equity (company), FX-adjusted.

    Steps:
        1) name='{base}_me'; compute (var*fx)/me_company when me_company≠0.

    Output:
        Polars expression '{base}_me'.
    """
    # Removing '_x' from the column name
    name = var.replace("_x", "")
    # Appending '_me' to the name
    name = f"{name}_me"
    col_aux = (col(var) * col("fx")) / col("me_company")
    return pl.when(col("me_company") != 0).then(col_aux).otherwise(fl_none()).alias(name)


def scale_mev(var):
    """
    Description:
        Scale a flow/level by market equity variant 'mev', FX-adjusted.

    Steps:
        1) name='{base}_mev'; compute (var*fx)/mev when mev≠0.

    Output:
        Polars expression '{base}_mev'.
    """

    # Removing '_x' from the column name
    name = var.replace("_x", "")
    # Appending '_me' to the name
    name = f"{name}_mev"
    col_aux = (col(var) * col("fx")) / col("mev")
    return pl.when(col("mev") != 0).then(col_aux).otherwise(fl_none()).alias(name)


def mean_year(var):
    """
    Description:
        Year-mean of a variable using current and 12-month lag, with fallbacks.

    Steps:
        1) If both present: return avg(current, lag12) over (gvkey,curcd).
        2) Else return whichever is present; else NULL.

    Output:
        Polars expression for 1-year mean.
    """
    return (
        pl.when(
            col(var).is_not_null() & (col(var).shift(12).over(["gvkey", "curcd"])).is_not_null()
        )
        .then((col(var) + col(var).shift(12)).over(["gvkey", "curcd"]) / 2)
        .when(col(var).is_not_null())
        .then(col(var))
        .when((col(var).shift(12).over(["gvkey", "curcd"])).is_not_null())
        .then(col(var).shift(12).over(["gvkey", "curcd"]))
        .otherwise(fl_none())
    )


def temp_liq_rat(col_avg, den, alias):
    """
    Description:
        Liquidity ratio using year-mean in numerator: 365*avg(col_avg)/den.

    Steps:
        1) Compute 365*mean_year(col_avg)/den.
        2) Keep when count>12 and den≠0.

    Output:
        Polars expression aliased to provided name.
    """

    col1 = 365 * mean_year(col_avg) / col(den)
    c1 = col("count") > 12
    c2 = col(den) != 0
    return pl.when(c1 & c2).then(col1).otherwise(fl_none()).alias(alias)


def temp_rat_other(num, den, alias):
    """
    Description:
        Generic ratio using year-mean in denominator.

    Steps:
        1) Compute num / mean_year(den).
        2) Keep when count>12 and mean_year(den)≠0.

    Output:
        Polars expression aliased to provided name.
    """

    col_expr = col(num) / mean_year(den)
    c1 = col("count") > 12
    c2 = mean_year(den) != 0
    return pl.when(c1 & c2).then(col_expr).otherwise(fl_none()).alias(alias)


def temp_rat_other_spc():
    """
    Description:
        Accounts payable turnover ratio.

    Steps:
        1) Numerator = cogs + invt − invt_lag12 (per entity).
        2) Denominator = mean_year(ap).
        3) Keep when count>12 and mean_year(ap)≠0.

    Output:
        Polars expression 'ap_turnover'.
    """
    num_expr = col("cogs") + col("invt") - col("invt").shift(12)
    col_expr = num_expr.over(["gvkey", "curcd"]) / mean_year("ap")
    c1 = col("count") > 12
    c2 = mean_year("ap") != 0
    return pl.when(c1 & c2).then(col_expr).otherwise(fl_none()).alias("ap_turnover")


def _as_expr(x: str | pl.Expr | float) -> pl.Expr:
    """A column name, a Polars expression or a numeric literal as an expression."""
    if isinstance(x, str):
        return pl.col(x)
    if isinstance(x, pl.Expr):
        return x
    return pl.lit(x)


def safe_div(num, den, name, mode=1):
    """
    Description:
        Safe division utility with multiple guard modes.

        `num`/`den` may each be a column-name str, a Polars expression, or a
        numeric literal — they are coerced to expressions internally, so
        composite numerators/denominators (e.g. ``col("a") - col("b")``) can be
        passed directly without materializing an intermediate column.

    Steps:
        Mode 1: num/den if den≠0.
        Mode 2: num/|den| if den≠0.
        Mode 3: num/den if den>0.
        Mode 4: (num/den_lag12) over (gvkey,curcd) if count>12 and den_lag12>0.
        Mode 5: (num*fx)/den if den≠0.
        Mode 6: (num/den_lag12) over (gvkey,curcd) if den_lag12≠0.
        Mode 7: (num/den)_lag12 over (gvkey,curcd) if den_lag12>0.
        Mode 8: num/den if num>0 and den>0.
        Mode 9: num/den_lag3 if count>3 and den_lag3>0.

    Output:
        Polars expression named 'name' with NULLs on guard failures.
    """
    num = _as_expr(num)
    den = _as_expr(den)

    if mode == 1:
        return pl.when(den != 0).then(num / den).otherwise(fl_none()).alias(name)
    if mode == 2:
        return pl.when(den != 0).then(num / (den.abs())).otherwise(fl_none()).alias(name)
    if mode == 3:
        return pl.when(den > 0).then(num / den).otherwise(fl_none()).alias(name)
    if mode == 4:
        cond1 = col("count") > 12
        cond2 = (den.shift(12) > 0).over(["gvkey", "curcd"])
        col_exp = (num / den.shift(12)).over(["gvkey", "curcd"])
        return pl.when(cond1 & cond2).then(col_exp).otherwise(fl_none()).alias(name)
    if mode == 5:
        return pl.when(den != 0).then(num * col("fx") / den).otherwise(fl_none()).alias(name)
    if mode == 6:
        cond1 = (den.shift(12) != 0).over(["gvkey", "curcd"])
        col_exp = (num / den.shift(12)).over(["gvkey", "curcd"])
        return pl.when(cond1).then(col_exp).otherwise(fl_none()).alias(name)
    if mode == 7:
        cond1 = (den.shift(12) > 0).over(["gvkey", "curcd"])
        col_exp = (num / den).shift(12).over(["gvkey", "curcd"])
        return pl.when(cond1).then(col_exp).otherwise(fl_none()).alias(name)
    if mode == 8:
        cond1 = num > 0
        cond2 = den > 0
        return pl.when(cond1 & cond2).then(num / den).otherwise(fl_none()).alias(name)
    if mode == 9:
        cond1 = col("count") > 3
        cond2 = den.shift(3) > 0
        col_exp = num / den.shift(3)
        return pl.when(cond1 & cond2).then(col_exp).otherwise(fl_none()).alias(name)


def update_ni_inc_and_decrease(df, lag):
    """
    Description:
        Update running counts for 8 consecutive NI increases with no decreases.

    Steps:
        1) For rows where ni_inc lagged by `lag` is 1 and no_decrease==1:
        - ni_inc8q += 1
        - no_decrease stays 1; else set to 0.
        2) Apply in gvkey–curcd–date order.

    Output:
        DataFrame with refreshed 'ni_inc8q' and 'no_decrease'.
    """
    c1 = (col("ni_inc").shift(lag) == 1) & (col("no_decrease") == 1)
    ni_inc8q_updated_exp = (
        pl.when(c1).then(col("ni_inc8q") + 1).otherwise(col("ni_inc8q")).alias("ni_inc8q")
    )
    no_decrease_updated_exp = (
        pl.when(c1).then(col("no_decrease")).otherwise(pl.lit(0)).alias("no_decrease")
    )
    return df.sort(["gvkey", "curcd", "datadate"]).with_columns(
        [ni_inc8q_updated_exp, no_decrease_updated_exp]
    )


def calculate_consecutive_earnings_increases(df):
    """
    Description:
        Count 8 consecutive quarterly NI increases (y/y, 12m apart) with no decreases.

    Steps:
        1) Build ni_inc (1/0/NULL) and initialize ni_inc8q=0, no_decrease=1.
        2) Iterate 8 lags (every 3 months): update counters via helper.
        3) Track how many non-null ni_inc across lags; set ni_inc8q only when n==8 & count≥33.
        4) Drop helpers.

    Output:
        DataFrame with 'ni_inc8q' (or NULL when not eligible).
    """
    ni_inc_exp = (
        pl.when(col("ni_x") > col("ni_x").shift(12))
        .then(pl.lit(1).cast(pl.Int64))
        .when((col("ni_x").is_null()) | (col("ni_x").shift(12).is_null()))
        .then(pl.lit(None).cast(pl.Int64))
        .otherwise(pl.lit(0).cast(pl.Int64))
        .alias("ni_inc")
    )
    ni_inc8q_exp = pl.lit(0).alias("ni_inc8q")
    no_decrease_exp = pl.lit(1).alias("no_decrease")
    c1 = (col("ni_inc").is_not_null()) & (col("n_ni_inc") == 8) & (col("count") >= 33)
    ni_inc8q_exp_final = pl.when(c1).then(col("ni_inc8q")).otherwise(pl.lit(None))
    n_ni_inc_exp = col("ni_inc").is_not_null()
    df = df.sort(["gvkey", "curcd", "datadate"]).with_columns(
        [ni_inc_exp, ni_inc8q_exp, no_decrease_exp]
    )
    for i in range(8):
        df = update_ni_inc_and_decrease(df, 3 * i)
        if i > 0:
            n_ni_inc_exp += col("ni_inc").shift(3 * i).is_not_null()
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(n_ni_inc=n_ni_inc_exp)
        .with_columns(ni_inc8q=ni_inc8q_exp_final)
        .drop(["ni_inc", "no_decrease", "n_ni_inc"])
    )
    return df


def compute_capex_abn(df):
    """
    Description:
        Abnormal capex: current CAPX/Sales vs 3-year trailing average.

    Steps:
        1) Compute __capex_sale = capx/sale_x (den>0).
        2) Denominator = avg of __capex_sale at 12, 24, 36-month lags.
        3) capex_abn = __capex_sale / denom − 1 when count>36 and denom≠0.
        4) Drop helper.

    Output:
        DataFrame with 'capex_abn'.
    """
    c1 = (
        col("__capex_sale").shift(12)
        + col("__capex_sale").shift(24)
        + col("__capex_sale").shift(36)
    ) != 0
    c2 = col("count") > 36
    num = col("__capex_sale")
    den = (
        col("__capex_sale").shift(12)
        + col("__capex_sale").shift(24)
        + col("__capex_sale").shift(36)
    ) / 3
    capex_abn_exp = pl.when(c1 & c2).then(num / den - 1).otherwise(fl_none()).alias("capex_abn")
    df = (
        df.with_columns(safe_div("capx", "sale_x", "__capex_sale", 3))
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(capex_abn_exp)
        .drop("__capex_sale")
    )
    return df


def tangibility():
    """
    Description:
        Asset tangibility index.

    Steps:
        1) Compute (che + 0.715*rect + 0.547*invt + 0.535*ppegt) / at_x when at_x≠0.

    Output:
        Polars expression 'tangibility'.
    """
    c1 = pl.col("at_x") != 0
    div_exp = (col("che") + 0.715 * col("rect") + 0.547 * col("invt") + 0.535 * col("ppegt")) / col(
        "at_x"
    )
    return pl.when(c1).then(div_exp).otherwise(fl_none()).alias("tangibility")


def emp_gr(path):
    """
    Description:
        Employee growth over 12 months (annual panel only).

    Steps:
        1) If quarterly file: return NULL.
        2) Else, when count>12 and avg(emp, emp_lag12)≠0:
        emp_gr1 = (emp − emp_lag12) / avg(emp, emp_lag12).

    Output:
        Polars expression 'emp_gr1'.
    """
    if Path(path).name == "acc_std_qtr.parquet":
        col_expr = fl_none().alias("emp_gr1")
    else:
        c1 = col("count") > 12
        c2 = (col("emp") - col("emp").shift(12)) / (
            0.5 * col("emp") + 0.5 * col("emp").shift(12)
        ) != 0
        c3 = (0.5 * col("emp") + 0.5 * col("emp").shift(12)) != 0
        col_expr = (
            pl.when(c1 & c2 & c3)
            .then(
                (col("emp") - col("emp").shift(12))
                / (0.5 * col("emp") + 0.5 * col("emp").shift(12))
            )
            .otherwise(fl_none())
            .alias("emp_gr1")
        )
    return col_expr


def add_accounting_misc_cols_1(df):
    """
    Description:
        Add a broad set of accounting ratios: growth, asset-scaled changes, margins,
        returns (AT/BE/BEV/PPENT), issuance, solvency, capitalization, accruals, NOA.

    Steps:
        1) Build 1y/3y growth for key levels; 1y/3y Δ scaled by assets.
        2) Add investment & non-recurring intensity; profitability margins.
        3) Compute returns on assets/equity/enterprise/PPENT.
        4) Add issuance & solvency/capitalization ratios; accruals (o/t) and NOA.

    Output:
        DataFrame with appended columns for the above metrics.
    """

    # growth characteristics
    growth_vars = [
        "at_x",
        "ca_x",
        "nca_x",  # Assets - Aggregated
        "lt",
        "cl_x",
        "ncl_x",  # Liabilities - Aggregated
        "be_x",
        "pstk_x",
        "debt_x",  # Financing Book Values
        "sale_x",
        "cogs",
        "xsga",
        "opex_x",  # Sales and Operating Costs
        "capx",
        "invt",
    ]
    ch_asset_vars = [
        "che",
        "invt",
        "rect",
        "ppegt",
        "ivao",
        "ivst",
        "intan",  # Assets - Individual Items
        "dlc",
        "ap",
        "txp",
        "dltt",
        "txditc",  # Liabilities - Individual Items
        "coa_x",
        "col_x",
        "cowc_x",
        "ncoa_x",
        "ncol_x",
        "nncoa_x",
        "oa_x",
        "ol_x",  # Operating Assets/Liabilities
        "fna_x",
        "fnl_x",
        "nfna_x",  # Financial Assets/Liabilities
        "gp_x",
        "ebitda_x",
        "ebit_x",
        "ope_x",
        "ni_x",
        "nix_x",
        "dp",  # Income Statement
        "fincf_x",
        "ocf_x",
        "fcf_x",
        "nwc_x",  # Aggregated Cash Flow
        "eqnetis_x",
        "dltnetis_x",
        "dstnetis_x",
        "dbnetis_x",
        "netis_x",
        "eqnpo_x",  # Financing Cash Flow
        "txt",  # Tax Change
        "eqbb_x",
        "eqis_x",
        "div_x",
        "eqpo_x",  # Financing Cash Flow
        "capx",
        "be_x",
    ]  # Other
    # 1-yr growth,  3-yr growth, 1yr Change Scaled by Assets & 3yr Change Scaled by Assets
    grt1 = [var_growth(i, 12) for i in growth_vars]
    grt3 = [var_growth(i, 36) for i in growth_vars]
    chg_at1 = [chg_to_assets(i, 12) for i in ch_asset_vars]
    chg_at3 = [chg_to_assets(i, 36) for i in ch_asset_vars]
    # Investment Measure & Non-Recurring Items & Profitability margins
    c_at_sale = [
        safe_div("capx", "at_x", "capx_at"),
        safe_div("xrd", "at_x", "rd_at"),
        safe_div("spi", "at_x", "spi_at"),
        safe_div("xido_x", "at_x", "xido_at"),
        pl.when(col("at_x") != 0)
        .then((col("spi") + col("xido_x")) / col("at_x"))
        .otherwise(fl_none())
        .alias("nri_at"),
        safe_div("gp_x", "sale_x", "gp_sale"),
        safe_div("ebitda_x", "sale_x", "ebitda_sale"),
        safe_div("ebit_x", "sale_x", "ebit_sale"),
        safe_div("pi_x", "sale_x", "pi_sale"),
        safe_div("ni_x", "sale_x", "ni_sale"),
        safe_div("ni", "sale_x", "nix_sale"),
        safe_div("ocf_x", "sale_x", "ocf_sale"),
        safe_div("fcf_x", "sale_x", "fcf_sale"),
    ]
    # Return on assets:
    c_ret_at = [
        safe_div(f"{i}_x", "at_x", f"{i}_at") for i in ["gp", "ebitda", "ebit", "fi", "cop", "ni"]
    ]
    # Return on book equity:
    c_ret_be = [safe_div(f"{i}_x", "be_x", f"{i}_be") for i in ["ope", "ni", "nix", "ocf", "fcf"]]
    # Return on invested book capital:
    c_ret_bev = [
        safe_div(f"{i}_x", "bev_x", f"{i}_bev") for i in ["gp", "ebitda", "ebit", "fi", "cop"]
    ]
    # Return on Physical Capital:
    c_ret_ppent = [safe_div(f"{i}_x", "ppent", f"{i}_ppen") for i in ["gp", "ebitda", "fcf"]]
    # Issuance Variables & Equity Payout
    aux_iss_eqp = [
        "fincf",
        "netis",
        "eqnetis",
        "eqis",
        "dbnetis",
        "dltnetis",
        "dstnetis",
        "eqnpo",
        "eqbb",
        "div",
    ]
    c_iss_eqp = [safe_div(f"{i}_x", "at_x", f"{i}_at") for i in aux_iss_eqp]
    # Solvency Ratios: Debt-to-assets, debt to shareholders' equity ratio, interest coverage ratio
    c_solv_rat = [
        safe_div("debt_x", "at_x", "debt_at"),
        safe_div("debt_x", "be_x", "debt_be"),
        safe_div("ebit_x", "xint", "ebit_int"),
    ]
    # Capitalization/Leverage Ratios Book:
    c_cap_lev = [safe_div(f"{i}_x", "bev_x", f"{i}_bev") for i in ["be", "debt", "pstk"]] + [
        safe_div("che", "bev_x", "cash_bev"),
        safe_div("dltt", "bev_x", "debtlt_bev"),
        safe_div("dlc", "bev_x", "debtst_bev"),
    ]
    # Accrual ratios
    c_accruals = [
        safe_div("oacc_x", "at_x", "oaccruals_at"),
        safe_div("tacc_x", "at_x", "taccruals_at"),
        safe_div("oacc_x", "nix_x", "oaccruals_ni", 2),
        safe_div("tacc_x", "nix_x", "taccruals_ni", 2),
    ]
    c_noa_at = [
        safe_div("noa_x", "at_x", "noa_at", 4),
        safe_div("noai_x", "at_x", "noai_at", 4),
    ]
    acc_columns = (
        grt1
        + grt3
        + chg_at1
        + chg_at3
        + c_at_sale
        + c_ret_at
        + c_ret_be
        + c_ret_bev
        + c_ret_ppent
        + c_iss_eqp
        + c_solv_rat
        + c_cap_lev
        + c_accruals
        + c_noa_at
    )
    return df.sort(["gvkey", "curcd", "datadate"]).with_columns(acc_columns)


def add_accounting_misc_cols_2(df):
    """
    Description:
        Add volatility features and composite quality metrics; multi-year ratio changes.

    Steps:
        1) Compute volatilities: ocfq/sales, niq/sales, ROE quarterly/annual.
        2) Pipe core composites: earnings variability, equity duration, F-score,
        O-score, Z-score, intrinsic value, KZ index.
        3) 5-year changes for gpoa, roe, roa, cfoa, gmar via Δ(var1/var2, 60m).
        4) Drop temporary/driver columns.

    Output:
        DataFrame with stability and quality-change measures.
    """
    # Volatility items
    funcs_vol = [volq, volq, volq, vola]
    names_col = ["ocfq_saleq_std", "niq_saleq_std", "roeq_be_std", "roe_be_std"]
    vars_vol = ["__ocfq_saleq", "__niq_saleq", "__roeq", "__roe"]
    t1_col = [16, 16, 20, 5]
    t2_col = [8, 8, 12, 5]
    for df_function, n_col, var_vol, t1, t2 in zip(
        funcs_vol, names_col, vars_vol, t1_col, t2_col, strict=True
    ):
        df = df_function(df, n_col, var_vol, t1, t2)
    for df_function in [
        earnings_variability,
        equity_duration_cd,
        pitroski_f,
        ohlson_o,
        altman_z,
        intrinsic_value,
        kz_index,
    ]:
        df = df.pipe(df_function)
    # 5 year ratio change (For quality minus junk variables)
    names = ["gpoa_ch5", "roe_ch5", "roa_ch5", "cfoa_ch5", "gmar_ch5"]
    vars1 = ["gp_x", "ni_x", "ni_x", "ocf_x", "gp_x"]
    vars2 = ["at_x", "be_x", "at_x", "at_x", "sale_x"]
    for i, j, k in zip(names, vars1, vars2, strict=True):
        df = df.pipe(chg_var1_to_var2, name=i, var1=j, var2=k, horizon=60)
    return df.drop(["count", "__ocfq_saleq", "__niq_saleq", "__roeq", "__roe"])


def add_liq_and_efficiency_ratios(df):
    """
    Description:
        Liquidity & efficiency ratios and cash conversion cycle.

    Steps:
        1) Liquidity days: inv_days, rec_days, ap_days via 365*avg / flow.
        2) Ratios: cash/cl, caliq/cl, ca/cl; cash_conversion = inv+rec−ap (≥0).
        3) Efficiency: inv_turnover, at_turnover, rec_turnover, ap_turnover.

    Output:
        DataFrame with liquidity and activity metrics.
    """
    # Liquidity Ratios:
    # Days Inventory Outstanding, Days Sales Outstanding, Days Accounts Payable Outstanding
    c_days = [
        temp_liq_rat("invt", "cogs", "inv_days"),
        temp_liq_rat("rect", "sale_x", "rec_days"),
        temp_liq_rat("ap", "cogs", "ap_days"),
    ]
    # Cash, quick, and current ratios; cash Conversion Cycle
    c_liq_rat = [
        safe_div("che", "cl_x", "cash_cl", 3),
        safe_div("caliq_x", "cl_x", "caliq_cl", 3),
        safe_div("ca_x", "cl_x", "ca_cl", 3),
        pl.when((col("inv_days") + col("rec_days") - col("ap_days")) >= 0)
        .then(col("inv_days") + col("rec_days") - col("ap_days"))
        .otherwise(fl_none())
        .alias("cash_conversion"),
    ]
    df = (
        df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(c_days)
        .with_columns(c_liq_rat)
        .sort(["gvkey", "curcd", "datadate"])
        # Activity/Efficiency Ratios:
        .with_columns(
            [
                temp_rat_other("cogs", "invt", "inv_turnover"),
                temp_rat_other("sale_x", "at_x", "at_turnover"),
                temp_rat_other("sale_x", "rect", "rec_turnover"),
                temp_rat_other_spc(),
            ]
        )
    )
    return df


def add_profit_scaled_by_lagged_vars(df):
    """
    Description:
        Profitability scaled by prior-period assets/equity (lag-12).

    Steps:
        1) Compute op_atl1, gp_atl1, ope_bel1, cop_atl1, ni_atl1 using safe_div mode 4 (lagged
           den>0).

    Output:
        DataFrame with lag-scaled profitability ratios.
    """
    df = df.sort(["gvkey", "curcd", "datadate"]).with_columns(
        [
            safe_div("op_x", "at_x", "op_atl1", 4),
            safe_div("gp_x", "at_x", "gp_atl1", 4),
            safe_div("ope_x", "be_x", "ope_bel1", 4),
            safe_div("cop_x", "at_x", "cop_atl1", 4),
            safe_div("ni_x", "at_x", "ni_atl1", 4),
        ]
    )
    return df


def add_earnings_persistence_and_expand(paths: DataPaths, df, data_path, lag_to_pub, max_lag):
    """
    Description:
        Attach AR(1) earnings persistence (ni_ar1, ni_ivol) and expand to public dates.

    Steps:
        1) Run persistence job over input parquet (N=5 yrs, min=5).
        2) Join on (gvkey,curcd,datadate); keep rows with data_available=1.
        3) Set start_date = datadate + lag_to_pub months; end_date = min(next_start−1mo, datadate+max_lag).
        4) Expand monthly between start/end to 'public_date'.

    Output:
        Expanded DataFrame keyed by (gvkey, public_date) with persistence fields.
    """
    earnings_pers = compute_earnings_persistence(paths, data_path, 5, 5).lazy()
    df = (
        df.join(earnings_pers, on=["gvkey", "curcd", "datadate"], how="left")
        .filter(col("data_available") == 1)
        .sort(["gvkey", "datadate"])
        .with_columns(start_date=col("datadate").dt.offset_by(f"{lag_to_pub}mo").dt.month_end())
        .sort(["gvkey", "datadate"])
        .with_columns(next_start_date=col("start_date").shift(-1).over(["gvkey"]))
        .with_columns(
            end_date=pl.min_horizontal(
                (col("next_start_date").dt.offset_by("-1mo").dt.month_end()),
                (col("datadate").dt.offset_by(f"{max_lag}mo").dt.month_end()),
            )
        )
        .drop("next_start_date")
    )
    return expand(
        data=df,
        id_vars=["gvkey"],
        start_date="start_date",
        end_date="end_date",
        freq="month",
        new_date_name="public_date",
    )


def add_me_data_and_compute_me_mev_mat_eqdur_vars(df, me_df):
    """
    Description:
        Join market equity; compute MEV/MAT; scale many vars by ME/MEV; equity duration.

    Steps:
        1) Join me_company at (gvkey, public_date); build mev = me + netdebt*fx; mat = at*fx − be*fx + me.
        2) Clean nonpositive me/mev/mat → NULL.
        3) Add {var}_me and {var}_mev via scaling helpers; ival_me = intrinsic_value/ME (fx-adjusted).
        4) Add misc: enterprise_value, aliq_mat, eq_dur (guard with ed_err, eq_dur>0, me>0).

    Output:
        DataFrame with ME/MEV-scaled features and market-based metrics.
    """
    # Characteristics Scaled by Market Equity
    me_vars = [
        "at_x",
        "be_x",
        "debt_x",
        "netdebt_x",
        "che",
        "sale_x",
        "gp_x",
        "ebitda_x",
        "ebit_x",
        "ope_x",
        "ni_x",
        "nix_x",
        "cop_x",
        "ocf_x",
        "fcf_x",
        "div_x",
        "eqbb_x",
        "eqis_x",
        "eqpo_x",
        "eqnpo_x",
        "eqnetis_x",
        "xrd",
    ]
    # Characteristics Scaled by Market Enterprise Value
    mev_vars = [
        "at_x",
        "bev_x",
        "ppent",
        "be_x",
        "che",
        "sale_x",
        "gp_x",
        "ebitda_x",
        "ebit_x",
        "ope_x",
        "ni_x",
        "nix_x",
        "cop_x",
        "ocf_x",
        "fcf_x",
        "debt_x",
        "pstk_x",
        "dltt",
        "dlc",
        "dltnetis_x",
        "dstnetis_x",
        "dbnetis_x",
        "netis_x",
        "fincf_x",
    ]
    c_misc = [
        col("mev").alias("enterprise_value"),
        (
            pl.when((col("gvkey") == col("gvkey").shift(12)) & (col("mat").shift(12) != 0))
            .then(col("aliq_x") * col("fx") / col("mat").shift(12))
            .otherwise(fl_none())
        ).alias("aliq_mat"),
        (
            (col("ed_cd_w") * col("fx") / col("me_company"))
            + col("ed_constant")
            * (col("me_company") - col("ed_cd") * col("fx"))
            / col("me_company")
        ).alias("eq_dur"),
    ]

    df = (
        df.join(
            me_df,
            left_on=["gvkey", "public_date"],
            right_on=["gvkey", "eom"],
            how="left",
        )
        .select(df.collect_schema().names() + ["me_company"])
        .sort(["gvkey", "public_date"])
        .unique(["gvkey", "public_date"], keep="first")
        .with_columns(
            mev=col("me_company") + col("netdebt_x") * col("fx"),
            mat=col("at_x") * col("fx") - col("be_x") * col("fx") + col("me_company"),
            me_company=pl.when(col("me_company") > 0).then(col("me_company")).otherwise(fl_none()),
        )
        .with_columns(
            mev=pl.when(col("mev") > 0).then(col("mev")).otherwise(fl_none()),
            mat=pl.when(col("mat") > 0).then(col("mat")).otherwise(fl_none()),
        )
        .sort(["gvkey", "public_date"])
        .with_columns(
            [scale_me(i) for i in me_vars]
            + [safe_div("intrinsic_value", "me_company", "ival_me", 5)]
            + [scale_mev(i) for i in mev_vars]
            + c_misc
        )
        .with_columns(
            pl.when((col("ed_err") == 1) | (col("eq_dur") <= 0) | (col("me_company") == 0))
            .then(None)
            .otherwise(col("eq_dur"))
            .alias("eq_dur")
        )
    )
    return df


def rename_cols_and_select_keep_vars(df, rename_dict, vars_to_keep, suffix):
    """
    Description:
        Systematically rename columns, then select and optionally suffix keepers.

    Steps:
        1) For every column, apply first-match replacements from rename_dict.
        2) Select ['source','gvkey','public_date','datadate'] + vars_to_keep.
        3) If suffix provided, append to vars_to_keep names.

    Output:
        DataFrame with renamed and reduced columns.
    """
    new_names = {}
    for i in sorted(df.collect_schema().names()):
        col_name = i
        for a, b in rename_dict.items():
            col_name = col_name.replace(a, b, 1)
        new_names[i] = col_name
    df = df.rename(new_names).select(["source", "gvkey", "public_date", "datadate"] + vars_to_keep)
    if suffix is None:
        return df
    else:
        return df.rename({i: (i + suffix) for i in vars_to_keep})


def convert_raw_vars_to_usd(paths: DataPaths, df):
    """
    Description:
        Convert select raw variables to USD using FX at (curcd, public_date).

    Steps:
        1) Join FX table on [curcd, public_date]→fx.
        2) Multiply assets, sales, book_equity, net_income by fx.
        3) Drop currency code.

    Output:
        DataFrame with key fundamentals in USD.
    """
    fx = compustat_fx(paths).rename({"datadate": "date"}).lazy()
    cols_for_new_df = df.collect_schema().names()
    df = (
        df.join(
            fx,
            left_on=["curcd", "public_date"],
            right_on=["curcdd", "date"],
            how="left",
        )
        .select(cols_for_new_df + ["fx"])
        .with_columns(
            [
                (col(i) * col("fx")).alias(i)
                for i in ["assets", "sales", "book_equity", "net_income"]
            ]
        )
        .drop("curcd")
    )
    return df


def financial_soundness_and_misc_ratios_exps():
    """
    Description:
        Return expression list for financial-soundness and miscellaneous ratios.

    Steps:
        1) Financial soundness: interest/ debt, OCF/ debt, EBITDA/ debt, ST/LT splits,
        profitability per CL, liquidity to LT, composition within ACT, opex/AT,
        NWC/AT, LT/PPENT, debtLT/BE, FCF/OCF (guarded).
        2) Misc: advertising/sales, staff/sales, sales/BEV, R&D/sales, sales/BE,
        sales/NWC (guarded), tax/PI (guarded), cash/AT (guarded), NI/emp, Sales/emp,
        dividend/NI (using NI or NIX > 0).

    Output:
        List of Polars expressions ready for with_columns(...).
    """
    # Financial Soundness Ratios:
    c_fin_s_rat = [
        safe_div("xint", "debt_x", "int_debt"),
        safe_div("ocf_x", "debt_x", "ocf_debt"),
        safe_div("ebitda_x", "debt_x", "ebitda_debt"),
        safe_div("dlc", "debt_x", "debtst_debt"),
        safe_div("dltt", "debt_x", "debtlt_debt"),
        safe_div("xint", "dltt", "int_debtlt"),
        safe_div("ebitda_x", "cl_x", "profit_cl"),
        safe_div("ocf_x", "cl_x", "ocf_cl"),
        safe_div("che", "lt", "cash_lt"),
        safe_div("cl_x", "lt", "cl_lt"),
        safe_div("invt", "act", "inv_act"),
        safe_div("rect", "act", "rec_act"),
        safe_div("opex_x", "at_x", "opex_at"),
        safe_div("nwc_x", "at_x", "nwc_at"),
        safe_div("lt", "ppent", "lt_ppen"),
        safe_div("dltt", "be_x", "debtlt_be"),
        safe_div("fcf_x", "ocf_x", "fcf_ocf", 3),
    ]
    c_misc_rat = [
        safe_div("xad", "sale_x", "adv_sale"),
        safe_div("xlr", "sale_x", "staff_sale"),
        safe_div("sale_x", "bev_x", "sale_bev"),
        safe_div("xrd", "sale_x", "rd_sale"),
        safe_div("sale_x", "be_x", "sale_be"),
        safe_div("sale_x", "nwc_x", "sale_nwc", 3),
        safe_div("txt", "pi_x", "tax_pi", 3),
        safe_div("che", "at_x", "cash_at", 3),
        safe_div("ni_x", "emp", "ni_emp", 3),
        safe_div("sale_x", "emp", "sale_emp", 3),
        pl.when((pl.coalesce("nix_x", "ni_x") > 0.0) & (col("nix_x") != 0))
        .then(col("div_x") / col("nix_x"))
        .otherwise(fl_none())
        .alias("div_ni"),
    ]
    return c_fin_s_rat + c_misc_rat


@measure_time
def create_acc_chars(
    paths: DataPaths,
    data_path,
    output_path,
    lag_to_public,
    max_data_lag,
    __keep_vars,
    me_data_path,
    suffix,
    quarterly: bool = False,
):
    """
    Description:
        Build comprehensive accounting characteristics, align to public dates, convert to USD, join ME, and scale/derive market-based metrics.

    Steps:
        1) Load ME (company) and scan input; add counts and core aliases (assets, sales, book_equity, net_income).
        2) Add accounting ratios/features (misc cols 1), financial soundness/misc ratios, and liquidity/efficiency ratios.
        3) Add sales-per-employee growth and employee growth; compute consecutive NI increases.
        4) Add changes/growth (NOA, PPE+Inv, LNOA, CAPEX 2y); quarterly profitability (saleq_gr1, NIQ/BE, NIQ/AT) and their 1y deltas.
        5) RD capital-to-assets (5y decay); Abarbanell–Bushee changes; standardized surprises for sales/NI; abnormal CAPEX; lagged-profit ratios.
        6) Add core ratios (pi_nix, ocf_at, op_at, at_be, ROE/OCF per quarter); tangibility, ALIQ/AT; OCF_AT 1y change.
        7) Append volatility & composite metrics (misc cols 2) and the distress score's accounting inputs (add_distress_acc_inputs; quarterly selects its net income); compute earnings persistence and expand to monthly public_date.
        8) Convert key raw vars to USD; join ME; compute ME/MEV/MAT scales and equity duration.
        9) Rename selected columns with mapping, select keep-vars (+ ids), optional suffix, dedupe, and write parquet.

    Output:
        Parquet at output_path with standardized, USD/ME/MEV-scaled accounting characteristics keyed by (gvkey, public_date).
    """

    me_data = load_mkt_equity_data(me_data_path, False)

    chars_df = pl.scan_parquet(data_path)

    chars_df = (
        chars_df.sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            count=col("gvkey").cum_count().over(["gvkey", "curcd"]),
            assets=col("at_x"),
            sales=col("sale_x"),
            book_equity=col("be_x"),
            net_income=col("ni_x"),
        )
        .pipe(add_accounting_misc_cols_1)
        .with_columns(financial_soundness_and_misc_ratios_exps())
        .pipe(add_liq_and_efficiency_ratios)
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            sale_emp_gr1=pl.when((col("count") > 12) & (col("sale_emp").shift(12) > 0))
            .then(col("sale_emp") / col("sale_emp").shift(12) - 1)
            .otherwise(fl_none())
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(emp_gr(data_path))
        .pipe(calculate_consecutive_earnings_increases)
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            [
                chg_to_lagassets(i) for i in ["noa_x", "ppeinv_x"]
            ]  # 1yr Change Scaled by Lagged Assets)
            + [chg_to_avgassets(i) for i in ["lnoa_x"]]  # 1yr Change Scaled by Average Assets
            + [temp_rat_other("acc_x", "at_x", "acc_at")]  # Accruals over Average Assets
            + [var_growth(var_gr="capx", horizon=24)]
        )  # CAPEX growth over 2 years
        .sort(["gvkey", "curcd", "datadate"])
        # Quarterly profitability measures:
        .with_columns(
            [
                pl.when((col("count") > 12) & (col("sale_qtr").shift(12) > 0))
                .then(col("sale_qtr") / col("sale_qtr").shift(12) - 1)
                .otherwise(fl_none())
                .alias("saleq_gr1"),
                safe_div("ni_qtr", "be_x", "niq_be", 9),
                safe_div("ni_qtr", "at_x", "niq_at", 9),
            ]
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            [
                pl.when(col("count") > 12)
                .then(col("niq_be") - col("niq_be").shift(12))
                .otherwise(fl_none())
                .alias("niq_be_chg1"),
                pl.when(col("count") > 12)
                .then(col("niq_at") - col("niq_at").shift(12))
                .otherwise(fl_none())
                .alias("niq_at_chg1"),
            ]
        )
        .sort(["gvkey", "curcd", "datadate"])
        # R&D capital-to-assets
        .with_columns(
            pl.when((col("count") > 48) & (col("at_x") > 0))
            .then(
                (
                    col("xrd")
                    + col("xrd").shift(12) * 0.8
                    + col("xrd").shift(24) * 0.6
                    + col("xrd").shift(36) * 0.4
                    + col("xrd").shift(48) * 0.2
                )
                / col("at_x")
            )
            .otherwise(fl_none())
            .alias("rd5_at")
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            [chg_to_exp(i) for i in ["sale_x", "invt", "rect", "gp_x", "xsga"]]
        )  # Abarbanell and Bushee (1998)
        .with_columns(
            dsale_dinv=col("sale_ce") - col("invt_ce"),
            dsale_drec=col("sale_ce") - col("rect_ce"),
            dgp_dsale=col("gp_ce") - col("sale_ce"),
            dsale_dsga=col("sale_ce") - col("xsga_ce"),
        )
        .drop(["sale_ce", "invt_ce", "rect_ce", "gp_ce", "xsga_ce"])
        .pipe(standardized_unexpected, var="sale_qtr", qtrs=8, qtrs_min=6)
        .pipe(standardized_unexpected, var="ni_qtr", qtrs=8, qtrs_min=6)
        .pipe(compute_capex_abn)
        .pipe(add_profit_scaled_by_lagged_vars)
        .with_columns(
            pi_nix=safe_div("pi_x", "nix_x", "pi_nix", 8),
            ocf_at=safe_div("ocf_x", "at_x", "ocf_at", 3),
            op_at=safe_div("op_x", "at_x", "op_at", 3),
            at_be=safe_div("at_x", "be_x", "at_be"),
            __ocfq_saleq=safe_div("ocf_qtr", "sale_qtr", "__ocfq_saleq", 3),
            __niq_saleq=safe_div("ni_qtr", "sale_qtr", "__niq_saleq", 3),
            __roeq=safe_div("ni_qtr", "be_x", "__roeq", 3),
            __roe=safe_div("ni_x", "be_x", "__roe", 3),
            tangibility=tangibility(),
            aliq_at=safe_div("aliq_x", "at_x", "aliq_at", 4),
        )
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            ocf_at_chg1=pl.when(col("count") > 12)
            .then(col("ocf_at") - col("ocf_at").shift(12))
            .otherwise(fl_none())
        )
        .pipe(add_accounting_misc_cols_2)
        .pipe(add_distress_acc_inputs, quarterly=quarterly)
        .pipe(
            functools.partial(add_earnings_persistence_and_expand, paths),
            data_path=data_path,
            lag_to_pub=lag_to_public,
            max_lag=max_data_lag,
        )
        .pipe(functools.partial(convert_raw_vars_to_usd, paths))
        .pipe(add_me_data_and_compute_me_mev_mat_eqdur_vars, me_df=me_data)
    )

    rename_dict = {
        "xrd": "rd",
        "xsga": "sga",
        "dlc": "debtst",
        "dltt": "debtlt",
        "oancf": "ocf",
        "ppegt": "ppeg",
        "ppent": "ppen",
        "che": "cash",
        "invt": "inv",
        "rect": "rec",
        "txt": "tax",
        "ivao": "lti",
        "ivst": "sti",
        "sale_qtr": "saleq",
        "ni_qtr": "niq",
        "ocf_qtr": "ocfq",
    }

    rename_cols_and_select_keep_vars(chars_df, rename_dict, __keep_vars, suffix).sort(
        ["gvkey", "public_date"]
    ).unique(["gvkey", "public_date"], keep="first").sort(
        ["gvkey", "public_date"]
    ).collect().write_parquet(output_path)


@measure_time
def combine_ann_qtr_chars(
    paths: DataPaths, ann_df_path: Path, qtr_df_path: Path, char_vars: list[str], q_suffix: str
) -> None:
    """
    Description:
        Combine annual and quarterly characteristic panels, preferring fresher quarterly values at the same public_date.
        A firm-month with only quarterly characteristics (e.g. before the first annual report) keeps them.

    Steps:
        1) Full outer join the two parquet files on (gvkey, public_date); USING merges the keys, and
           source comes from whichever side has it. Both inputs are unique on (gvkey, public_date)
           (create_acc_chars ends with that unique), so the join is one-to-one.
        2) For each char_var take the quarterly value if the annual one is null, or if the quarterly
           one is present and more recent (quarterly datadate > annual datadate).
        3) Sort by (gvkey, public_date) and write to parquet in one COPY.

    Output:
        Writes 'acc_chars_world.parquet' merged panel.
    """
    chars_sql = ",\n".join(
        f'CASE WHEN a."{var}" IS NULL OR (q."{var}{q_suffix}" IS NOT NULL AND q.datadate > a.datadate) '
        f'THEN q."{var}{q_suffix}" ELSE a."{var}" END AS "{var}"'
        for var in char_vars
    )
    with duckdb.connect(":memory:") as con:
        con.execute(f"SET temp_directory = '{(paths.interim_dir / '__duckdb_tmp').as_posix()}'")
        con.execute(f"""
            COPY (
              SELECT coalesce(a.source, q.source) AS source, gvkey, public_date,
              {chars_sql}
              FROM read_parquet('{ann_df_path.as_posix()}') AS a
              FULL OUTER JOIN read_parquet('{qtr_df_path.as_posix()}') AS q
                USING (gvkey, public_date)
              ORDER BY gvkey, public_date
            )
            TO '{(paths.interim_dir / "acc_chars_world.parquet").as_posix()}' (FORMAT PARQUET);
        """)


def add_distress_acc_inputs(reports: pl.LazyFrame, quarterly: bool) -> pl.LazyFrame:
    """
    Description:
        Accounting inputs of the Campbell, Hilscher and Szilagyi (2008) distress score per report,
        as Stambaugh and Yuan (2017) compute them but with jkp's book equity be_x: scaled by the
        market value of total assets at the fiscal period end, MTA = lt + me_fiscal.
    Steps:
        1) Book equity from be_x's parts, without its positive-only screen: seq_x, plus
           txditc_x for fiscal periods ending before BE_DEFERRED_TAX_END_YEAR, minus pstk_x
           (missing txditc_x and pstk_x as 0). Adjusted book equity = BE + 0.1 * (me_fiscal -
           BE), set to DISTRESS_MIN_ADJ_BE when negative, as Stambaugh and Yuan do.
        2) Net income: the quarter's nix_qtr in quarterly data, the fiscal year's nix_x
           divided by QTR_TO_ANNUAL_SCALE in annual data.
        3) chs_nimta = NI / MTA, chs_tlmta = lt / MTA, chs_cashmta = che / MTA,
           chs_mb = me_fiscal / adjusted book equity.
    Output:
        reports with the columns DISTRESS_ACC_INPUTS.
    """
    txditc = pl.coalesce(pl.col("txditc_x"), pl.lit(0.0))
    be = (
        pl.col("seq_x")
        + pl.when(pl.col("datadate").dt.year() < BE_DEFERRED_TAX_END_YEAR)
        .then(txditc)
        .otherwise(pl.lit(0.0))
        - pl.coalesce(pl.col("pstk_x"), pl.lit(0.0))
    )
    adj_be = be + 0.1 * (pl.col("me_fiscal") - be)
    mta = pl.col("lt") + pl.col("me_fiscal")
    net_income = (
        pl.col("nix_qtr")
        if quarterly
        else safe_div(pl.col("nix_x"), QTR_TO_ANNUAL_SCALE, "net_income")
    )
    return reports.with_columns(
        safe_div(net_income, mta, "chs_nimta"),
        safe_div(pl.col("lt"), mta, "chs_tlmta"),
        safe_div(pl.col("che"), mta, "chs_cashmta"),
        safe_div(
            pl.col("me_fiscal"),
            pl.when(adj_be < 0).then(pl.lit(DISTRESS_MIN_ADJ_BE)).otherwise(adj_be),
            "chs_mb",
        ),
    )


def _distress_market_inputs(msf: pl.LazyFrame, sp500: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        Market inputs of the distress score per (gvkey, eom), from the firm's primary security,
        against the S&P 500 in every country, as Stambaugh and Yuan do in the US.
    Steps:
        1) Main sample: primary, common, main-exchange, main-observation securities with a
           gvkey and me > 0.
        2) Keep months with a one-month return and a positive price (Stambaugh and Yuan's CRSP
           screens); one security per (gvkey, eom), the largest.
        3) EXRET = log(1 + ret) - log(1 + sprtrn), RSIZE = log(me / totval), with sprtrn and
           totval the S&P 500's monthly return and total market value (CRSP msp500; totval in
           $ thousands, me in $ millions), PRICE = log(min(prc, DISTRESS_PRICE_CAP)), all in USD.
        4) Lag the three one month; null when the previous row is not the previous month.
    Output:
        Lazy [gvkey, id, excntry, eom, EXRET, RSIZE, PRICE].
    """
    lagged = ["EXRET", "RSIZE", "PRICE"]
    sp500_monthly = sp500.select(
        eom=pl.col("caldt").dt.month_end(),
        sprtrn=pl.col("sprtrn").cast(pl.Float64, strict=False),
        totval=pl.col("totval").cast(pl.Float64, strict=False),
    )
    return (
        msf.filter(
            pl.col("gvkey").is_not_null()
            & (pl.col("primary_sec") == 1)
            & (pl.col("common") == 1)
            & (pl.col("exch_main") == 1)
            & (pl.col("obs_main") == 1)
            & (pl.col("me") > 0)
            & pl.col("ret").is_not_null()
            & (pl.col("ret_lag_dif") == 1)
            & (pl.col("prc") > 0)
        )
        .join(sp500_monthly, on="eom", how="left")
        .sort(["gvkey", "eom", "me", "id"], descending=[False, False, True, False])
        .unique(["gvkey", "eom"], keep="first", maintain_order=True)
        .with_columns(
            EXRET=(1 + pl.col("ret")).log() - (1 + pl.col("sprtrn")).log(),
            RSIZE=safe_div(pl.col("me") * 1000, pl.col("totval"), "RSIZE").log(),
            PRICE=pl.col("prc").clip(upper_bound=DISTRESS_PRICE_CAP).log(),
        )
        .with_columns(previous_month_value(c, "gvkey", "eom").alias(c) for c in lagged)
        .select("gvkey", "id", "excntry", "eom", *lagged)
    )


def _distress_sigma(dsf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        SIGMA, the annualized root mean square of daily returns over the three calendar months
        before eom, as in Stambaugh and Yuan's code.
    Steps:
        1) Per (id, month): sum of squared daily USD returns and their count, for main-universe
           securities.
        2) For each (id, eom) with daily data, sum both over months eom-1 to eom-3;
           SIGMA = sqrt(DISTRESS_DAYS_PER_YEAR * sum / count), null without returns in the
           window.
    Output:
        Lazy [id, eom, SIGMA], one row per (id, eom) with daily data.
    """
    monthly = (
        dsf.filter(
            (pl.col("primary_sec") == 1)
            & (pl.col("common") == 1)
            & (pl.col("exch_main") == 1)
            & (pl.col("obs_main") == 1)
        )
        .group_by("id", "eom")
        .agg(sum_sq_ret=(pl.col("ret") ** 2).sum(), n_days=pl.col("ret").is_not_null().sum())
    )
    window = (
        pl.concat(
            monthly.with_columns(pl.col("eom").dt.offset_by(f"{k}mo").dt.month_end())
            for k in (1, 2, 3)
        )
        .group_by("id", "eom")
        .agg(pl.col("sum_sq_ret").sum(), pl.col("n_days").sum())
    )
    return (
        monthly.select("id", "eom")
        .join(window, on=["id", "eom"], how="left")
        .select(
            "id",
            "eom",
            SIGMA=safe_div(
                DISTRESS_DAYS_PER_YEAR * pl.col("sum_sq_ret"), pl.col("n_days"), "SIGMA"
            ).sqrt(),
        )
    )


def _report_windows_by_rule(
    paths: DataPaths, reports: pl.LazyFrame, value_cols: list[str]
) -> pl.LazyFrame:
    """
    Description:
        The months each report is in force under two timing rules (us_rule), the
        announcement timing of Stambaugh and Yuan (and of HXZ's Roe). US rule: Compustat
        North America quarterly reports, dated by their earliest rdq. Ex-US rule: every
        report, dated by the shared announcement date (_report_announcements). eom is the
        month whose return the report sorts; stale marks months past its staleness cap.
    Steps:
        1) Reports with at least one value, once per rule. Per (gvkey, datadate, quarterly)
           the first public_date's, GLOBAL before NA on a tie, as the accounting stage; of
           reports with the same datadate, the quarterly one.
        2) Announcement date: US rule, the earliest Compustat NA rdq (acc_std_qtr); ex-US
           rule, the shared announcement date (any source, at most
           ANNOUNCEMENT_MAX_LAG_MONTHS after the period end).
        3) The months each report is in force per firm and rule, and stale
           (report_windows, by gvkey and us_rule).
    Output:
        Lazy [gvkey, us_rule, datadate, eom, source, *value_cols, stale]; datadate and
        source (Compustat "NA" or "GLOBAL") are those of the report in force.
    """
    rdq = (
        pl.scan_parquet(paths.interim_dir / "acc_std_qtr.parquet")
        .filter((pl.col("source") == "NA") & pl.col("rdq").is_not_null())
        .group_by(pl.col("gvkey").cast(pl.Utf8), "datadate")
        .agg(pl.col("rdq").min())
    )
    return report_windows(
        reports.filter(pl.any_horizontal(pl.col(value_cols).is_not_null()))
        .join(pl.LazyFrame({"us_rule": [True, False]}), how="cross")
        .filter(~pl.col("us_rule") | (pl.col("quarterly") & (pl.col("source") == "NA")))
        .sort(
            "gvkey",
            "us_rule",
            "datadate",
            "quarterly",
            "public_date",
            "source",
            descending=[False, False, False, True, False, False],
        )
        .unique(["gvkey", "us_rule", "datadate"], keep="first", maintain_order=True)
        .with_columns(fye=pl.col("datadate").dt.month_end())
        .join(rdq, on=["gvkey", "datadate"], how="left", maintain_order="left")
        .join(_report_announcements(paths), on=["gvkey", "fye"], how="left", maintain_order="left")
        .select(
            "gvkey",
            "us_rule",
            "datadate",
            "quarterly",
            "source",
            *value_cols,
            announced=pl.when("us_rule").then("rdq").otherwise("announced"),
        ),
        ["gvkey", "us_rule"],
    )


def _distress_cross_section_mean(value: str) -> pl.Expr:
    """
    Description:
        The cross-sectional mean of a distress input per country and month, over each
        firm's own-rule row, where at least DISTRESS_MIN_STOCKS stocks have it.
    Steps:
        1) Mean and count of `value` per (excntry, eom) over own_rule rows with a value;
           null where the count is below DISTRESS_MIN_STOCKS.
    Output:
        A Float64 expression.
    """
    own = pl.col(value).filter("own_rule")
    return pl.when(own.count().over("excntry", "eom") >= DISTRESS_MIN_STOCKS).then(
        own.mean().over("excntry", "eom")
    )


def _distress_decayed_average(value: str, lags: list[int], scale: float) -> pl.Expr:
    """
    Description:
        A decay-weighted average of a distress input's last values, null if any of those
        months is missing.
    Steps:
        1) scale * sum_j DISTRESS_DECAY^j * value lags[j] months back, within (gvkey,
           us_rule) in eom order; null unless each lagged value exists and is exactly that
           many months back.
    Output:
        A Float64 expression.
    """
    complete = pl.lit(True)
    total = pl.lit(0.0)
    for j, lag in enumerate(lags):
        lagged = pl.col(value).shift(lag).over("gvkey", "us_rule", order_by="eom")
        lagged_eom = pl.col("eom").shift(lag).over("gvkey", "us_rule", order_by="eom")
        exact = lagged_eom == pl.col("eom").dt.offset_by(f"-{lag}mo").dt.month_end()
        complete = complete & lagged.is_not_null() & exact
        total = total + lagged * DISTRESS_DECAY**j
    return pl.when(complete).then(scale * total)


def _distress_inputs(panel: pl.DataFrame, sigma: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        The eight distress inputs per (gvkey, us_rule, eom), before winsorization, from the
        market panel with its accounting inputs NIMTA, TLMTA, CASHMTA and MB under timing
        rule us_rule (compute_distress). Cross-sectional means use only each firm's
        own-rule row.
    Steps:
        1) NIMTA and EXRET filled with their (excntry, eom) means. NIMTAAVG weights NIMTA 0, 3, 6
           and 9 months back by DECAY^0..3 and EXRETAVG the last 12 EXRET by DECAY^0..11, scaled
           as in Stambaugh and Yuan's code.
        2) SIGMA filled with its (excntry, eom) mean where the stock has daily data that month.
        3) MB, TLMTA and CASHMTA from the previous row, null after a gap of
           DISTRESS_LAG_MAX_GAP_MONTHS or more.
    Output:
        Eager [gvkey, us_rule, own_rule, excntry, eom, id, datadate, stale, NIMTAAVG, TLMTA,
        EXRETAVG, SIGMA, RSIZE, CASHMTA, MB, PRICE]; id is the market security, datadate
        and stale the report's.
    """
    panel = panel.join(
        sigma.with_columns(has_daily=pl.lit(True)), on=["id", "eom"], how="left"
    ).with_columns(
        pl.coalesce(c, _distress_cross_section_mean(c)).alias(c) for c in ["NIMTA", "EXRET"]
    )
    nimta_avg_scale = (1 - DISTRESS_DECAY**3) / (1 - DISTRESS_DECAY**12)
    exret_avg_scale = (1 - DISTRESS_DECAY) / (1 - DISTRESS_DECAY**12)
    previous_eom = pl.col("eom").shift(1).over("gvkey", "us_rule", order_by="eom")
    recent = (
        pl.col("eom") < previous_eom.dt.offset_by(f"{DISTRESS_LAG_MAX_GAP_MONTHS}mo").dt.month_end()
    )
    return (
        panel.sort("gvkey", "us_rule", "eom")
        .with_columns(
            NIMTAAVG=_distress_decayed_average("NIMTA", [0, 3, 6, 9], nimta_avg_scale),
            EXRETAVG=_distress_decayed_average("EXRET", list(range(12)), exret_avg_scale),
            SIGMA=pl.when(pl.col("has_daily")).then(
                pl.coalesce("SIGMA", _distress_cross_section_mean("SIGMA"))
            ),
            **{
                c: pl.when(recent).then(pl.col(c).shift(1).over("gvkey", "us_rule", order_by="eom"))
                for c in ["MB", "TLMTA", "CASHMTA"]
            },
        )
        .select(
            "gvkey",
            "us_rule",
            "own_rule",
            "excntry",
            "eom",
            "id",
            "datadate",
            "stale",
            "NIMTAAVG",
            "TLMTA",
            "EXRETAVG",
            "SIGMA",
            "RSIZE",
            "CASHMTA",
            "MB",
            "PRICE",
        )
    )


def _distress_score(inputs: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        Winsorize and score the distress inputs (_distress_inputs).
    Steps:
        1) Per (excntry, eom), the DISTRESS_WINSOR percentiles of every input except PRICE
           over the firms' own-rule rows (the equiprobable quantile, SQL's QUANTILE_DISC as in
           Stambaugh and Yuan's code); a
           bound needs DISTRESS_MIN_STOCKS values of that input. (country_breakpoints counts
           pool rows, not each input's non-null values, so it cannot give these bounds.)
        2) Clip each input to its bounds; keep rows with every input and every bound.
        3) distress = DISTRESS_BETAS["intercept"] + sum of DISTRESS_BETAS[input] * input.
    Output:
        Eager [gvkey, us_rule, eom, id, datadate, stale, distress].
    """
    winsorized = ["NIMTAAVG", "TLMTA", "EXRETAVG", "SIGMA", "RSIZE", "CASHMTA", "MB"]
    by = ["excntry", "eom"]

    own = {c: pl.col(c).filter("own_rule") for c in winsorized}
    bounds = {
        f"{c}_{b}": pl.when(own[c].count().over(by) >= DISTRESS_MIN_STOCKS).then(
            own[c].quantile(q, "equiprobable").over(by)
        )
        for c in winsorized
        for b, q in zip(("lo", "hi"), DISTRESS_WINSOR, strict=True)
    }
    return (
        inputs.with_columns(**bounds)
        .filter(pl.all_horizontal(pl.col([*winsorized, "PRICE", *bounds]).is_not_null()))
        .select(
            "gvkey",
            "us_rule",
            "eom",
            "id",
            "datadate",
            "stale",
            distress=pl.lit(DISTRESS_BETAS["intercept"])
            + pl.sum_horizontal(
                [
                    DISTRESS_BETAS[c] * pl.col(c).clip(pl.col(f"{c}_lo"), pl.col(f"{c}_hi"))
                    for c in winsorized
                ]
                + [DISTRESS_BETAS["PRICE"] * pl.col("PRICE")]
            ),
        )
    )


@measure_time
def compute_distress(paths: DataPaths) -> None:
    """
    Description:
        Campbell, Hilscher and Szilagyi (2008) distress score as Stambaugh and Yuan (2017)
        compute it, per security-month: the firm's accounting inputs on announcement timing
        under the rule of the security's country (global_filer_fallback for a US security
        without CRSP data), its primary security's market data.
    Steps:
        1) Market inputs per (gvkey, eom) from the firm's primary security against the S&P 500
           (CRSP msp500; _distress_market_inputs), SIGMA from its daily returns
           (_distress_sigma).
        2) Accounting inputs NIMTA, TLMTA, CASHMTA and MB per report (qchars_world *_qitem,
           achars_world) in the months each is in force under both rules
           (_report_windows_by_rule).
        3) A firm is scored under each rule it needs, the ex-US rule and, if it has a US
           security, the US rule; the cross-sectional fills and winsorization bounds use only
           its own-rule row (own_rule: the rule of its primary security's country). Average,
           fill and lag (_distress_inputs); winsorize and score (_distress_score); drop the
           months past the report's staleness cap.
        4) Each world_msf security-month takes the score of its gvkey under its own rule, or
           the ex-US score (global_filer_fallback); the report and market security come with
           the score.
    Output:
        interim/distress.parquet [id, eom, distress, distress_datadate, distress_market_id]:
        the report in force and the security whose market data the score uses.
    """
    names = {c: c.removeprefix("chs_").upper() for c in DISTRESS_ACC_INPUTS}
    reports = pl.concat(
        [
            pl.scan_parquet(paths.interim_dir / file).select(
                pl.col("gvkey").cast(pl.Utf8),
                "datadate",
                "public_date",
                "source",
                quarterly=pl.lit(quarterly),
                **{n: pl.col(f"{i}{suffix}") for i, n in names.items()},
            )
            for file, suffix, quarterly in [
                ("qchars_world.parquet", "_qitem", True),
                ("achars_world.parquet", "", False),
            ]
        ]
    )
    msf = pl.scan_parquet(paths.interim_dir / "world_msf.parquet").filter(
        pl.col("gvkey").is_not_null()
    )
    us = (pl.col("excntry") == US_EXCNTRY).fill_null(False)
    gvkey = pl.col("gvkey").cast(pl.Utf8)
    firm_rules = (
        _expand_to_rules(load_security_gvkeys(paths).filter(pl.col("gvkey").is_not_null()))
        .select("gvkey", "us_rule")
        .unique()
    )
    acc = _report_windows_by_rule(paths, reports, list(names.values()))
    market = (
        _distress_market_inputs(
            msf, pl.scan_parquet(paths.raw_tables_dir / "crsp_a_indexes_msp500.parquet")
        )
        .with_columns(pl.col("gvkey").cast(pl.Utf8))
        .join(firm_rules, on="gvkey")
        .with_columns(own_rule=pl.col("us_rule") == us)
        .join(acc, on=["gvkey", "us_rule", "eom"], how="left")
        .collect()
    )
    sigma = (
        _distress_sigma(pl.scan_parquet(paths.interim_dir / "world_dsf.parquet"))
        .join(market.lazy().select("id").unique(), on="id")
        .collect(engine="streaming")
    )
    report_cols = ["distress", "distress_datadate", "distress_market_id"]
    score_by_rule = (
        _distress_score(_distress_inputs(market, sigma))
        .filter(~pl.col("stale").fill_null(False))
        .select(
            "gvkey",
            "us_rule",
            "eom",
            "distress",
            distress_datadate="datadate",
            distress_market_id="id",
        )
        .lazy()
    )
    global_filer = market.filter(~pl.col("us_rule")).select(
        "gvkey", "eom", global_filer=(pl.col("source") != "NA").fill_null(False)
    )
    has_us_score = pl.col("us") & pl.col("distress").is_not_null()
    (
        msf.select("id", "eom", gvkey, us=us, crsp=pl.col("source_crsp") == 1)
        .join(global_filer.lazy(), on=["gvkey", "eom"], how="left")
        .join(score_by_rule.filter("us_rule").drop("us_rule"), on=["gvkey", "eom"], how="left")
        .join(
            score_by_rule.filter(~pl.col("us_rule")).drop("us_rule"),
            on=["gvkey", "eom"],
            how="left",
            suffix="_ex_us",
        )
        .select(
            "id",
            "eom",
            distress=global_filer_fallback("distress", "distress_ex_us", 1.0),
            **{c: pl.when(has_us_score).then(c).otherwise(f"{c}_ex_us") for c in report_cols[1:]},
        )
        .filter(pl.col("distress").is_not_null())
    ).sink_parquet(paths.interim_dir / "distress.parquet")


def seasonality(data, ret_x, start_year, end_year):
    """
    Description:
        Seasonality features: average annual-month and non-annual-month returns over a horizon.

    Steps:
        1) Sum shifted returns over all months in [start_year−1, end_year] and over the annual month series.
        2) For rows with sufficient history, compute seas_{start}_{end}an and seas_{start}_{end}na as means.
        3) Keep NULL otherwise.

    Output:
        DataFrame with two seasonal return columns.
    """
    all_r = pl.lit(0.0)
    ann_r = pl.lit(0.0)
    for i in range((start_year - 1) * 12, (end_year * 12)):
        all_r += col(ret_x).shift(i)
    for i in range((start_year * 12 - 1), (end_year * 12), 12):
        ann_r += col(ret_x).shift(i)
    c1 = col("count") >= (end_year * 12)
    seas_an_exp = ann_r / len(range((start_year * 12 - 1), (end_year * 12), 12))
    seas_na_exp = (all_r - ann_r) / (
        len(range((start_year - 1) * 12, (end_year * 12)))
        - len(range((start_year * 12 - 1), (end_year * 12), 12))
    )
    data = data.sort(["id", "eom"]).with_columns(
        [
            pl.when(c1)
            .then(seas_an_exp)
            .otherwise(fl_none())
            .alias(f"seas_{start_year}_{end_year}an"),
            pl.when(c1)
            .then(seas_na_exp)
            .otherwise(fl_none())
            .alias(f"seas_{start_year}_{end_year}na"),
        ]
    )
    return data


def mom_rev_cols(i, j):
    """
    Description:
        Momentum/reversal feature: return between months j and i using RI (return index).

    Steps:
        1) Require ri_x at lag j > 0, count > j, and ret_x at lag i exists.
        2) Compute ri_x.shift(i)/ri_x.shift(j) − 1.

    Output:
        Polars expression named 'ret_{j}_{i}'.
    """

    c1 = col("ri_x").shift(j) != 0
    c2 = col("count") > j
    c3 = (col("ret_x").shift(i)).is_not_null()
    return (
        pl.when(c1 & c2 & c3)
        .then(col("ri_x").shift(i) / col("ri_x").shift(j) - 1)
        .otherwise(fl_none())
    ).alias(f"ret_{j}_{i}")


def chcsho_cols(i):
    """
    Description:
        Share change over i months from an auxiliary column (e.g., shares outstanding).

    Steps:
        1) Require aux_lag_i ≠ 0 and count > i.
        2) Compute aux/aux.shift(i) − 1.

    Output:
        Polars expression 'chcsho_{i}m'.
    """
    c1 = col("aux").shift(i) != 0
    c2 = col("count") > i
    return (pl.when(c1 & c2).then(col("aux") / col("aux").shift(i) - 1).otherwise(fl_none())).alias(
        f"chcsho_{i}m"
    )


def eqnpo_cols(lag):
    """
    Description:
        Equity net payout over lag months: log growth of RI minus log growth of ME.

    Steps:
        1) Require ri and me positive now and at lag; count > lag.
        2) Compute ln(ri/ri_lag) − ln(me/me_lag).

    Output:
        Polars expression 'eqnpo_{lag}m'.
    """
    c1 = (col("ri") > 0) & (col("ri").shift(lag) > 0)
    c2 = (col("me") > 0) & (col("me").shift(lag) > 0)
    c3 = col("count") > lag
    eqnpo_col_exp = (col("ri") / col("ri").shift(lag)).log() - (
        col("me") / col("me").shift(lag)
    ).log()
    return (pl.when(c1 & c2 & c3).then(eqnpo_col_exp).otherwise(fl_none())).alias(f"eqnpo_{lag}m")


def div_cols(i, spc=False):
    """
    Description:
        Rolling dividend-to-market-equity over i months (optionally special series).

    Steps:
        1) Base div var = 'div' or 'divspc'. Use monthly div1m_me, rolling-summed to horizon i.
        2) Return rolling_sum(div1m_me, i) / me when count ≥ i and me ≠ 0.

    Output:
        Polars expression '{div|divspc}{i}m_me'.
    """

    div_var = "div" if (not spc) else "divspc"
    num = (
        col(f"{div_var}1m_me")
        if (i == 1)
        else col(f"{div_var}1m_me").rolling_sum(window_size=i, min_samples=1).over("id")
    )
    return (
        pl.when((col("count") >= i) & (col("me") != 0)).then(num / col("me")).otherwise(fl_none())
    ).alias(f"{div_var}{i}m_me")


@measure_time
def market_chars_monthly(paths: DataPaths, data_path, market_ret_path, local_currency=False):
    """
    Description:
        Build monthly market characteristics per security: dividends, issuance, momentum/reversal, seasonality.

    Steps:
        1) Read stock panel and join country market returns; pick ret_x (local vs USD).
        2) Create complete monthly range per id; compute cumulative indices (ri, ri_x), counts, and missing-return mask.
        3) Zero-out dividend artifacts near 0; derive:
        - Dividend-to-ME (regular/special) over horizons
        - Equity net payout (eqnpo), share change (chcsho)
        - Momentum/reversal ret_{j}_{i}
        - Seasonality windows via helper.
        4) Select/id-sort final feature set.

    Output:
        Writes 'market_chars_m.parquet' with [id, eom, market_equity, div*, eqnpo*, chcsho*, ret_*, seas_*].
    """
    div_range = [1, 3, 6, 12]  # [1,3,6,12,24,36]
    div_spc_range = [1, 12]
    chcsho_lags = [1, 3, 6, 12]
    eqnpo_lags = [1, 3, 6, 12, 60]
    mom_rev_lags = [
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 3],
        [0, 6],
        [1, 6],
        [0, 9],
        [1, 9],
        [0, 12],
        [1, 12],
        [7, 12],
        [1, 18],
        [1, 24],
        [12, 24],
        [1, 36],
        [12, 36],
        [12, 48],
        [1, 48],
        [1, 60],
        [12, 60],
        [36, 60],
    ]
    ret_var = "ret_local" if local_currency else "ret"
    market_ret = pl.scan_parquet(market_ret_path)
    data = (
        pl.scan_parquet(data_path)
        .join(market_ret, how="left", on=["excntry", "eom"])
        .with_columns(col(ret_var).alias("ret_x"))
        # No need to compute ret_zero because it's not used in the final output
    )
    __stock_coverage = (
        data.group_by("id")
        .agg(start_date=pl.min("eom"), end_date=pl.max("eom"))
        .sort(["id", "start_date"])
    )
    __full_range = expand(__stock_coverage, ["id"], "start_date", "end_date", "month", "eom")
    data = (
        __full_range.join(data, how="left", on=["id", "eom"])
        .sort(["id", "eom"])
        .with_columns(
            ri=((1 + pl.coalesce(["ret", 0])).cum_prod()).over("id"),
            ri_x=((1 + pl.coalesce(["ret_x", 0])).cum_prod()).over("id"),
            count=(col("id").cum_count()).over("id"),
            ret_miss=pl.when((col("ret_x").is_not_null()) & (col("ret_lag_dif") == 1))
            .then(pl.lit(0))
            .otherwise(pl.lit(1)),
        )
        .with_columns(
            [
                pl.when(col("ret_miss") == 1).then(fl_none()).otherwise(i).alias(i)
                for i in ["ret_x", "ret", "ret_local", "ret_exc", "mkt_vw_exc"]
            ]
        )
        .unique(["id", "eom"])
        .with_columns(
            market_equity=col("me"),
            div1m_me=col("div_tot") * col("shares"),
            divspc1m_me=col("div_spc") * col("shares"),
            aux=col("shares") * col("adjfct"),
        )
        .sort(["id", "eom"])
        .with_columns(
            [div_cols(i, spc=False) for i in div_range]
            + [div_cols(i, spc=True) for i in div_spc_range]
            + [eqnpo_cols(i) for i in eqnpo_lags]
            + [chcsho_cols(i) for i in chcsho_lags]
            + [mom_rev_cols(i, j) for i, j in mom_rev_lags]
        )
    )
    for i in [[1, 1], [2, 5], [6, 10], [11, 15], [16, 20]]:
        data = seasonality(data, "ret_x", i[0], i[1])
    data = (
        data.with_columns(
            [
                pl.when(col(var) < 1e-5).then(0.0).otherwise(col(var)).alias(var)
                for var in data.collect_schema().names()
                if var.startswith("div") and var.endswith("me")
            ]
        )
        .with_columns(
            [
                pl.when(col(var).abs() < 1e-5).then(0.0).otherwise(col(var)).alias(var)
                for var in data.collect_schema().names()
                if var.startswith("eqnpo")
            ]
        )
        .select(
            [
                "id",
                "eom",
                "market_equity",
                col("^div.*me$"),
                col("^eqnpo.*$"),
                col("^chcsho.*$"),
                col(r"^ret_\d+_\d+$"),
                col("^seas.*$"),
            ]
        )
        .sort(["id", "eom"])
    )

    # In-memory: the streaming engine runs each of seasonality()'s ~260 shift() terms as its own node
    # and is about 3x slower here.
    data.collect(engine="in-memory").write_parquet(paths.interim_dir / "market_chars_m.parquet")


@measure_time
def firm_age(paths: DataPaths, data_path):
    """
    Description:
        Compute firm age in months using earliest of CRSP, Compustat accounting, or Compustat returns dates.

    Steps:
        1) Read identifiers/dates in place with DuckDB; get earliest dates per gvkey/permco.
        2) Join earliest sources to each (id, eom); also get first observed eom per id.
        3) Age = months between eom and min(first_obs, first_alt). Write result.

    Output:
        'firm_age.parquet' with [id, eom, age].
    """
    data = Path(data_path).as_posix()
    secm = (paths.raw_tables_dir / "comp_secm.parquet").as_posix()
    g_secd = (paths.raw_tables_dir / "comp_g_secd.parquet").as_posix()
    funda = (paths.raw_tables_dir / "comp_funda.parquet").as_posix()
    g_funda = (paths.raw_tables_dir / "comp_g_funda.parquet").as_posix()
    crsp_msf = (paths.interim_dir / "raw_data_dfs" / "crsp_msf_v2_aug.parquet").as_posix()
    out = (paths.interim_dir / "firm_age.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"""
        COPY (
            WITH comp_ret_age AS (
                SELECT gvkey, make_date(year(MIN(datadate)) - 1, 12, 31) AS comp_ret_first
                FROM (
                    SELECT gvkey, datadate FROM read_parquet('{secm}')
                    UNION ALL
                    SELECT gvkey, datadate FROM read_parquet('{g_secd}') WHERE monthend = 1
                )
                GROUP BY gvkey
            ),
            comp_acc_age AS (
                SELECT gvkey, make_date(year(MIN(datadate)) - 1, 12, 31) AS comp_acc_first
                FROM (
                    SELECT gvkey, datadate FROM read_parquet('{funda}')
                    UNION ALL
                    SELECT gvkey, datadate FROM read_parquet('{g_funda}')
                )
                GROUP BY gvkey
            ),
            crsp_age AS (
                SELECT permco, MIN(mthcaldt) AS crsp_first
                FROM read_parquet('{crsp_msf}')
                GROUP BY permco
            ),
            age1 AS (
                SELECT
                    a.id,
                    a.eom,
                    LEAST(b.crsp_first, c.comp_acc_first, d.comp_ret_first) AS first_obs
                FROM read_parquet('{data}') AS a
                LEFT JOIN crsp_age AS b ON a.permco = b.permco
                LEFT JOIN comp_acc_age AS c ON a.gvkey = c.gvkey
                LEFT JOIN comp_ret_age AS d ON a.gvkey = d.gvkey
            ),
            age2 AS (
                SELECT *, MIN(eom) OVER (PARTITION BY id) AS first_alt
                FROM age1
            )
            SELECT
                id, eom,
                (DATE_PART('year', eom) - DATE_PART('year', LEAST(first_obs, first_alt))) * 12 +
                (DATE_PART('month', eom) - DATE_PART('month', LEAST(first_obs, first_alt))) AS age
            FROM age2
            ORDER BY id, eom
        ) TO '{out}' (FORMAT PARQUET)
        """)


def char_pf_rets():
    """
    Description:
        Helper expressions for Fama–French-style factor composites.

    Steps:
        1) lms = average(high) − average(low) across size buckets.
        2) smb = average(smalls) − average(bigs) across char terciles.

    Output:
        List of Polars expressions: [lms, smb].
    """
    lms = (
        (col("small_high") + col("big_high")) / 2 - (col("small_low") + col("big_low")) / 2
    ).alias("lms")
    smb = (
        (col("small_high") + col("small_mid") + col("small_low")) / 3
        - (col("big_high") + col("big_mid") + col("big_low")) / 3
    ).alias("smb")
    return [lms, smb]


def country_breakpoints(
    df: pl.DataFrame | pl.LazyFrame,
    specs: list[tuple[str, float, str]],
    *,
    group_keys: list[str],
    min_stocks: int | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """
    Description:
        Per-`group_keys` QUANTILE_DISC breakpoints over every row of df: the caller
        keeps only its breakpoint pool. specs = [(col, quantile, alias)]. When
        min_stocks is given, groups with fewer rows are dropped.
    Steps:
        1) Keep the group keys and the columns the specs read.
        2) One Polars SQL aggregation per group, with HAVING COUNT(*) >= min_stocks
           when min_stocks is given.
    Output:
        [*group_keys, <alias> ...], one row per group, eager or lazy as df.
    """
    breaks_sql = ", ".join(f"QUANTILE_DISC({c}, {q}) AS {a}" for c, q, a in specs)
    cols = list(dict.fromkeys(c for c, _, _ in specs))
    gk = ", ".join(group_keys)
    having = "" if min_stocks is None else f" HAVING COUNT(*) >= {min_stocks}"
    return df.select(*group_keys, *cols).sql(
        f"SELECT {gk}, {breaks_sql} FROM self GROUP BY {gk}{having}"
    )


def sort_ff_style(char, min_stocks_bp, min_stocks_pf, date_col, data, sf):
    """
    Description:
        FF-style triple-sort by size and a characteristic within country-month, then compute portfolio returns.

    Steps:
        1) Filter eligible stocks (US vs ex-US rules) with available {char}_l.
        2) Compute country breakpoints (30/70) for {char}_l; assign char_pf ∈ {low,mid,high}.
        3) Form size×char portfolios with ME weights; require min stocks.
        4) Join with returns; aggregate to value-weighted ret_exc per (excntry, size_pf, char_pf, date).
        5) Pivot to columns and derive lms/smb composites.

    Output:
        Tidy DataFrame with per-country portfolio returns and composites for the characteristic.
    """
    # print(f"Executing sort_ff_style for {char}", flush=True)
    c1 = (
        ((col("size_grp_l").is_in(["small", "large", "mega"])) & (col("excntry_l") != "USA"))
        | (((col("crsp_nyse_l") == 1) | (col("comp_exchg_l") == 11)) & (col("excntry_l") == "USA"))
    ) & col(f"{char}_l").is_not_null()
    char_pf_exp = (
        pl.when(col(f"{char}_l") >= col("bp_p70"))
        .then(pl.lit("high"))
        .when(col(f"{char}_l") >= col("bp_p30"))
        .then(pl.lit("mid"))
        .otherwise(pl.lit("low"))
    ).alias("char_pf")
    bp_stocks = country_breakpoints(
        data.filter(c1),
        [(f"{char}_l", 0.3, "bp_p30"), (f"{char}_l", 0.7, "bp_p70")],
        group_keys=["excntry_l", "eom"],
        min_stocks=min_stocks_bp,
    )
    data = (
        data.join(bp_stocks, how="inner", on=["excntry_l", "eom"])
        .filter((col(f"{char}_l").is_not_null()) & (col("size_pf") != ""))
        .select(
            ["excntry_l", "id", "eom", "size_pf", "me_l", "be_me_l", char_pf_exp]
        )  # This select doesn't impact performance but it helps in debugging
        .group_by(["excntry_l", "size_pf", "char_pf", "eom"])
        .agg(id=col("id"), w=col("me_l") / pl.sum("me_l"), n=pl.len())
        .filter(col("n") >= min_stocks_pf)
        .drop("n")
        .explode(["id", "w"])
    )
    returns = sf.join(
        data,
        how="inner",
        left_on=["id", "eom", "excntry"],
        right_on=["id", "eom", "excntry_l"],
    )
    returns = (
        returns.with_columns(ret_exc=col("ret_exc") * col("w"))
        .group_by(["excntry", "size_pf", "char_pf", date_col])
        .agg(ret_exc=pl.sum("ret_exc"))
        .with_columns(
            characteristic=pl.lit(char),
            combined_pf=(col("size_pf") + "_" + col("char_pf")),
        )
        .collect()
        .pivot(values="ret_exc", index=["excntry", date_col], on="combined_pf")
        .select(["excntry", date_col, *char_pf_rets()])
        .sort(["excntry", date_col])
    )
    return returns


@measure_time
def ap_factors(
    paths: DataPaths,
    output_path,
    freq,
    sf_path,
    mchars_path,
    mkt_path,
    min_stocks_bp,
    min_stocks_pf,
    lower: float = 0.001,
    upper: float = 0.999,
):
    """
    Description:
        Build AP-style factor panels (FF HML/SMB and HXZ INV/ROE/SMB) by country and month (or day).

    Steps:
        1) Load security returns; winsorize ret_exc by eom at configurable percentile bounds.
        2) Load market characteristics; lag key vars 1 period with continuity guard; filter to eligible stocks.
        3) Size-bucket each stock; run FF-style sorts for BE/ME, asset growth, and ROE.
        4) Compose factors: mktrf from market file; HML/SMB (FF); INV/ROE/SMB (HXZ).
        5) Join and write factors to output_path.

    Output:
        Parquet factor file with columns: [excntry, date/eom, mktrf, hml, smb_ff, inv, roe, smb_hxz].
    """
    # `paths` is retained for the path-explicit convention but not used here:
    # all inputs and the output are passed as fully-formed absolute paths.
    date_col = "eom" if freq == "m" else "date"
    sf_cond = (col("ret_lag_dif") == 1) if freq == "m" else (col("ret_lag_dif") <= 5)
    lag_vars = [
        "comp_exchg",
        "crsp_nyse",
        "exch_main",
        "obs_main",
        "common",
        "primary_sec",
        "excntry",
        "size_grp",
        "me",
        "be_me",
        "at_gr1",
        "niq_be",
    ]

    # print(f"Executing AP factors with frequency {freq}", flush=True)

    world_sf1 = (
        pl.scan_parquet(sf_path)
        .filter(sf_cond & col("ret_exc").is_not_null())
        .select(["excntry", "id", "eom", "date", "ret_exc"])
    )
    # CTE+JOIN because Polars SQL doesn't support WINDOW with QUANTILE_DISC;
    # prep_data_factor_regs uses OVER() window functions via DuckDB instead.
    world_sf2 = world_sf1.sql(f"""
        WITH bounds AS (
            SELECT
                eom,
                QUANTILE_DISC(ret_exc, {lower}) AS low,
                QUANTILE_DISC(ret_exc, {upper}) AS high
            FROM self
            GROUP BY eom
        )
        SELECT
            excntry, id, self.eom, date,
            GREATEST(low, LEAST(ret_exc, high)) AS ret_exc
        FROM self
        LEFT JOIN bounds
        USING (eom)
    """)

    base = (
        pl.scan_parquet(mchars_path)
        .sort(["id", "eom"])
        .with_columns(
            [col(i).shift(1).over(["id", "source_crsp"]).alias(i + "_l") for i in lag_vars]
        )
        .sort(["id", "eom"])
        .with_columns(
            [
                pl.when(
                    (
                        12 * (col("eom").dt.year() - col("eom").shift(1).dt.year())
                        + (col("eom").dt.month() - col("eom").shift(1).dt.month()).cast(pl.Int32)
                    ).over("id")
                    != 1
                )
                .then(pl.lit(None))
                .otherwise(i + "_l")
                .alias(i + "_l")
                for i in lag_vars
            ]
        )
        .filter(
            (col("obs_main_l") == 1)
            & (col("exch_main_l") == 1)
            & (col("common_l") == 1)
            & (col("primary_sec_l") == 1)
            & (col("ret_lag_dif") == 1)
            & col("me_l").is_not_null()
        )
        .with_columns(
            size_pf=(
                pl.when(col("size_grp_l").is_null())
                .then(pl.lit(""))
                .when(col("size_grp_l").is_in(["large", "mega"]))
                .then(pl.lit("big"))
                .otherwise(pl.lit("small"))
            )
        )
    )

    ff = sort_ff_style("be_me", min_stocks_bp, min_stocks_pf, date_col, base, world_sf2).rename(
        {"lms": "hml", "smb": "smb_ff"}
    )
    asset_growth = sort_ff_style(
        "at_gr1", min_stocks_bp, min_stocks_pf, date_col, base, world_sf2
    ).rename({"lms": "at_gr1_lms", "smb": "at_gr1_smb"})
    roeq = sort_ff_style("niq_be", min_stocks_bp, min_stocks_pf, date_col, base, world_sf2).rename(
        {"lms": "niq_be_lms", "smb": "niq_be_smb"}
    )
    hxz = asset_growth.join(roeq, how="left", on=["excntry", date_col]).select(
        [
            "excntry",
            date_col,
            (-1 * col("at_gr1_lms")).alias("inv"),
            col("niq_be_lms").alias("roe"),
            ((col("at_gr1_smb") + col("niq_be_smb")) / 2).alias("smb_hxz"),
        ]
    )

    output = (
        pl.scan_parquet(mkt_path)
        .select(["excntry", date_col, col("mkt_vw_exc").alias("mktrf")])
        .collect()
        .join(ff, how="left", on=["excntry", date_col])
        .join(hxz, how="left", on=["excntry", date_col])
    )
    output.write_parquet(output_path)


def prep_data_factor_regs(
    paths: DataPaths, data_path, fcts_path, lower: float = 0.001, upper: float = 0.999
):
    """
    Description:
        Prepare monthly panel for factor regressions (join data with factors, filter, winsorize).

    Steps:
        1) Create __msf1: join msf with factors on (excntry, eom); keep ret, ret_exc,
           mktrf, hml, smb_ff and valid monthly obs. Raw ``ret`` is retained so
           rolling CAPM / factor-reg stats can apply the constant-return guard.
        2) Add integer date (aux_date) and cast id_int.
        3) Winsorize ret_exc by eom at configurable percentile bounds into __msf2.

    Output:
        DuckDB connection containing tables '__msf2' (ready for rolling regs).
    """

    (paths.interim_dir / "aux_factor_regs.ddb").unlink(missing_ok=True)
    con = _duckdb_connect(paths, paths.interim_dir / "aux_factor_regs.ddb")

    data_path_posix = Path(data_path).as_posix()
    fcts_path_posix = Path(fcts_path).as_posix()
    con.execute(f"""
    CREATE OR REPLACE VIEW data_msf AS
    SELECT *
    FROM read_parquet('{data_path_posix}');

    CREATE OR REPLACE VIEW fcts AS
    SELECT *
    FROM read_parquet('{fcts_path_posix}');

    CREATE OR REPLACE TABLE __msf2 AS
    WITH __msf1 AS (
    SELECT
        a.id,
        CAST(a.id AS INTEGER) AS id_int,
        a.eom,
        a.ret,
        a.ret_exc,
        a.ret_lag_dif,
        b.mktrf,
        b.hml,
        b.smb_ff,
        CAST(
            (EXTRACT(year FROM a.eom) * 12
             + EXTRACT(month FROM a.eom)
            )
          AS INTEGER) AS aux_date

    FROM data_msf AS a
    LEFT JOIN fcts AS b
      ON a.excntry = b.excntry
     AND a.eom     = b.eom
    WHERE
        a.ret_local <> 0
        AND a.ret_exc   IS NOT NULL
        AND a.ret_lag_dif = 1
        AND b.mktrf    IS NOT NULL
    )
    SELECT
        id, id_int, eom, ret, ret_lag_dif, mktrf, hml, smb_ff, aux_date,
        GREATEST(
            QUANTILE_DISC(ret_exc, {lower}) OVER w,
            LEAST(
                ret_exc,
                QUANTILE_DISC(ret_exc, {upper}) OVER w
            )
        ) AS ret_exc
    FROM __msf1
    WINDOW w AS (PARTITION BY eom);
    """)
    return con


@measure_time
def market_beta(paths: DataPaths, output_path, data_path, fcts_path, __n, __min):
    """
    Description:
        Estimate rolling CAPM betas and idiosyncratic vol for each stock.

    Steps:
        1) Prep data via prep_data_factor_regs; load '__msf2' lazily.
        2) Generate staggered window specs; run process_window(..., 'capm') per window.
        3) Map back to ids/dates; select beta_{__n}m and ivol_capm_{__n}m; sort.

    Output:
        Parquet at output_path with [id, eom, beta_{__n}m, ivol_capm_{__n}m].
    """
    with prep_data_factor_regs(paths, data_path, fcts_path) as con:
        base_data = con.table("__msf2").pl().lazy()
        df = pl.concat(
            [process_window(base_data, w, "capm", __n, __min) for w in gen_aux_windows(__n)]
        ).collect()
        ids = con.sql("SELECT DISTINCT id, id_int FROM __msf2").pl()
        dates = (
            con.sql("SELECT DISTINCT aux_date, eom FROM __msf2")
            .pl()
            .with_columns(col("aux_date").cast(pl.Int32))
        )
    res = (
        df.with_columns(col("aux_date").cast(pl.Int32))
        .join(ids, how="inner", on="id_int")
        .join(dates, how="inner", on="aux_date")
        .select(
            [
                "id",
                "eom",
                col("^beta.*$").alias(f"beta_{__n}m"),
                col("^ivol.*$").alias(f"ivol_capm_{__n}m"),
            ]
        )
        .sort(["id", "eom"])
    )
    res.write_parquet(output_path)


@measure_time
def residual_momentum(paths: DataPaths, output_path, data_path, fcts_path, __n, __min, incl, skip):
    """
    Description:
        Compute residual momentum from FF3 regressions with rolling windows and skip/inclusion rules.

    Steps:
        1) Prep '__msf2'; build window specs; run process_window(..., 'res_mom', __n, __min, incl, skip).
        2) Join back ids/dates and keep resff3_{incl}_{skip}; sort.

    Output:
        Parquet at ``paths.interim_dir / f"{output_path}_{incl}_{skip}.parquet"``
        with [id, eom, resff3_{incl}_{skip}]. Note: ``output_path`` is used
        as a *stem*, not a full path — the parameter name is a holdover from
        the pre-refactor signature.
    """
    with prep_data_factor_regs(paths, data_path, fcts_path) as con:
        base_data = con.table("__msf2").pl().lazy()
        df = pl.concat(
            [
                process_window(base_data, w, "res_mom", __n, __min, incl, skip)
                for w in gen_aux_windows(__n)
            ]
        ).collect()
        ids = con.sql("SELECT DISTINCT id, id_int FROM __msf2").pl()
        dates = (
            con.sql("SELECT DISTINCT aux_date, eom FROM __msf2")
            .pl()
            .with_columns(col("aux_date").cast(pl.Int32))
        )
    res = (
        df.with_columns(col("aux_date").cast(pl.Int32))
        .join(ids, how="inner", on="id_int")
        .join(dates, how="inner", on="aux_date")
        .select(["id", "eom", f"resff3_{incl}_{skip}"])
        .sort(["id", "eom"])
    )
    res.write_parquet(paths.interim_dir / f"{output_path}_{incl}_{skip}.parquet")


def zero_obs_gate_ok() -> pl.Expr:
    """
    Description:
        Source-conditional quality screen for months with many zero local-return days.

    Steps:
        1) CRSP-sourced rows (source_crsp == 1) always pass.
        2) Compustat rows pass only when zero_obs < 10.

    Output:
        Boolean Polars expression usable in .filter().
    """
    return (pl.col("source_crsp") == 1) | (pl.col("zero_obs") < 10)


@measure_time
def prepare_daily(paths: DataPaths, data_path, fcts_path):
    """
    Description:
        Build daily dataset: align returns with factors and create helpers.

    Steps:
        1) Join daily stock data with daily factors; filter rows with mktrf.
        2) Create zero_obs flags per (id,eom); cap returns to lag ≤14 days; compute prc_adj.
        3) Write dsf1.parquet and id_int_key.parquet.
        4) Build market lead/lag series per day (dropping null mktrf) and write mkt_lead_lag.parquet.
        5) Build 3-day rolling sums for stock and market excess returns; filter to non-null
           sums and zero_obs_gate_ok(); keep raw ``ret`` for constant-window guards;
           write corr_data.parquet.

    Output:
        Parquets: dsf1.parquet, id_int_key.parquet, mkt_lead_lag.parquet, corr_data.parquet.
    """
    data = pl.scan_parquet(data_path)
    fcts = pl.scan_parquet(fcts_path)
    dsf1 = (
        data.select(
            [
                "excntry",
                "id",
                "source_crsp",
                "date",
                "eom",
                "prc",
                "adjfct",
                "ret",
                "ret_exc",
                "dolvol",
                "shares",
                "tvol",
                "ret_lag_dif",
                "ret_local",
            ]
        )
        .join(fcts, how="left", on=["excntry", "date"])
        .filter(col("mktrf").is_not_null())
        .with_columns(
            zero_obs=pl.when(col("ret_local") == 0).then(1).otherwise(0),
            id_int=pl.col("id").rank(method="min").cast(pl.Int64),
        )
        .with_columns(
            zero_obs=pl.sum("zero_obs").over(["id_int", "eom"]),
            ret_exc=pl.when(col("ret_lag_dif") <= 14).then(col("ret_exc")).otherwise(fl_none()),
            ret=pl.when(col("ret_lag_dif") <= 14).then(col("ret")).otherwise(fl_none()),
            dolvol_d=col("dolvol"),
            prc_adj=safe_div("prc", "adjfct", "prc_adj"),
        )
        .drop(["ret_lag_dif", "ret_local", "adjfct", "prc", "dolvol"])
        .sort(["id_int", "date"])
    )
    dsf1.collect().write_parquet(paths.interim_dir / "dsf1.parquet")

    id_int_key = (
        pl.scan_parquet(paths.interim_dir / "dsf1.parquet").select(["id", "id_int"]).unique()
    )
    id_int_key.collect().write_parquet(paths.interim_dir / "id_int_key.parquet")

    mkt_lead_lag = (
        fcts.select(["excntry", "date", "mktrf", col("date").dt.month_end().alias("eom")])
        .filter(col("mktrf").is_not_null())
        .sort(["excntry", "date"])
        .with_columns(
            mktrf_ld1=col("mktrf").shift(-1).over(["excntry", "eom"]),
            mktrf_lg1=col("mktrf").shift(1).over(["excntry"]),
        )
        .sort(["excntry", "date"])
    )
    mkt_lead_lag.collect().write_parquet(paths.interim_dir / "mkt_lead_lag.parquet")

    corr_data = (
        pl.scan_parquet(paths.interim_dir / "dsf1.parquet")
        .select(["ret_exc", "ret", "id_int", "date", "mktrf", "eom", "zero_obs", "source_crsp"])
        .sort(["id_int", "date"])
        .with_columns(
            ret_exc_3l=(col("ret_exc") + col("ret_exc").shift(1) + col("ret_exc").shift(2)).over(
                ["id_int"]
            ),
            mkt_exc_3l=(col("mktrf") + col("mktrf").shift(1) + col("mktrf").shift(2)).over(
                ["id_int"]
            ),
        )
        .filter(
            col("ret_exc_3l").is_not_null() & col("mkt_exc_3l").is_not_null() & zero_obs_gate_ok()
        )
        # Keep raw `ret` so mktcorr can guard on RF-immune constantness.
        .select(["id_int", "eom", "ret_exc_3l", "mkt_exc_3l", "ret"])
        .sort(["id_int", "eom"])
    )
    corr_data.collect().write_parquet(paths.interim_dir / "corr_data.parquet")


def impute_high_low(df):
    """
    Description:
        Clean/impute daily high/low prices using forward-filled anchors and logical bounds.

    Steps:
        1) Null out impossible HL (bid-ask flag, zero volume, nonpositive or equal HL).
        2) Initialize rolling anchors prc_low_r/prc_high_r; update when valid HL arrives.
        3) Forward-fill anchors; replace HL when price falls within anchor band or violates it; record hlreset reason.
        4) Null extreme spreads where high/low ratio > 8.

    Output:
        LazyFrame with corrected prc_low/prc_high (+ diagnostics).
    """

    sc1 = (
        (col("bidask") == 1)
        | (col("tvol") == 0)
        | (col("prc_low") <= 0)
        | (col("prc_high") <= 0)
        | (col("prc_low") == col("prc_high"))
    )
    sc2 = (col("prc_low") > 0) & (col("prc_high") > col("prc_low"))
    sc3 = (col("flag_replace")) & (
        (col("prc") >= col("prc_low_r")) & (col("prc") <= col("prc_high_r"))
        | (col("prc").is_null() & col("prc_low_r").is_null() & col("prc_high_r").is_null())
    )
    sc4 = (col("flag_replace")) & (col("prc") < col("prc_low_r"))
    sc5 = (col("flag_replace")) & (col("prc") > col("prc_high_r")).fill_null(True)
    sc6 = (col("prc_low") != 0) & (col("prc_high") / col("prc_low") > 8)
    df = (
        df.sort(["id", "date"])
        .with_columns(
            prc_low_in=col("prc_low"),
            prc_high_in=col("prc_high"),
            prc_high=pl.when(sc1).then(None).otherwise(col("prc_high")),
            prc_low=pl.when(sc1).then(None).otherwise(col("prc_low")),
            count=pl.cum_count("id").over("id"),
            hlreset=pl.lit(0),
        )
        .with_columns(
            prc_low_r=(pl.when(col("count") == 1).then(None).otherwise(col("prc_low"))),
            prc_high_r=(pl.when(col("count") == 1).then(None).otherwise(col("prc_high"))),
        )
        .with_columns(
            prc_low_r=(pl.when(sc2).then(col("prc_low")).otherwise(col("prc_low_r"))),
            prc_high_r=(pl.when(sc2).then(col("prc_high")).otherwise(col("prc_high_r"))),
        )
        .sort(["id", "date"])
        .with_columns(
            flag_replace=col("prc_low_r").is_null(),
            prc_low_r=col("prc_low_r").forward_fill().over("id"),
            prc_high_r=col("prc_high_r").forward_fill().over("id"),
        )
        .with_columns(
            prc_low=(
                pl.when(sc3)
                .then(col("prc_low_r"))
                .when(sc4)
                .then(col("prc"))
                .when(sc5)
                .then(col("prc_low_r") + (col("prc") - col("prc_high_r")))
                .otherwise(col("prc_low"))
            ),
            prc_high=(
                pl.when(sc3)
                .then(col("prc_high_r"))
                .when(sc4)
                .then(col("prc_high_r") - (col("prc_low_r") - col("prc")))
                .when(sc5)
                .then(col("prc"))
                .otherwise(col("prc_high"))
            ),
            hlreset=(
                pl.when(sc3)
                .then(pl.lit(1))
                .when(sc4)
                .then(pl.lit(2))
                .when(sc5)
                .then(pl.lit(3))
                .otherwise(col("hlreset"))
            ),
        )
        .with_columns(
            prc_low=pl.when(sc6).then(None).otherwise(col("prc_low")),
            prc_high=pl.when(sc6).then(None).otherwise(col("prc_high")),
        )
    )

    return df


def adjust_overnight_returns(df):
    """
    Description:
        Adjust today's HL using prior close if it lies outside today’s reported range.

    Steps:
        1) Add lagged HL and prior close (prc_l1).
        2) If prc_l1 < low: raise low to prc_l1 and shrink high by the gap; vice versa if prc_l1 > high.
        3) Build 2-day envelope: prc_high_2d = max(today_t, lag1), prc_low_2d = min(today_t, lag1).

    Output:
        LazyFrame with prc_low_t/prc_high_t and 2-day bounds (prc_low_2d/prc_high_2d).
    """
    sc1 = (col("prc_l1") < col("prc_low")) & (col("prc_l1") > 0)
    sc2 = (col("prc_l1") > col("prc_high")) & (col("prc_l1") > 0)
    df = (
        df.sort(["id", "date"])
        .with_columns(
            prc_low_t=col("prc_low"),
            prc_high_t=col("prc_high"),
            prc_low_l1=col("prc_low").shift(1).over("id"),
            prc_high_l1=col("prc_high").shift(1).over("id"),
            prc_l1=col("prc").shift(1).over("id"),
        )
        .with_columns(
            prc_high_t=pl.when(sc1)
            .then(col("prc_high") - (col("prc_low") - col("prc_l1")))
            .otherwise(col("prc_high_t")),
            prc_low_t=pl.when(sc1).then(col("prc_l1")).otherwise(col("prc_low_t")),
        )
        .with_columns(
            prc_high_t=pl.when(sc2).then(col("prc_l1")).otherwise(col("prc_high_t")),
            prc_low_t=pl.when(sc2)
            .then(col("prc_low") + (col("prc_l1") - col("prc_high")))
            .otherwise(col("prc_low_t")),
        )
        .with_columns(
            prc_high_2d=pl.max_horizontal("prc_high_t", "prc_high_l1"),
            prc_low_2d=pl.min_horizontal("prc_low_t", "prc_low_l1"),
        )
    )
    return df


def compute_bidask_spread(df, __min_obs):
    """
    Description:
        Compute daily bid-ask spread and HL-based volatility, then monthly-average.

    Steps:
        1) Derive beta, gamma from log HL ranges (today and 2-day); compute alpha.
        2) Map to spread and sigma; clamp negatives to 0.
        3) Group by (id, eom); take 21-day means; require ≥ __min_obs days.

    Output:
        LazyFrame with [id, eom, bidaskhl_21d, rvolhl_21d].
    """

    pi = 3.141592653589793
    k2 = sqrt(8 / pi)
    const = 3 - 2 * sqrt(2)
    df = (
        df.with_columns(
            beta=(
                pl.when((col("prc_low_t") > 0) & (col("prc_low_l1") > 0))
                .then(
                    ((col("prc_high_t") / col("prc_low_t")).log() ** 2)
                    + ((col("prc_high_l1") / col("prc_low_l1")).log() ** 2)
                )
                .otherwise(fl_none())
            ),
            gamma=pl.when(col("prc_low_2d") > 0)
            .then((col("prc_high_2d") / col("prc_low_2d")).log() ** 2)
            .otherwise(fl_none()),
        )
        .with_columns(
            alpha=((sqrt(2) - 1) * col("beta").sqrt()) / const - (col("gamma") / const).sqrt()
        )
        .with_columns(
            spread=2
            * (pl.lit(exp(1)).pow(col("alpha")) - 1)
            / (1 + pl.lit(exp(1)).pow(col("alpha"))),
            sigma=(((col("beta") / 2).sqrt() - col("beta").sqrt()) / (k2 * const))
            + (col("gamma") / (k2 * k2 * const)).sqrt(),
        )
        .with_columns(
            spread_0=pl.when(col("spread") < 0).then(pl.lit(0.0)).otherwise(col("spread")),
            sigma_0=pl.when(col("sigma") < 0).then(pl.lit(0.0)).otherwise(col("sigma")),
        )
        .group_by(["id", "eom"])
        .agg(
            bidaskhl_21d=pl.mean("spread_0"),
            rvolhl_21d=pl.mean("sigma_0"),
            count=pl.count("spread_0"),
        )
        .filter(col("count") > __min_obs)
        .drop("count")
        .sort(["id", "eom"])
    )
    return df


@measure_time
def bidask_hl(paths: DataPaths, output_path, data_path, market_returns_daily_path, __min_obs):
    """
    Description:
        End-to-end HL-based bid-ask and volatility factors from daily prices and market returns.

    Steps:
        1) Read daily stock data; join daily market returns; deflate prices by adjfct.
        2) Impute HL, adjust using prior close, compute spread/vol with monthly aggregation.
        3) Write parquet.

    Output:
        '{output_path}' with monthly [id, eom, bidaskhl_21d, rvolhl_21d].
    """
    # `paths` is retained for the path-explicit convention but not used here:
    # all inputs and the output are passed as fully-formed absolute paths.
    market_returns_daily = pl.scan_parquet(market_returns_daily_path)
    __dsf = (
        pl.scan_parquet(data_path)
        .join(market_returns_daily, how="left", on=["excntry", "date"])
        .filter(col("mkt_vw_exc").is_not_null())
        .with_columns([safe_div(var, "adjfct", var) for var in ["prc", "prc_high", "prc_low"]])
    )
    bdhl = (
        __dsf.pipe(impute_high_low)
        .pipe(adjust_overnight_returns)
        .pipe(compute_bidask_spread, __min_obs=__min_obs)
    )
    bdhl.collect().write_parquet(output_path)


@measure_time
def create_world_data_prelim(
    paths: DataPaths, msf_path, market_chars_monthly_path, acc_chars_world_path, output_path
):
    """
    Description:
        Build preliminary world dataset by merging returns, market characteristics, and accounting data.
        The right-side inputs must be unique on their join keys, or msf rows are duplicated.

    Steps:
        1) Load msf (stock returns), monthly market chars, and accounting chars parquet files.
        2) Left-join msf with market chars on (id, eom).
        3) Left-join with accounting chars on (gvkey, eom vs. public_date).
        4) Drop dividend-related fields and source flag.

    Output:
        '{output_path}' parquet with merged stock, market, and accounting data.
    """
    # `paths` is retained for the path-explicit convention but not used here:
    # all inputs and the output are passed as fully-formed absolute paths.
    a = pl.scan_parquet(msf_path)
    b = pl.scan_parquet(market_chars_monthly_path)
    c = pl.scan_parquet(acc_chars_world_path)
    world_data_prelim = (
        a.join(b, how="left", on=["id", "eom"])
        .join(c, how="left", left_on=["gvkey", "eom"], right_on=["gvkey", "public_date"])
        .drop(["div_tot", "div_cash", "div_spc", "source"])
    )
    world_data_prelim.collect().write_parquet(output_path)
    # Streaming can be used here if needed
    # world_data_prelim.collect(streaming = True).write_parquet('world_data_prelim.parquet')


def acc_chars_list():
    acc_chars = [
        # Accounting Based Size Measures
        "assets",
        "sales",
        "book_equity",
        "net_income",
        "enterprise_value",
        # 1yr Growth
        "at_gr1",
        "ca_gr1",
        "nca_gr1",
        "lt_gr1",
        "cl_gr1",
        "ncl_gr1",
        "be_gr1",
        "pstk_gr1",
        "debt_gr1",
        "sale_gr1",
        "cogs_gr1",
        "sga_gr1",
        "opex_gr1",
        "csho_gr1",
        "csho_c_gr1",
        # 3yr Growth
        "at_gr3",
        "ca_gr3",
        "nca_gr3",
        "lt_gr3",
        "cl_gr3",
        "ncl_gr3",
        "be_gr3",
        "pstk_gr3",
        "debt_gr3",
        "sale_gr3",
        "cogs_gr3",
        "sga_gr3",
        "opex_gr3",
        # 1yr Growth Scaled by Assets
        "cash_gr1a",
        "inv_gr1a",
        "rec_gr1a",
        "ppeg_gr1a",
        "lti_gr1a",
        "intan_gr1a",
        "debtst_gr1a",
        "ap_gr1a",
        "txp_gr1a",
        "debtlt_gr1a",
        "txditc_gr1a",
        "coa_gr1a",
        "col_gr1a",
        "cowc_gr1a",
        "ncoa_gr1a",
        "ncol_gr1a",
        "nncoa_gr1a",
        "oa_gr1a",
        "ol_gr1a",
        "noa_gr1a",
        "fna_gr1a",
        "fnl_gr1a",
        "nfna_gr1a",
        "gp_gr1a",
        "ebitda_gr1a",
        "ebit_gr1a",
        "ope_gr1a",
        "ni_gr1a",
        "nix_gr1a",
        "dp_gr1a",
        "ocf_gr1a",
        "fcf_gr1a",
        "nwc_gr1a",
        "eqnetis_gr1a",
        "dltnetis_gr1a",
        "dstnetis_gr1a",
        "dbnetis_gr1a",
        "netis_gr1a",
        "fincf_gr1a",
        "eqnpo_gr1a",
        "tax_gr1a",
        "div_gr1a",
        "eqbb_gr1a",
        "eqis_gr1a",
        "eqpo_gr1a",
        "capx_gr1a",
        # 3yr Growth Scaled by Assets
        "cash_gr3a",
        "inv_gr3a",
        "rec_gr3a",
        "ppeg_gr3a",
        "lti_gr3a",
        "intan_gr3a",
        "debtst_gr3a",
        "ap_gr3a",
        "txp_gr3a",
        "debtlt_gr3a",
        "txditc_gr3a",
        "coa_gr3a",
        "col_gr3a",
        "cowc_gr3a",
        "ncoa_gr3a",
        "ncol_gr3a",
        "nncoa_gr3a",
        "oa_gr3a",
        "ol_gr3a",
        "fna_gr3a",
        "fnl_gr3a",
        "nfna_gr3a",
        "gp_gr3a",
        "ebitda_gr3a",
        "ebit_gr3a",
        "ope_gr3a",
        "ni_gr3a",
        "nix_gr3a",
        "dp_gr3a",
        "ocf_gr3a",
        "fcf_gr3a",
        "nwc_gr3a",
        "eqnetis_gr3a",
        "dltnetis_gr3a",
        "dstnetis_gr3a",
        "dbnetis_gr3a",
        "netis_gr3a",
        "fincf_gr3a",
        "eqnpo_gr3a",
        "tax_gr3a",
        "div_gr3a",
        "eqbb_gr3a",
        "eqis_gr3a",
        "eqpo_gr3a",
        "capx_gr3a",
        # Investment
        "capx_at",
        "rd_at",
        # Profitability
        "gp_sale",
        "ebitda_sale",
        "ebit_sale",
        "pi_sale",
        "ni_sale",
        "nix_sale",
        "ocf_sale",
        "fcf_sale",
        # Return on Assets
        "gp_at",
        "ebitda_at",
        "ebit_at",
        "fi_at",
        "cop_at",
        # Return on Book Equity
        "ope_be",
        "ni_be",
        "nix_be",
        "ocf_be",
        "fcf_be",
        # Return on Invested Capital
        "gp_bev",
        "ebitda_bev",
        "ebit_bev",
        "fi_bev",
        "cop_bev",
        # Return on Physical Capital
        "gp_ppen",
        "ebitda_ppen",
        "fcf_ppen",
        # Issuance
        "fincf_at",
        "netis_at",
        "eqnetis_at",
        "eqis_at",
        "dbnetis_at",
        "dltnetis_at",
        "dstnetis_at",
        # Equity Payout
        "eqnpo_at",
        "eqbb_at",
        "div_at",
        # Accruals
        "oaccruals_at",
        "oaccruals_ni",
        "acc_at",
        "taccruals_at",
        "taccruals_ni",
        "noa_at",
        "noai_at",
        # Capitalization/Leverage Ratios
        "be_bev",
        "debt_bev",
        "cash_bev",
        "pstk_bev",
        "debtlt_bev",
        "debtst_bev",
        "debt_mev",
        "pstk_mev",
        "debtlt_mev",
        "debtst_mev",
        # Financial Soundness Ratios
        "int_debtlt",
        "int_debt",
        "cash_lt",
        "inv_act",
        "rec_act",
        "ebitda_debt",
        "debtst_debt",
        "cl_lt",
        "debtlt_debt",
        "profit_cl",
        "ocf_cl",
        "ocf_debt",
        "lt_ppen",
        "debtlt_be",
        "fcf_ocf",
        "opex_at",
        "nwc_at",
        # Solvency Ratios
        "debt_at",
        "debt_be",
        "ebit_int",
        # Liquidity Ratios
        "cash_cl",
        "caliq_cl",
        "ca_cl",
        "inv_days",
        "rec_days",
        "ap_days",
        "cash_conversion",
        # Activity/Efficiency Ratio
        "inv_turnover",
        "at_turnover",
        "rec_turnover",
        "ap_turnover",
        # Non-Recurring Items
        "spi_at",
        "xido_at",
        "nri_at",
        # Miscellaneous
        "adv_sale",
        "staff_sale",
        "rd_sale",
        "div_ni",
        "sale_bev",
        "sale_be",
        "sale_nwc",
        "tax_pi",
        # Balance Sheet Fundamentals to Market Equity
        "be_me",
        "at_me",
        "cash_me",
        # Income Fundamentals to Market Equity
        "gp_me",
        "ebitda_me",
        "ebit_me",
        "ope_me",
        "ni_me",
        "nix_me",
        "sale_me",
        "ocf_me",
        "fcf_me",
        "cop_me",
        "rd_me",
        # Equity Payout/issuance to Market Equity
        "div_me",
        "eqbb_me",
        "eqis_me",
        "eqpo_me",
        "eqnpo_me",
        "eqnetis_me",
        # Debt Issuance to Market Enterprise Value
        "dltnetis_mev",
        "dstnetis_mev",
        "dbnetis_mev",
        # Firm Payout/issuance to Market Enterprise Value
        "netis_mev",
        # Balance Sheet Fundamentals to Market Enterprise Value
        "at_mev",
        "be_mev",
        "bev_mev",
        "ppen_mev",
        "cash_mev",
        # Income/CF Fundamentals to Market Enterprise Value
        "gp_mev",
        "ebitda_mev",
        "ebit_mev",
        "cop_mev",
        "sale_mev",
        "ocf_mev",
        "fcf_mev",
        "fincf_mev",
        # New Variables from HXZ
        "ni_inc8q",
        "ppeinv_gr1a",
        "lnoa_gr1a",
        "capx_gr1",
        "capx_gr2",
        "capx_gr3",
        "sti_gr1a",
        "niq_at",
        "niq_at_chg1",
        "niq_be",
        "niq_be_chg1",
        "saleq_gr1",
        "rd5_at",
        "dsale_dinv",
        "dsale_drec",
        "dgp_dsale",
        "dsale_dsga",
        "saleq_su",
        "niq_su",
        "debt_me",
        "netdebt_me",
        "capex_abn",
        "inv_gr1",
        "be_gr1a",
        "op_at",
        "pi_nix",
        "op_atl1",
        "gp_atl1",
        "ope_bel1",
        "cop_atl1",
        "ni_atl1",
        "at_be",
        "ocfq_saleq_std",
        "aliq_at",
        "aliq_mat",
        "tangibility",
        "eq_dur",
        "f_score",
        "o_score",
        "z_score",
        "kz_index",
        "intrinsic_value",
        "ival_me",
        "sale_emp_gr1",
        "emp_gr1",
        "cash_at",
        "earnings_variability",
        "ni_ar1",
        "ni_ivol",
        # New Variables not in HXZ
        "niq_saleq_std",
        "ni_emp",
        "sale_emp",
        "ni_at",
        "ocf_at",
        "ocf_at_chg1",
        "roeq_be_std",
        "roe_be_std",
        "gpoa_ch5",
        "roe_ch5",
        "roa_ch5",
        "cfoa_ch5",
        "gmar_ch5",
    ]
    return acc_chars


@measure_time
def finish_daily_chars(paths: DataPaths, output_path):
    """
    Description:
        Combine bid-ask spread and roll-based daily metrics into a final daily chars file.

    Steps:
        1) Load Corwin-Schultz and roll_apply_daily parquet files.
        2) Outer join on (id, eom).
        3) Add betabab (beta * rvol / mktvol) and rmax5_rvol ratio.
        4) Drop helper columns.
        5) Scrub residual NaN/inf across all float columns to null.

    Output:
        '{output_path}' parquet with final daily characteristics.
    """
    bidask = pl.scan_parquet(paths.interim_dir / "corwin_schultz.parquet")
    r1 = pl.scan_parquet(paths.interim_dir / "roll_apply_daily.parquet").with_columns(
        col("id").cast(pl.Int64)
    )
    daily_chars = bidask.join(r1, how="full", coalesce=True, on=["id", "eom"])
    daily_chars = daily_chars.with_columns(
        betabab_1260d=col("corr_1260d") * col("rvol_252d") / col("__mktvol_252d"),
        rmax5_rvol_21d=col("rmax5_21d") / col("rvol_252d"),
    ).drop("__mktvol_252d")

    # Scrub residual NaN/inf across float columns (backstop for edge cases the
    # per-characteristic constant-window guards do not catch).
    float_cols = [name for name, dtype in daily_chars.collect_schema().items() if dtype.is_float()]
    daily_chars = daily_chars.with_columns(
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_cols
    )

    daily_chars.collect().write_parquet(output_path)


def z_ranks(data, var, __min, sort):
    """
    Description:
        Compute standardized within-country z-scores for a variable.

    Steps:
        1) Rank variable by eom within each country (ascending/descending).
        2) Keep months with at least __min stocks.
        3) Standardize rank by its mean and sample std within (excntry, eom), both computed
           exactly from integer rank sums so the z-score does not depend on row order or
           thread count.
        4) Clean NaN values.

    Output:
        DataFrame with ['excntry','id','eom', z_{var}].
    """
    order = sort != "ascending"
    # Average ranks are multiples of 0.5, so with t = 2*rank the group's rank mean is
    # (n+1)/2 and its squared deviations sum to (sum(t^2) - n(n+1)^2)/4, both exact.
    # pl.mean/pl.std over() add floats in an order that can change between runs.
    n = pl.len().over(["excntry", "eom"]).cast(pl.Int64)
    t = (2 * col("rank")).cast(pl.Int64)
    sq_dev_x4 = (t * t).sum().over(["excntry", "eom"]) - n * (n + 1) * (n + 1)
    exp_z_var = (col("rank") - (n + 1) / 2) / (sq_dev_x4 / (4 * (n - 1))).sqrt()
    z_df = (
        data.filter(col(var).is_not_nan())
        .filter(pl.count(var).over(["excntry", "eom"]) >= __min)
        .with_columns(
            rank=col(var).rank(method="average", descending=order).over(["excntry", "eom"])
        )
        .select(["excntry", "id", "eom", exp_z_var.alias(f"z_{var}")])
        .with_columns(
            pl.when(col(f"z_{var}").is_nan())
            .then(fl_none())
            .otherwise(col(f"z_{var}"))
            .alias(f"z_{var}")
        )
        .filter(col(f"z_{var}").is_not_null())
    )
    return z_df


@measure_time
def quality_minus_junk(paths: DataPaths, data_path, min_stks):
    """
    Description:
        Compute quality-minus-junk scores from within-country z-ranks.

    Steps:
        1) Keep common, primary, main-exchange securities with non-null ret_exc and me.
        2) z-rank the 16 quality inputs within (excntry, eom).
        3) Average them into profitability, growth and safety composites, rounded to 10
           decimals so composites equal up to floating-point noise tie exactly.
        4) z-rank each composite (qmj_prof, qmj_growth, qmj_safety), then z-rank their
           mean, also rounded to 10 decimals (qmj).

    Output:
        interim/qmj.parquet with ['excntry','id','eom','qmj_prof','qmj_growth','qmj_safety','qmj'].
    """
    z_vars = [
        "gp_at",
        "ni_be",
        "ni_at",
        "ocf_at",
        "gp_sale",
        "oaccruals_at",
        "gpoa_ch5",
        "roe_ch5",
        "roa_ch5",
        "cfoa_ch5",
        "gmar_ch5",
        "betabab_1260d",
        "debt_at",
        "o_score",
        "z_score",
        "__evol",
    ]
    direction = [
        "ascending",
        "ascending",
        "ascending",
        "ascending",
        "ascending",
        "descending",
        "ascending",
        "ascending",
        "ascending",
        "ascending",
        "ascending",
        "descending",
        "descending",
        "descending",
        "ascending",
        "descending",
    ]
    cols = [
        "id",
        "eom",
        "excntry",
        "gp_at",
        "ni_be",
        "ni_at",
        "ocf_at",
        "gp_sale",
        "oaccruals_at",
        "gpoa_ch5",
        "roe_ch5",
        "roa_ch5",
        "cfoa_ch5",
        "gmar_ch5",
        "betabab_1260d",
        "debt_at",
        "o_score",
        "z_score",
        "roeq_be_std",
        "roe_be_std",
        pl.coalesce(2 * col("roeq_be_std"), "roe_be_std").alias("__evol"),
    ]
    c1 = (
        (col("common") == 1)
        & (col("primary_sec") == 1)
        & (col("obs_main") == 1)
        & (col("exch_main") == 1)
        & (col("ret_exc").is_not_null())
        & (col("me").is_not_null())
    )
    # NOTE: input must be unique on (excntry, eom, id) — guaranteed upstream by
    # construction of world_data_-1. Duplicate keys would fan out multiplicatively
    # across the 16+3 joins below. The joins are left joins because each z-rank
    # frame is filtered from qmj itself, so its keys are a subset of qmj's.
    qmj = pl.scan_parquet(data_path).filter(c1).select(cols).sort(["excntry", "eom"]).collect()
    for var_z, dir in zip(z_vars, direction, strict=True):
        __z = z_ranks(qmj, var_z, min_stks, dir)
        qmj = qmj.join(__z, how="left", on=["excntry", "eom", "id"])

    qmj = qmj.with_columns(
        __prof=pl.mean_horizontal(
            "z_gp_at", "z_ni_be", "z_ni_at", "z_ocf_at", "z_gp_sale", "z_oaccruals_at"
        ).round(10),
        __growth=pl.mean_horizontal(
            "z_gpoa_ch5", "z_roe_ch5", "z_roa_ch5", "z_cfoa_ch5", "z_gmar_ch5"
        ).round(10),
        __safety=pl.mean_horizontal(
            "z_betabab_1260d", "z_debt_at", "z_o_score", "z_z_score", "z___evol"
        ).round(10),
    ).select(["excntry", "id", "eom", "__prof", "__growth", "__safety"])

    ranks = {
        i: z_ranks(qmj, f"__{i}", min_stks, "ascending").rename({f"z___{i}": f"qmj_{i}"})
        for i in ["prof", "growth", "safety"]
    }
    qmj = (
        qmj.select(["excntry", "id", "eom"])
        .join(ranks["prof"], how="left", on=["excntry", "id", "eom"])
        .join(ranks["growth"], how="left", on=["excntry", "id", "eom"])
        .join(ranks["safety"], how="left", on=["excntry", "id", "eom"])
        .with_columns(
            __qmj=((col("qmj_prof") + col("qmj_growth") + col("qmj_safety")) / 3).round(10)
        )
    )
    __qmj = z_ranks(qmj, "__qmj", min_stks, "ascending").rename({"z___qmj": "qmj"})
    qmj = qmj.join(__qmj, how="left", on=["excntry", "id", "eom"]).drop("__qmj")
    qmj.write_parquet(paths.interim_dir / "qmj.parquet")


def _main_filter_expr() -> pl.Expr:
    """Build a Polars filter expression from the MAIN_FILTERS config dict."""
    return functools.reduce(operator.and_, (pl.col(k) == v for k, v in MAIN_FILTERS.items()))


@measure_time
def filter_dsf(paths: DataPaths):
    """
    Description:
        Filter world_dsf to main securities.

    Steps:
        1) Load world_dsf.parquet.
        2) Filter to MAIN_FILTERS (primary_sec, common, obs_main, exch_main).
        3) Write world_dsf_output.parquet.

    Output:
        'world_dsf_output.parquet'.
    """
    pl.scan_parquet(paths.interim_dir / "world_dsf.parquet").filter(
        _main_filter_expr()
    ).sink_parquet(paths.interim_dir / "world_dsf_output.parquet")


@measure_time
def filter_msf(paths: DataPaths):
    """
    Description:
        Filter world_msf to main securities.

    Steps:
        1) Load world_msf.parquet.
        2) Filter to MAIN_FILTERS (primary_sec, common, obs_main, exch_main).
        3) Write world_msf_output.parquet.

    Output:
        'world_msf_output.parquet'.
    """
    pl.scan_parquet(paths.interim_dir / "world_msf.parquet").filter(
        _main_filter_expr()
    ).sink_parquet(paths.interim_dir / "world_msf_output.parquet")


@measure_time
def filter_world(paths: DataPaths):
    """
    Description:
        Filter world_data to main securities.

    Steps:
        1) Load world_data.parquet.
        2) Filter to MAIN_FILTERS (primary_sec, common, obs_main, exch_main).
        3) Write world_data_output.parquet.

    Output:
        'world_data_output.parquet'.
    """
    pl.scan_parquet(paths.interim_dir / "world_data.parquet").filter(
        _main_filter_expr()
    ).sink_parquet(paths.interim_dir / "world_data_output.parquet")


def _flatten_country_partitions(out_dir: Path) -> None:
    """
    Description:
        Turn DuckDB's 'excntry=<country>/' partition folders into '<country>.parquet' files.

    Steps:
        1) Map DuckDB's '__HIVE_DEFAULT_PARTITION__' (a null excntry) to 'null_country'.
        2) Rename a single part file; merge several (DuckDB splits a partition once more
           than partitioned_write_max_open_files partitions are open).
        3) Remove the partition folder.

    Output:
        One '{country}.parquet' file per partition in out_dir.
    """
    for d in out_dir.glob("excntry=*"):
        if d.is_dir():
            country = d.name[len("excntry=") :]
            if country == "__HIVE_DEFAULT_PARTITION__":
                country = "null_country"
            part_files = sorted(d.glob("*.parquet"))
            if len(part_files) == 1:
                part_files[0].rename(out_dir / f"{country}.parquet")
            elif part_files:
                pl.scan_parquet(part_files).sink_parquet(out_dir / f"{country}.parquet")
            shutil.rmtree(d)


@measure_time
def save_main_data(paths: DataPaths) -> None:
    """
    Description:
        Compute lagged market equity and export country-level files.

    Steps:
        1) Load world_data_output.parquet (pre-filtered) and compute lagged market equity.
        2) Save dataset and split into country parquet files.

    Output:
        'world_data_output.parquet' and 'characteristics/{country}.parquet'.
    """
    world_data_output = paths.interim_dir / "world_data_output.parquet"
    world_data_output_temp = paths.interim_dir / "world_data_output_temp.parquet"
    months_exp = (col("eom").dt.year() * 12 + col("eom").dt.month()).cast(pl.Int64)
    data = (
        pl.scan_parquet(world_data_output)
        .with_columns(dif_aux=months_exp)
        .sort(["id", "eom"])
        .with_columns(
            me_lag1=col("me").shift(1).over("id"),
            dif_aux=(col("dif_aux") - col("dif_aux").shift(1)).over("id"),
        )
        .with_columns(
            me_lag1=pl.when(col("dif_aux") == 1).then(col("me_lag1")).otherwise(fl_none())
        )
        .drop("dif_aux")
    )
    data.sink_parquet(world_data_output_temp)
    os.replace(world_data_output_temp, world_data_output)

    out_dir = paths.processed_dir / "characteristics"
    # OVERWRITE empties all of characteristics/, including world_data.parquet, so
    # save_full_files_and_cleanup (which writes world_data.parquet) must run after this.
    con = duckdb.connect()
    con.execute(f"""
    COPY (SELECT * FROM read_parquet('{world_data_output.as_posix()}'))
    TO '{out_dir.as_posix()}'
    ( FORMAT PARQUET,
      COMPRESSION ZSTD,
      PARTITION_BY (excntry),
      WRITE_PARTITION_COLUMNS TRUE,
      OVERWRITE
      );
    """)
    con.close()
    _flatten_country_partitions(out_dir)


@measure_time
def save_output_files(paths: DataPaths):
    """
    Description:
        Copy main market returns and cutoff files to Output folder.

    Steps:
        1) Copy parquet outputs from interim/ to other_output/.
        2) Includes market returns (monthly/daily) and cutoff files.
        3) Interim files are preserved for downstream steps.

    Output:
        Files copied into 'other_output/' directory.
    """
    other_output = paths.processed_dir / "other_output"
    for name in (
        "market_returns.parquet",
        "market_returns_daily.parquet",
        "nyse_cutoffs.parquet",
        "return_cutoffs.parquet",
        "return_cutoffs_daily.parquet",
        "ap_factors_monthly.parquet",
        "ap_factors_daily.parquet",
    ):
        shutil.copy2(paths.interim_dir / name, other_output / name)


@measure_time
def save_daily_ret(paths: DataPaths):
    """
    Description:
        Export daily returns split by country.

    Steps:
        1) Load world_dsf_output.parquet with daily returns.
        2) Identify unique countries.
        3) For each country, filter and save parquet file (compressed).

    Output:
        'return_data/daily_rets_by_country/{country}.parquet' files for all countries.
        Each file contains columns: id, date, me, ret, ret_local, ret_exc,
        ret_exc_wins, ret_intraday, ret_overnight, ret_intraday_local,
        ret_overnight_local. The excntry partition key is stripped from the
        row data after partitioning.
    """
    data = (
        pl.scan_parquet(paths.interim_dir / "world_dsf_output.parquet")
        .select(
            [
                "excntry",
                "id",
                "date",
                "me",
                "ret",
                "ret_local",
                "ret_exc",
                "ret_exc_wins",
                "ret_intraday",
                "ret_overnight",
                "ret_intraday_local",
                "ret_overnight_local",
            ]
        )
        .with_columns(
            excntry=pl.when(col("excntry").is_null())
            .then(pl.lit("null_country"))
            .otherwise(col("excntry"))
        )
    )
    daily_returns_temp = paths.interim_dir / "daily_returns_temp.parquet"
    data.collect(engine="streaming").write_parquet(daily_returns_temp)

    out_dir = paths.processed_dir / "return_data" / "daily_rets_by_country"
    con = duckdb.connect()
    con.execute(f"""
    COPY (SELECT * FROM read_parquet('{daily_returns_temp.as_posix()}'))
    TO '{out_dir.as_posix()}'
    ( FORMAT PARQUET,
      COMPRESSION ZSTD,
      PARTITION_BY (excntry),
      OVERWRITE
      );
    """)
    con.close()
    _flatten_country_partitions(out_dir)


@measure_time
def save_accounting_data(paths: DataPaths):
    """
    Description:
        Export quarterly and annual accounting datasets.

    Steps:
        1) Load acc_std_qtr and acc_std_ann parquet files.
        2) Filter rows with non-null source.
        3) Write results to accounting_data folder.

    Output:
        'accounting_data/quarterly.parquet' and 'accounting_data/annual.parquet'.
    """
    pl.scan_parquet(paths.interim_dir / "acc_std_qtr.parquet").filter(
        col("source").is_not_null()
    ).collect().write_parquet(paths.processed_dir / "accounting_data" / "quarterly.parquet")
    pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet").filter(
        col("source").is_not_null()
    ).collect().write_parquet(paths.processed_dir / "accounting_data" / "annual.parquet")


@measure_time
def save_full_files_and_cleanup(paths: DataPaths, clear_interim=True):
    """
    Description:
        Save full datasets and remove temporary files.

    Steps:
        1) Write compressed versions of world_dsf and world_data.
        2) Remove raw parquet files and raw_tables/raw_data_dfs folders.

    Output:
        Compressed parquet files in return_data/ and characteristics/, cleanup of temp files.
    """
    pl.scan_parquet(paths.interim_dir / "world_dsf_output.parquet").sink_parquet(
        paths.processed_dir / "return_data" / "world_dsf.parquet"
    )
    pl.scan_parquet(paths.interim_dir / "world_data_output.parquet").sink_parquet(
        paths.processed_dir / "characteristics" / "world_data.parquet"
    )
    if clear_interim:
        for child in paths.interim_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        for child in paths.raw_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()


@measure_time
def save_monthly_ret(paths: DataPaths):
    """
    Description:
        Save monthly returns for world securities.

    Steps:
        1) Load world_msf_output.parquet and select relevant columns.
        2) Collect results.
        3) Write to return_data/world_ret_monthly.parquet.

    Output:
        Parquet file with monthly returns by country/security.
    """
    data = pl.scan_parquet(paths.interim_dir / "world_msf_output.parquet").select(
        [
            "excntry",
            "id",
            "source_crsp",
            "eom",
            "me",
            "ret_exc",
            "ret",
            "ret_local",
            "ret_exc_wins",
            "ret_intraday",
            "ret_overnight",
            "ret_intraday_local",
            "ret_overnight_local",
            "ret_intraday_lead1m",
            "ret_overnight_lead1m",
            "ret_intraday_local_lead1m",
            "ret_overnight_local_lead1m",
        ]
    )
    data.collect().write_parquet(paths.processed_dir / "return_data" / "world_ret_monthly.parquet")


@measure_time
def merge_roll_apply_daily_results(paths: DataPaths):
    """
    Description:
        Merge rolling regression daily results into one dataset.

    Steps:
        1) Build date index from earliest to END_DATE month.
        2) Load id_int mapping and all '__roll*' parquet files (sorted for
           deterministic join order).
        3) Outer join them on (id_int, aux_date).
        4) Map aux_date to calendar eom and join id keys.
        5) Save consolidated roll_apply_daily.parquet.

    Output:
        'roll_apply_daily.parquet' with merged roll regression results.
    """
    date_idx = END_DATE.month + END_DATE.year * 12
    df_dates = pl.DataFrame({"aux_date": range(23113, date_idx + 2)}).with_columns(
        col("aux_date").cast(pl.Int64),
        eom=pl.date((col("aux_date") - 1) // 12, (col("aux_date") - 1) % 12 + 1, 1).dt.month_end(),
    )
    df_id = pl.scan_parquet(paths.interim_dir / "id_int_key.parquet")
    file_paths = sorted(
        p for p in paths.interim_dir.iterdir() if p.is_file() and p.name.startswith("__roll")
    )
    if not file_paths:
        raise FileNotFoundError(
            f"No '__roll*' parquet files found in {paths.interim_dir}; "
            "run roll_apply_daily(...) first."
        )
    joint_file = pl.scan_parquet(file_paths[0])
    for i in file_paths[1:]:
        df_aux = pl.scan_parquet(i)
        joint_file = joint_file.join(df_aux, how="full", coalesce=True, on=["id_int", "aux_date"])

    joint_file.with_columns(col("aux_date").cast(pl.Int64)).join(
        df_dates.lazy(),
        how="left",
        on="aux_date",
    ).join(df_id, how="left", on="id_int").drop(["aux_date", "id_int"]).collect().write_parquet(
        paths.interim_dir / "roll_apply_daily.parquet"
    )


@measure_time
def merge_world_data_prelim(paths: DataPaths):
    """
    Description:
        Combine preliminary world data with factor/regression outputs.
        Each input must be unique on (id, eom), or world_data_prelim rows are duplicated.

    Steps:
        1) Load world_data_prelim and factor files (beta, resmom, SY mispricing scores, etc.).
        2) Join all on (id, eom).
        3) Include firm age, the earnings announcement return (abr) and the distress score.

    Output:
        'world_data_-1.parquet' with enriched world dataset.
    """
    a = pl.scan_parquet(paths.interim_dir / "world_data_prelim.parquet")
    b = pl.scan_parquet(paths.interim_dir / "beta_60m.parquet")
    c = pl.scan_parquet(paths.interim_dir / "resmom_ff3_12_1.parquet")
    d = pl.scan_parquet(paths.interim_dir / "resmom_ff3_6_1.parquet")
    e = pl.scan_parquet(paths.interim_dir / "sy_scores.parquet")
    f = pl.scan_parquet(paths.interim_dir / "market_chars_d.parquet")
    g = pl.scan_parquet(paths.interim_dir / "firm_age.parquet").select(["id", "eom", "age"])
    h = pl.scan_parquet(paths.interim_dir / "announcement_return.parquet")
    i = pl.scan_parquet(paths.interim_dir / "distress.parquet").select("id", "eom", "distress")
    world_data = (
        a.join(b, how="left", on=["id", "eom"])
        .join(c, how="left", on=["id", "eom"])
        .join(d, how="left", on=["id", "eom"])
        .join(e, how="left", on=["id", "eom"])
        .join(f, how="left", on=["id", "eom"])
        .join(g, how="left", on=["id", "eom"])
        .join(h, how="left", on=["id", "eom"])
        .join(i, how="left", on=["id", "eom"])
    )
    world_data.collect().write_parquet(paths.interim_dir / "world_data_-1.parquet")


@measure_time
def merge_qmj_to_world_data(paths: DataPaths):
    """
    Description:
        Append QMJ factor to world_data.

    Steps:
        1) Load world_data_-1 and qmj.parquet.
        2) Join on (excntry, id, eom).
        3) Deduplicate and sort results.

    Output:
        'world_data.parquet' with QMJ added.
    """
    a = pl.scan_parquet(paths.interim_dir / "world_data_-1.parquet")
    b = pl.scan_parquet(paths.interim_dir / "qmj.parquet")
    (
        a.join(b, how="left", on=["excntry", "id", "eom"])
        # unique() on this ~450-column join peaks near 450 GiB; this filter reads only the keys
        .filter(pl.struct("id", "eom").is_first_distinct())
        .sort(["id", "eom"])
        .sink_parquet(paths.interim_dir / "world_data.parquet")
    )


@measure_time
def merge_industry_to_world_msf(paths: DataPaths):
    """
    Description:
        Merge industry codes into world MSF dataset.

    Steps:
        1) Load __msf_world, comp_ind, and crsp_ind datasets.
        2) Join compustat and CRSP industry codes on matching keys.
        3) Coalesce SIC/NAICS from both sources.
        4) Drop redundant columns.

    Output:
        '__msf_world2.parquet' with industry codes appended.
    """
    __msf_world = pl.scan_parquet(paths.interim_dir / "__msf_world.parquet")
    comp_ind = pl.scan_parquet(paths.interim_dir / "comp_ind.parquet")
    crsp_ind = pl.scan_parquet(paths.interim_dir / "crsp_ind.parquet").rename(
        {"sic": "sic_crsp", "naics": "naics_crsp"}
    )
    __msf_world = (
        __msf_world.join(comp_ind, how="left", left_on=["gvkey", "eom"], right_on=["gvkey", "date"])
        .join(
            crsp_ind,
            how="left",
            left_on=["permco", "permno", "eom"],
            right_on=["permco", "permno", "date"],
        )
        .with_columns(
            sic=pl.coalesce(["sic", "sic_crsp"]),
            naics=pl.coalesce(["naics", "naics_crsp"]),
        )
        .drop(["sic_crsp", "naics_crsp"])
    )
    __msf_world.collect().write_parquet(paths.interim_dir / "__msf_world2.parquet")


@measure_time
def roll_apply_daily(paths: DataPaths, stats, sfx, __min):
    """
    Description:
        Run rolling daily-stat calculations over grouped date windows and save results.

    Steps:
        1) Generate staggered window specs from sfx (e.g., _21d → k=1, _252d → k=12).
        2) Prepare base daily data per stat.
        3) Apply process_window for each window spec and concat results.
        4) Write to '__roll{sfx}_{stats}.parquet'.

    Output:
        Parquet with per-(id_int, aux_date) rolling metrics for `stats`.
    """
    print(f"Processing {stats} - {sfx.replace('_', '')} - {__min}", flush=True)
    base_data = prepare_base_data(paths, stat=stats)
    results = pl.concat(
        [process_window(base_data, w, stats, sfx, __min) for w in gen_aux_windows(sfx)]
    )
    results.collect(engine="streaming").write_parquet(
        paths.interim_dir / f"__roll{sfx}_{stats}.parquet"
    )


def gen_aux_windows(sfx: str | int) -> list[tuple[int, int, int]]:
    """
    Description:
        Build k staggered window specs from suffix window length.

    Steps:
        1) Map suffix to k: {'_21d':1,'_126d':6,'_252d':12,'_1260d':60} or int(sfx).
        2) For each offset in [0..k-1], compute the window start month and the
           end of the last full k-month window that fits before the END_DATE
           month index. Within an offset, month m belongs to
           group_number = (m - start) // k, and the group's window ends at
           start + (group_number + 1) * k - 1.

    Output:
        List of k tuples (start, k, last_end), one per offset.
    """
    parameter_mapping = {"_21d": 1, "_126d": 6, "_252d": 12, "_1260d": 60}
    k = parameter_mapping[sfx] if sfx in parameter_mapping else int(sfx)
    date_aux = END_DATE.month + END_DATE.year * 12
    windows = []
    for offset in range(k):
        start = 23113 - k + offset
        n_groups = (date_aux - start + 1) // k
        windows.append((start, k, start + n_groups * k - 1))
    return windows


def base_data_filter_exp(stat):
    """
    Description:
        Filter predicate for base daily data by statistic type.

    Steps:
        1) Choose required non-null columns by stat.
        2) For return-based stats, require non-null ret_exc and zero_obs_gate_ok().

    Output:
        Polars expression usable in .filter().
    """
    if stat in ("zero_trades", "turnover"):
        return col("tvol").is_not_null()
    elif stat == "dolvol":
        return col("dolvol_d").is_not_null()
    elif stat == "mktcorr":
        # corr_data.parquet pre-filtered upstream in prepare_daily.
        return pl.lit(True)
    else:
        return col("ret_exc").is_not_null() & zero_obs_gate_ok()


def prepare_base_data(paths: DataPaths, stat):
    """
    Description:
        Load and minimally prepare base daily dataset for a given stat.

    Steps:
        1) Read 'corr_data.parquet' (mktcorr) or 'dsf1.parquet' (others).
        2) Add integer aux_date via gen_MMYY_column('eom').
        3) Filter using base_data_filter_exp(stat).
        4) For 'dimsonbeta', join lead/lag market returns.

    Output:
        LazyFrame base_data ready for grouping.
    """
    base_data_path = (
        paths.interim_dir / "corr_data.parquet"
        if stat == "mktcorr"
        else paths.interim_dir / "dsf1.parquet"
    )
    base_data = (
        pl.scan_parquet(base_data_path)
        .with_columns(aux_date=gen_MMYY_column("eom"))
        .filter(base_data_filter_exp(stat))
    )

    if stat == "dimsonbeta":
        lead_lag = pl.scan_parquet(paths.interim_dir / "mkt_lead_lag.parquet").drop(
            ["eom", "mktrf"]
        )
        base_data = base_data.join(lead_lag, how="inner", on=["excntry", "date"])

    return base_data


def apply_group_filter(df, stat, min_obs):
    """
    Description:
        Apply per-stat observation-count filters within groups.

    Steps:
        1) For 'dimsonbeta': require counts by (id_int,eom) and (id_int,group_number) and non-null lags.
        2) For dolvol/others: count needed column within (id_int,group_number), require ≥ min_obs.
        3) Pass-through for 'turnover', 'mktcorr' and 'zero_trades' (later filters inside function).

    Output:
        Filtered LazyFrame for subsequent aggregation/regression.
    """
    if stat in ("turnover", "mktcorr", "zero_trades"):
        pass
    elif stat == "dimsonbeta":
        df = df.with_columns(
            n1=pl.len().over(["id_int", "eom"]),
            n2=pl.count("ret_exc").over(["id_int", "group_number"]),
        ).filter(
            (col("n1") >= min_obs - 1)
            & (col("n2") >= min_obs)
            & (col("mktrf_lg1").is_not_null())
            & (col("mktrf_ld1").is_not_null())
        )
    else:
        filter_var = {"dolvol": "dolvol_d"}.get(stat, "ret_exc")
        df = df.with_columns(n=pl.count(filter_var).over(["id_int", "group_number"])).filter(
            col("n") >= min_obs
        )
    return df


def process_window(
    base_data, window: tuple[int, int, int], stats, sfx, __min, incl=None, skip=None
):
    """
    Description:
        Execute a rolling computation for one staggered window offset:
        assign groups arithmetically, filter, compute stat, stamp end date.

    Steps:
        1) Filter base_data to [start, last_end] and assign
           group_number = (aux_date - start) // k.
        2) Apply apply_group_filter(stat, __min).
        3) Run the appropriate function from `funcs` dict (res_mom with incl/skip).
        4) Replace group_number by the window end month:
           aux_date = start + (group_number + 1) * k - 1.

    Output:
        LazyFrame of per-(id_int, aux_date) results.
    """
    funcs = {
        "rvol": rvol,
        "rmax": rmax,
        "skew": skew,
        "prc_to_high": prc_to_high,
        "capm": capm,
        "ami": ami,
        "downbeta": downbeta,
        "mktrf_vol": mktrf_vol,
        "capm_ext": capm_ext,
        "ff3": ff3,
        "hxz4": hxz4,
        "zero_trades": zero_trades,
        "dolvol": dolvol,
        "turnover": turnover,
        "mktcorr": mktcorr,
        "mktvol": mktrf_vol,
        "dimsonbeta": dimsonbeta,
        "res_mom": res_mom,
    }

    start, k, last_end = window
    df = (
        base_data.filter(pl.col("aux_date").is_between(start, last_end))
        .with_columns(group_number=(pl.col("aux_date") - start) // k)
        .pipe(apply_group_filter, stat=stats, min_obs=__min)
    )

    if stats == "res_mom":
        df = df.pipe(funcs[stats], sfx=sfx, __min=__min, incl=incl, skip=skip)
    else:
        df = df.pipe(funcs[stats], sfx=sfx, __min=__min)

    return df.with_columns(
        aux_date=(start + (pl.col("group_number") + 1) * k - 1).cast(pl.Int64)
    ).drop("group_number")


def res_mom(df, sfx, __min, incl, skip):
    """
    Description:
        Residual momentum: standardize mean residuals from FF3 over a lookback, excluding most recent skip.

    Steps:
        1) OLS: ret_exc ~ mktrf + hml + smb_ff (with intercept) → residuals per (id_int,group_number).
           Residuals are null when raw ret is near-constant over the window or zero in at
           least 90% of its months (_guard_constant with RET_MIN_STD), so the score is null too.
        2) Filter to windows inside (max_date - incl, max_date - skip].
        3) Require at least __min obs; compute mean(res)/std(res). The score is null when
           std(res) is at most RES_MOM_MIN_STD (_guard_constant): it would divide by almost
           zero, so it is a wrong value set by how close the scored residuals happen to be.

    Output:
        LazyFrame with column f'resff3_{incl}_{skip}' per (id_int, group_number).
    """

    res_exp = _guard_constant(
        "ret",
        pl.col("ret_exc").least_squares.ols(
            "mktrf", "hml", "smb_ff", add_intercept=True, mode="residuals"
        ),
        min_std=RET_MIN_STD,
    ).over(["id_int", "group_number"])
    df = (
        # Fix within-group row order before the OLS: base_data comes from a
        # multithreaded DuckDB scan whose row order is nondeterministic, and the
        # least-squares solve is float-order-sensitive, so an unsorted input
        # yields byte-different residuals across runs.
        df.sort(["id_int", "group_number", "aux_date"])
        .filter(col("hml").is_not_null() & col("smb_ff").is_not_null())
        .with_columns(
            res=res_exp.alias("res"),
            max_date_gn=pl.max("aux_date").over("group_number"),
            n=pl.len().over(["id", "group_number"]),
        )
        .filter(
            (col("aux_date") <= col("max_date_gn") - skip)
            & (col("aux_date") > col("max_date_gn") - incl)
            & (col("n") >= __min)
        )
        .group_by(["id_int", "group_number"])
        .agg(
            _guard_constant(
                "res",
                pl.col("res").mean() / pl.col("res").std(),
                min_std=RES_MOM_MIN_STD,
                max_zero_frac=None,
            )
            .fill_nan(None)
            .alias(f"resff3_{incl}_{skip}")
        )
    )
    return df


# Maximum fraction of exact-zero observations allowed in a rolling window before
# a return-based statistic is nulled. Catches near-dead stocks (e.g. one trade
# in 21 days ≈ 0.95 zeros) that the std floor (RET_MIN_STD) would miss.
CONSTANT_MAX_ZERO_FRAC = 0.9


def _guard_constant(
    input_col: str,
    stat_expr: pl.Expr,
    *,
    min_std: float | None = None,
    max_zero_frac: float | None = CONSTANT_MAX_ZERO_FRAC,
) -> pl.Expr:
    """
    Description:
        Null ``stat_expr`` when ``input_col`` is degenerate within a group_by group
        or window.

    Steps:
        1) If min_std is set, require std(input_col) > min_std (near-constant → null),
           ignoring NaN as min/max do; return statistics pass RET_MIN_STD. Otherwise require
           min(input_col) != max(input_col) (perfectly constant → null).
        2) If max_zero_frac is set, also require mean(input_col == 0) < max_zero_frac
           so near-dead windows are nulled (window-level analogue of zero_obs /
           zero_trades). Pass max_zero_frac=None for non-return columns (prices,
           volumes) where a zero-fraction screen is not meaningful.

    Output:
        Polars expression usable inside .agg() or with .over().
    """
    if min_std is None:
        varying = pl.col(input_col).min() != pl.col(input_col).max()
    else:
        varying = pl.col(input_col).fill_nan(None).std() > min_std
    if max_zero_frac is None:
        ok = varying
    else:
        ok = varying & ((pl.col(input_col) == 0).mean() < max_zero_frac)
    return pl.when(ok).then(stat_expr).otherwise(None)


def rvol(df, sfx, __min):
    """
    Description:
        Rolling return volatility (std of ret_exc) within each date group.

    Steps:
        1) Group by (id_int, group_number).
        2) Compute std(ret_exc); null when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with f'rvol{sfx}'.
    """
    df = df.group_by(["id_int", "group_number"]).agg(
        _guard_constant("ret", col("ret_exc").cast(pl.Float64).std(), min_std=RET_MIN_STD).alias(
            f"rvol{sfx}"
        )
    )
    return df


def rmax(df, sfx, __min):
    """
    Description:
        Rolling extreme return measures.

    Steps:
        1) Group by (id_int,group_number).
        2) Compute mean of top 5 returns and max return; null when ``ret`` is
           near-constant / near-dead.

    Output:
        LazyFrame with f'rmax5{sfx}' and f'rmax1{sfx}'.
    """
    df = df.group_by(["id_int", "group_number"]).agg(
        [
            _guard_constant("ret", col("ret").top_k(5).mean(), min_std=RET_MIN_STD).alias(
                f"rmax5{sfx}"
            ),
            _guard_constant("ret", col("ret").max(), min_std=RET_MIN_STD).alias(f"rmax1{sfx}"),
        ]
    )
    return df


def skew(df, sfx, __min):
    """
    Description:
        Rolling skewness of excess returns.

    Steps:
        1) Group by (id_int,group_number).
        2) Compute unbiased skew(ret_exc); null when raw ``ret`` is near-constant /
           near-dead (does not rely on Polars emitting NaN).

    Output:
        LazyFrame with f'rskew{sfx}'.
    """
    df = df.group_by(["id_int", "group_number"]).agg(
        _guard_constant("ret", col("ret_exc").skew(bias=False), min_std=RET_MIN_STD).alias(
            f"rskew{sfx}"
        )
    )
    return df


def prc_to_high(df, sfx, __min):
    """
    Description:
        Price-to-high: last price over group max price, with min obs filter.

    Steps:
        1) For each (id_int,group_number), compute last(prc_adj sorted by date)/max(prc_adj)
           and count; null when prc_adj is constant.
        2) Keep groups with n ≥ __min.

    Output:
        LazyFrame with f'prc_highprc{sfx}'.

    Note:
        Last-by-date is well-defined only when dsf1.parquet is unique on (id_int, date);
        invariant locked by test_dsf1_unique_id_int_date.
    """

    df = (
        df.group_by(["id_int", "group_number"])
        .agg(
            [
                _guard_constant(
                    "prc_adj",
                    col("prc_adj").sort_by("date").last() / col("prc_adj").max(),
                    max_zero_frac=None,
                ).alias(f"prc_highprc{sfx}"),
                pl.count("prc_adj").alias("n"),
            ]
        )
        .filter(col("n") >= __min)
        .drop("n")
    )
    return df


def capm(df, sfx, __min):
    """
    Description:
        CAPM beta and idiosyncratic volatility in rolling windows.

    Steps:
        1) For each (id_int,group_number), compute beta = cov(ret_exc,mktrf)/var(mktrf).
        2) Compute residuals and their std as ivol_capm.
        3) Null beta and ivol when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with f'beta{sfx}' and f'ivol_capm{sfx}'.
    """
    # Fix within-group row order before the reductions: base_data comes from a
    # multithreaded DuckDB scan whose row order is nondeterministic, and cov/var/
    # std are float-order-sensitive, so an unsorted input yields byte-different
    # betas across runs.
    beta_expr = pl.cov("ret_exc", "mktrf") / pl.var("mktrf")
    ivol_expr = (col("ret_exc") - col("mktrf") * beta_expr).std()
    df = (
        df.sort(["id_int", "group_number", "aux_date"])
        .group_by(["id_int", "group_number"])
        .agg(
            [
                _guard_constant("ret", beta_expr, min_std=RET_MIN_STD).alias(f"beta{sfx}"),
                _guard_constant("ret", ivol_expr, min_std=RET_MIN_STD).alias(f"ivol_capm{sfx}"),
            ]
        )
    )
    return df


def ami(df, sfx, __min):
    """
    Description:
        Amihud illiquidity proxy using daily abs returns over dollar volume.

    Steps:
        1) Define dolvol guard (None if zero).
        2) Group by (id_int,group_number); compute mean(|ret|/dolvol * 1e6) and count;
           null when raw ``ret`` is near-constant / near-dead (avoids ami=0 for dead stocks).
        3) Keep groups with n ≥ __min.

    Output:
        LazyFrame with f'ami{sfx}'.
    """
    aux_1 = pl.when(col("dolvol_d") == 0).then(fl_none()).otherwise(col("dolvol_d"))
    df = (
        df.group_by(["id_int", "group_number"])
        .agg(
            [
                _guard_constant(
                    "ret", (col("ret").abs() / aux_1 * 1e6).mean(), min_std=RET_MIN_STD
                ).alias(f"ami{sfx}"),
                pl.count("dolvol_d").alias("n"),
            ]
        )
        .filter(col("n") >= __min)
        .drop("n")
    )
    return df


def downbeta(df, sfx, __min):
    """
    Description:
        Downside beta using days with negative market returns.

    Steps:
        1) Filter mktrf < 0.
        2) Group by (id_int,group_number); compute beta as cov/var; require n ≥ __min/2;
           null when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with f'betadown{sfx}'.
    """
    df = (
        df.filter(col("mktrf") < 0)
        .group_by(["id_int", "group_number"])
        .agg(
            [
                _guard_constant(
                    "ret", pl.cov("ret_exc", "mktrf") / pl.var("mktrf"), min_std=RET_MIN_STD
                ).alias(f"betadown{sfx}"),
                pl.count("ret_exc").alias("n"),
            ]
        )
        .filter(col("n") >= __min / 2)
        .drop("n")
    )
    return df


def mktrf_vol(df, sfx, __min):
    """
    Description:
        Market factor volatility within window.

    Steps:
        1) Group by (id_int,group_number) or simply group_number context.
        2) Compute std(mktrf).

    Output:
        LazyFrame with f'__mktvol{sfx}'.
    """
    df = df.group_by(["id_int", "group_number"]).agg(
        col("mktrf").cast(pl.Float64).std().alias(f"__mktvol{sfx}")
    )
    return df


def capm_ext(df, sfx, __min):
    """
    Description:
        Extended CAPM diagnostics: beta, idio vol, idio skew, and coskewness.

    Steps:
        1) Compute beta and alpha; residuals = ret_exc − (alpha + beta*mktrf).
        2) Aggregate per (id_int,group_number): std(res), skew(res), coskew = E[res*(mktrf−E mktrf)^2]/(sqrt(E[res^2])*sqrt(E[(mktrf−E)^2])).
        3) Null all columns when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with [f'beta_{sfx}', f'ivol_capm{sfx}', f'iskew_capm{sfx}', f'coskew{sfx}'].
    """
    beta_col = pl.cov("ret_exc", "mktrf") / pl.var("mktrf")
    alpha_col = pl.mean("ret_exc") - beta_col * pl.mean("mktrf")
    residual_col = col("ret_exc") - (alpha_col + col("mktrf") * beta_col)
    exp_mkt = col("mktrf") - col("mktrf").mean()
    exp_coskew1 = (residual_col * (exp_mkt**2)).mean()
    exp_coskew2 = (residual_col**2).mean() ** 0.5 * (exp_mkt**2).mean()

    df = df.group_by(["id_int", "group_number"]).agg(
        [
            _guard_constant("ret", beta_col.cast(pl.Float64), min_std=RET_MIN_STD).alias(
                f"beta{sfx}"
            ),
            _guard_constant("ret", residual_col.std(), min_std=RET_MIN_STD).alias(
                f"ivol_capm{sfx}"
            ),
            _guard_constant("ret", residual_col.skew(bias=False), min_std=RET_MIN_STD).alias(
                f"iskew_capm{sfx}"
            ),
            _guard_constant("ret", exp_coskew1 / exp_coskew2, min_std=RET_MIN_STD).alias(
                f"coskew{sfx}"
            ),
        ]
    )
    return df


def ff3(df, sfx, __min):
    """
    Description:
        FF3 residual volatility and skewness in rolling windows.

    Steps:
        1) OLS: ret_exc ~ mktrf + smb_ff + hml; require factors present.
        2) Aggregate per (id_int,group_number): std(residuals, ddof=3), skew(residuals);
           null when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with [f'ivol_ff3{sfx}', f'iskew_ff3{sfx}'].
    """
    res_exp = pl.col("ret_exc").least_squares.ols(
        "mktrf", "smb_ff", "hml", add_intercept=True, mode="residuals"
    )
    df = (
        df.filter(col("smb_ff").is_not_null() & col("hml").is_not_null())
        .group_by(["id_int", "group_number"])
        .agg(
            _guard_constant("ret", res_exp.std(ddof=3), min_std=RET_MIN_STD).alias(
                f"ivol_ff3{sfx}"
            ),
            _guard_constant("ret", res_exp.skew(bias=False), min_std=RET_MIN_STD).alias(
                f"iskew_ff3{sfx}"
            ),
        )
    )
    return df


def hxz4(df, sfx, __min):
    """
    Description:
        HXZ 4-factor residual volatility and skewness.

    Steps:
        1) OLS: ret_exc ~ mktrf + smb_hxz + roe + inv; require all factors.
        2) Aggregate per (id_int,group_number): std(residuals, ddof=4), skew(residuals);
           null when raw ``ret`` is near-constant / near-dead.

    Output:
        LazyFrame with [f'ivol_hxz4{sfx}', f'iskew_hxz4{sfx}'].
    """
    res_exp = pl.col("ret_exc").least_squares.ols(
        "mktrf", "smb_hxz", "roe", "inv", add_intercept=True, mode="residuals"
    )
    df = (
        df.filter(
            col("smb_hxz").is_not_null() & col("roe").is_not_null() & col("inv").is_not_null()
        )
        .group_by(["id_int", "group_number"])
        .agg(
            _guard_constant("ret", res_exp.std(ddof=4), min_std=RET_MIN_STD).alias(
                f"ivol_hxz4{sfx}"
            ),
            _guard_constant("ret", res_exp.skew(bias=False), min_std=RET_MIN_STD).alias(
                f"iskew_hxz4{sfx}"
            ),
        )
    )
    return df


def _turnover_d_expr():
    """tvol / (shares*1e6) when shares!=0, else null."""
    return (
        pl.when(col("shares") != 0).then(col("tvol") / (col("shares") * 1e6)).otherwise(fl_none())
    )


def zero_trades(df, sfx, __min):
    """
    Description:
        Zero-trade days and turnover-based illiquidity composite.

    Steps:
        1) For each (id_int,group_number): zero_trades = mean(tvol==0)*21;
           turnover = mean(tvol/(shares*1e6)) for rows with shares!=0. Each daily
           turnover is truncated to a multiple of 1/DAILY_TURNOVER_FIXED_POINT_SCALE and
           summed as Int128, so the sum is exact in any row order and equal daily
           turnovers tie.
        2) Keep groups with at least __min non-null tvol and non-null zero_trades.
        3) Rank turnover descending within group_number (method="average");
           composite = rank/count/100 + zero_trades.

    Output:
        LazyFrame with f'zero_trades{sfx}'.
    """
    turnover = _turnover_d_expr()
    df = (
        df.group_by(["id_int", "group_number"])
        .agg(
            ((col("tvol") == 0).mean() * 21).alias("zero_trades"),
            (
                (turnover * DAILY_TURNOVER_FIXED_POINT_SCALE).cast(pl.Int128).sum().cast(pl.Float64)
                / DAILY_TURNOVER_FIXED_POINT_SCALE
            ).alias("turnover_sum"),
            turnover.count().alias("turnover_n"),
            pl.col("tvol").count().alias("n"),
        )
        .filter((pl.col("n") >= __min) & pl.col("zero_trades").is_not_null())
        .with_columns(safe_div("turnover_sum", "turnover_n", "turnover"))
        .with_columns(
            (
                (
                    col("turnover").rank(descending=True, method="average") / pl.count("turnover")
                ).over("group_number")
                / 100
                + col("zero_trades")
            ).alias(f"zero_trades{sfx}")
        )
        .select(["id_int", "group_number", f"zero_trades{sfx}"])
    )
    return df


def dolvol(df, sfx, __min):
    """
    Description:
        Dollar volume level and variability within window.

    Steps:
        1) Group by (id_int,group_number); compute mean(dolvol_d).
        2) Compute std/mean as variability; null when dolvol_d is constant
           (avoids dolvol_var = 0.0 for non-trading stocks).

    Output:
        LazyFrame with [f'dolvol{sfx}', f'dolvol_var{sfx}'].
    """
    var_expr = (
        pl.when(col("dolvol_d").mean() != 0)
        .then(col("dolvol_d").std() / col("dolvol_d").mean())
        .otherwise(fl_none())
    )
    df = df.group_by(["id_int", "group_number"]).agg(
        [
            col("dolvol_d").mean().alias(f"dolvol{sfx}"),
            _guard_constant("dolvol_d", var_expr, max_zero_frac=None).alias(f"dolvol_var{sfx}"),
        ]
    )
    return df


def turnover(df, sfx, __min):
    """
    Description:
        Turnover level and variability within window.

    Steps:
        1) Attach daily turnover_d = tvol/(shares*1e6) (guard shares>0).
        2) Aggregate mean/std and total row count n per (id_int,group_number).
        3) Derive variability ratio std/mean; null when turnover_d is constant;
           require n ≥ __min.

    Output:
        LazyFrame with [f'turnover{sfx}', f'turnover_var{sfx}'].
    """
    df = (
        df.with_columns(turnover_d=_turnover_d_expr())
        .group_by(["id_int", "group_number"])
        .agg(
            col("turnover_d").mean().alias(f"turnover{sfx}"),
            col("turnover_d").std().alias("turnover_std"),
            col("turnover_d").min().alias("_tmin"),
            col("turnover_d").max().alias("_tmax"),
            pl.len().alias("n"),
        )
        .with_columns(
            pl.when(
                (col("_tmin") != col("_tmax"))
                & col(f"turnover{sfx}").is_not_null()
                & (col(f"turnover{sfx}") != 0)
            )
            .then(col("turnover_std") / col(f"turnover{sfx}"))
            .otherwise(fl_none())
            .alias(f"turnover_var{sfx}"),
        )
        .filter(col("n") >= __min)
        .drop(["turnover_std", "n", "_tmin", "_tmax"])
    )
    return df


def mktcorr(df, sfx, __min):
    """
    Description:
        Rolling correlation between 3-day summed stock and market excess returns.

    Steps:
        1) Group by (id_int, group_number); count rows.
        2) Require count >= __min; compute Pearson corr; null when raw ``ret`` is
           near-constant / near-dead (RF-immune; avoids finite junk corr at _1260d).

    Output:
        LazyFrame with f'corr{sfx}'.
    """
    return (
        df.group_by(["id_int", "group_number"])
        .agg(
            pl.len().alias("n"),
            _guard_constant("ret", pl.corr("ret_exc_3l", "mkt_exc_3l"), min_std=RET_MIN_STD).alias(
                f"corr{sfx}"
            ),
        )
        .filter(col("n") >= __min)
        .drop("n")
    )


def dimsonbeta(
    df: pl.DataFrame | pl.LazyFrame, sfx: str, __min: int
) -> pl.DataFrame | pl.LazyFrame:
    """
    Description:
        Dimson β = sum of slopes from OLS ret_exc ~ mktrf_{-1,0,+1} per
        (id_int, group_number) via polars-ds `pds.lin_reg`. Null when raw ``ret``
        is near-constant / near-dead (_guard_constant with RET_MIN_STD).
    Output:
        LazyFrame with f'beta_dimson{sfx}'.
    """
    name = f"beta_dimson{sfx}"
    coeffs = pds.lin_reg(
        "mktrf_lg1",
        "mktrf",
        "mktrf_ld1",
        target="ret_exc",
        add_bias=True,
        solver="cholesky",
    )
    return (
        df.group_by(["id_int", "group_number"])
        .agg(
            _guard_constant("ret", coeffs.list.head(3).list.sum(), min_std=RET_MIN_STD).alias(name)
        )
        .filter(pl.col(name).is_not_null() & pl.col(name).is_not_nan())
    )


def _max_return_gap(freq: Literal["monthly", "daily"]) -> int:
    """
    Description:
        The longest span a good return covers, in ret_lag_dif units.
    Steps:
        1) One month monthly, FF_RET_MAX_GAP_DAYS calendar days daily.
    Output:
        The span as an int.
    """
    return 1 if freq == "monthly" else FF_RET_MAX_GAP_DAYS


def formation_eom(date: str = "date") -> pl.Expr:
    """
    Description:
        The June month end at which the portfolio holding a date was formed: FF
        portfolios form at the end of June and are held from July to June.
    Steps:
        1) June 30 of the year the date falls in six months earlier.
    Output:
        A Date expression.
    """
    return pl.date(pl.col(date).dt.offset_by("-6mo").dt.year(), 6, 30)


def previous_month_value(col: str | pl.Expr, by: str | list[str], date: str = "date") -> pl.Expr:
    """
    Description:
        The value of `col` on the previous row in `by`, when that row is in the
        previous calendar month; null otherwise. `date` holds month ends.
    Steps:
        1) In date order within `by`: the previous row's value where its date is the
           previous month end.
    Output:
        An expression of col's dtype.
    """
    value = pl.col(col) if isinstance(col, str) else col
    previous = (
        pl.col(date).shift(1).over(by, order_by=date)
        == pl.col(date).dt.offset_by("-1mo").dt.month_end()
    )
    return pl.when(previous).then(value.shift(1).over(by, order_by=date))


def _add_ff_contiguous(
    lf: pl.LazyFrame, freq: Literal["monthly", "daily"], by: list[str]
) -> pl.LazyFrame:
    """
    Description:
        Flags rows whose previous row in `by` is the previous period: the previous
        calendar month (daily: at most FF_RET_MAX_GAP_DAYS days back) or the
        country's previous date, so a market-wide closure is not a gap.
    Steps:
        1) The country's previous date: the previous of its unique dates in lf.
        2) contiguous, in date order within `by`; null on the first row in `by`.
    Output:
        lf with a `contiguous` column.
    """
    prev = pl.col("date").shift(1).over(by, order_by="date")
    if freq == "monthly":
        in_reach = prev == pl.col("date").dt.offset_by("-1mo").dt.month_end()
    else:
        in_reach = (pl.col("date") - prev).dt.total_days() <= _max_return_gap(freq)
    country_prev = (
        lf.select("excntry", "date")
        .unique()
        .with_columns(country_prev=pl.col("date").shift(1).over("excntry", order_by="date"))
    )
    return (
        lf.join(country_prev, on=["excntry", "date"], how="left", maintain_order="left")
        .with_columns(contiguous=in_reach | (prev == pl.col("country_prev")))
        .drop("country_prev")
    )


def in_sample_at_period_start(
    listed: pl.Expr, freq: Literal["monthly", "daily"], by: str
) -> pl.Expr:
    """
    Description:
        Whether a security met a sample condition at the start of the period, the
        last information before its return is earned: only then may a factor hold
        the period's return. Daily, the row's own flag, as in
        in_sample_at_period_start_or_end. Monthly, the flag of the security's
        previous month (the month start); false when it has no row there.
    Steps:
        1) Monthly: the flag of the row of the previous month in `by`.
    Output:
        Boolean expression; a null flag counts as false.
    """
    listed = listed.fill_null(False)
    if freq == "daily":
        return listed
    return previous_month_value(listed, by).fill_null(False)


def in_sample_at_period_start_or_end(
    listed: pl.Expr, freq: Literal["monthly", "daily"], by: str
) -> pl.Expr:
    """
    Description:
        Whether a security meets a sample condition at the start or the end of the
        period. Daily, the row's own flag. Monthly, the row's (the month end) or the
        security's previous month's (the month start): sample flags are set as of
        month end, so a security that delists or leaves the sample mid-month would
        otherwise lose the month's return, which it earned from the start of the
        month. A row in the sample only at the month end serves portfolio formation
        and characteristics, but its return is not held: a factor holds a month's
        return only when the security was in the sample at the month start
        (in_sample_at_period_start), the information known when it is formed.
    Steps:
        1) Monthly: true when the row's flag is, or the row of the previous month
           in `by` has it (in_sample_at_period_start).
    Output:
        Boolean expression; a null flag counts as false.
    """
    return listed.fill_null(False) | in_sample_at_period_start(listed, freq, by)


def _add_ff_us_bp_screen(raw: pl.LazyFrame, paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        bp_screen on raw CIZ rows: True when the class may join the US NYSE
        breakpoint pool on that date. False when it has no price on the period's
        last trading day (last_day_prc), its SIC is in FF_US_BP_EXCLUDE_SIC, or its
        NAICS, from the crsp_stksecurityinfohist record in effect on caldt, starts
        with one of FF_US_BP_EXCLUDE_NAICS. A missing SIC or NAICS passes.
    Steps:
        1) As-of join of the security-info records on (permno, caldt).
        2) bp_screen from last_day_prc, siccd and naics.
    Output:
        raw with bp_screen and last_day_prc; caldt and siccd dropped.
    """
    info = pl.scan_parquet(paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet").select(
        permno=pl.col("permno").cast(pl.Int64),
        start=pl.col("secinfostartdt").cast(pl.Date),
        end=pl.col("secinfoenddt").cast(pl.Date),
        naics=pl.col("naics").cast(pl.String),
    )
    naics = pl.when(pl.col("caldt") <= pl.col("end")).then(pl.col("naics")).fill_null("")
    excluded = pl.any_horizontal(
        pl.col("siccd").cast(pl.Int64).is_in(FF_US_BP_EXCLUDE_SIC).fill_null(False),
        *[naics.str.starts_with(code) for code in FF_US_BP_EXCLUDE_NAICS],
    )
    return (
        raw.sort("caldt")
        .join_asof(info.sort("start"), left_on="caldt", right_on="start", by="permno")
        .with_columns(bp_screen=pl.col("last_day_prc") & ~excluded)
        .drop("caldt", "siccd", "start", "end", "naics")
    )


def load_factor_universe(paths: DataPaths, freq: Literal["monthly", "daily"]) -> pl.LazyFrame:
    """
    Description:
        The rows of the FF universe, with the columns that carry each rule that
        differs between the US and other countries (the CRSP-only rules of the
        accounting link and the annual characteristics are in
        link_accounting_to_securities and compute_ff_annual_characteristics).
        - US: JKP's CRSP common-share rows of US-incorporated companies on NYSE,
          AMEX or NASDAQ; the raw CIZ files add only what the world files don't
          carry, usincflg and, daily, primaryexch and permco. Monthly, a class keeps
          a month in which it was in the sample at the start
          (in_sample_at_period_start_or_end), so a mid-month delisting keeps its
          last return; bp_pool reads the month-end exchange. The unit (id) is the
          company, the CRSP permco, as it is (Fama and French split some permcos
          by hand: group stocks, tracking stocks, relistings); the holding (sec) is the
          class, the CRSP permno. w_cls, the class's ME at t-1 from its CRSP
          common-share rows, so a class back on N/A/Q keeps it (null after a gap in
          CRSP, _add_ff_contiguous), weights the classes' returns in the firm panel.
          Monthly rows carry JKP's me_company, the ME of all the
          company's classes; daily rows have none. bp_pool marks the NYSE-listed
          classes and bp_screen the ones that pass _add_ff_us_bp_screen; the FF
          breakpoint pool needs both (build_ff_firm_panel), HXZ's only bp_pool.
          last_day_prc, false on a monthly row priced before the month's last
          trading day, keeps the row out of portfolio formation
          (build_ff_firm_panel). active_rw (monthly only) and hxz_start are
          HXZ's rule columns, which FF doesn't use (build_hxz_panel). ret_lag_dif
          is the world file's, as in every country: JKP sets it to 1 on every CRSP
          row, so the gap rule never nulls a US return.
        - Elsewhere: JKP's main sample (common stock, main observation, primary
          security, main exchange). Monthly, as in the US, a security keeps a month
          in which it was common, main observation and on the main exchange at the
          start (in_sample_at_period_start_or_end); primary security is the
          month's own, JKP's choice of the company's security, not a listing
          event. The unit and the holding (sec) are the
          security; last_day_prc and bp_screen are true. size_grp small, large or
          mega forms the breakpoint pool (daily rows take it from the previous
          month's world_msf row, the latest known on every day of the month).
          active_rw (monthly) is true and hxz_start HXZ_ROW_START.
        Returns are JKP's: in the US, CIZ's return plus CRSP's delisting return, and
        -30% where a bad delisting has none (prepare_crsp_sf).
        in_sample_at_start marks the rows whose return a factor may hold: the
        security met every condition above that may hold at the start or the end
        (the sample flags, and in the US usincflg and N/A/Q) at the end of the
        previous month (in_sample_at_period_start). Whether a stock is in the
        sample at the end of month t is not known when the portfolio holding it in
        t is formed, so a row in the universe only through its month-end flags (a
        stock entering the sample, or returning after a month out) serves
        formation, breakpoints, signals and characteristics, but its return is not
        held. Daily rows: true, as each daily flag is the row's own.
    Steps:
        1) World rows from CRSP or outside the US, in the sample (US: common;
           elsewhere: common, main observation and main exchange), each flag the
           row's or, monthly, the previous month's (in_sample_at_period_start_or_end);
           outside the US also the primary security.
        2) w_cls on the US rows; raw CIZ rows with usincflg Y joined on, and US rows
           kept when they have one and are on N, A or Q (the row's or, monthly, the
           previous month's).
        3) in_sample_at_start: each flag at the start (in_sample_at_period_start),
           taken before the rows it would drop are filtered out.
        4) Each rule column set per row by whether it is a CRSP row; id = permco in the US.
    Output:
        Lazy [excntry, id, sec, date, ret, me, me_company, prc, ret_lag_dif, w_cls,
        bp_pool, bp_screen, last_day_prc, active_rw (monthly only), hxz_start,
        in_sample_at_start], one row per US class or other security.
    """
    monthly = freq == "monthly"
    crsp = pl.col("source_crsp") == 1
    permno = pl.col("permno").cast(pl.Int64)
    if monthly:
        world = pl.scan_parquet(paths.interim_dir / "world_msf.parquet").with_columns(
            date=pl.col("eom")
        )
        raw = pl.scan_parquet(paths.raw_tables_dir / "crsp_msf_v2.parquet").select(
            "usincflg",
            "siccd",
            permno=permno,
            caldt=pl.col("mthcaldt").cast(pl.Date),
            date=pl.col("mthcaldt").cast(pl.Date).dt.month_end(),
            last_day_prc=(
                pl.col("mthprcdt").cast(pl.Date) == pl.col("mthcaldt").cast(pl.Date)
            ).fill_null(False),
            active_rw=(
                (pl.col("tradingstatusflg") == "A") & (pl.col("conditionaltype") == "RW")
            ).fill_null(False),
        )
    else:
        # size_grp of the previous month, the latest known on every day of the month
        world = (
            pl.scan_parquet(paths.interim_dir / "world_dsf.parquet")
            .with_columns(me_company=pl.lit(None, dtype=pl.Float64))
            .join(
                pl.scan_parquet(paths.interim_dir / "world_msf.parquet").select(
                    "id", "size_grp", eom=pl.col("eom").dt.offset_by("1mo").dt.month_end()
                ),
                on=["id", "eom"],
                how="left",
            )
        )
        raw = pl.scan_parquet(paths.raw_tables_dir / "crsp_dsf_v2.parquet").select(
            "usincflg",
            "primaryexch",
            "permco",
            "siccd",
            permno=permno,
            caldt=pl.col("dlycaldt").cast(pl.Date),
            date=pl.col("dlycaldt").cast(pl.Date),
            last_day_prc=pl.lit(True),
        )
    main_sample = (pl.col("common") == 1) & (pl.col("obs_main") == 1) & (pl.col("exch_main") == 1)
    listed = pl.when(crsp).then(pl.col("common") == 1).otherwise(main_sample)
    us_incorporated = pl.col("usincflg") == "Y"
    on_naq = ~crsp | pl.col("primaryexch").is_in(["N", "A", "Q"])
    return (
        world.with_columns(pl.col("id").cast(pl.Int64))
        .filter(crsp | (pl.col("excntry") != US_EXCNTRY))
        .with_columns(listed_at_start=in_sample_at_period_start(listed, freq, "id"))
        .filter(in_sample_at_period_start_or_end(listed, freq, "id"))
        .filter(crsp | (pl.col("primary_sec") == 1))
        .sort("id", "date")
        .pipe(_add_ff_contiguous, freq, ["id"])
        .with_columns(
            w_cls=pl.when(crsp & pl.col("contiguous")).then(
                pl.col("me").shift(1).over("id", order_by="date")
            )
        )
        .join(
            raw.with_columns(
                usinc_at_start=in_sample_at_period_start(us_incorporated, freq, "permno")
            )
            .filter(in_sample_at_period_start_or_end(us_incorporated, freq, "permno"))
            .pipe(_add_ff_us_bp_screen, paths)
            .with_columns(in_raw=pl.lit(True)),
            left_on=["id", "date"],
            right_on=["permno", "date"],
            how="left",
        )
        .filter(~crsp | pl.col("in_raw").fill_null(False))
        # A US row's previous month is in the frame here if it met the sample and
        # usincflg conditions at its start or end, so whenever all held at its end.
        .with_columns(
            in_sample_at_start=pl.col("listed_at_start")
            & pl.when(crsp)
            .then(
                pl.col("usinc_at_start").fill_null(False)
                & in_sample_at_period_start(on_naq, freq, "id")
            )
            .otherwise(True)
        )
        .filter(in_sample_at_period_start_or_end(on_naq, freq, "id"))
        .select(
            pl.col("excntry"),
            pl.when(crsp).then(pl.col("permco").cast(pl.Int64)).otherwise(pl.col("id")).alias("id"),
            pl.col("date", "ret", "me"),
            pl.when(crsp).then(pl.col("me_company")).alias("me_company"),
            pl.col("prc", "ret_lag_dif", "w_cls"),
            pl.col("id").alias("sec"),
            pl.when(crsp)
            .then(pl.col("primaryexch") == "N")
            .otherwise(pl.col("size_grp").is_in(["small", "large", "mega"]))
            .alias("bp_pool"),
            pl.when(crsp).then(pl.col("bp_screen")).otherwise(True).alias("bp_screen"),
            pl.when(crsp).then(pl.col("last_day_prc")).otherwise(True).alias("last_day_prc"),
            *(
                [pl.when(crsp).then(pl.col("active_rw")).otherwise(True).alias("active_rw")]
                if monthly
                else []
            ),
            pl.when(crsp)
            .then(pl.lit(HXZ_US_START))
            .otherwise(pl.lit(HXZ_ROW_START))
            .alias("hxz_start"),
            pl.col("in_sample_at_start"),
        )
    )


def move_to_trading_days(paths: DataPaths, universe: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        Daily universe rows on their country's trading days, the calendar of the
        daily holdings (build_trading_day_returns): world_dsf also has dates on
        which only a few stocks trade, which the market factor drops
        (drop_non_trading_days). A row on such a date moves to the month's next
        trading day, or its last when none follows; rows in a month without
        trading days drop. A security's rows that land on one trading day combine
        into one: the compounded return (null when every return is null), a
        ret_lag_dif spanning from the date before the first row that has one to
        the last row (null when none has one), the latest non-null ME, and every other column from the latest row. Only the
        (security, trading day) pairs with a moved row are aggregated; the rows
        already alone on a trading day pass through unchanged.
    Steps:
        1) Map each (excntry, date) of the universe to a trading day of its country
           and month: the next one on or after the date (as-of join), else the
           month's last.
        2) Aggregate the (excntry, sec, trading day) groups holding a moved row.
    Output:
        Lazy, universe's columns, one row per (excntry, id, sec, date), date a
        trading day.
    """
    cols = universe.collect_schema().names()
    key = ["excntry", "id", "sec", "trading_date"]
    eom = pl.col("date").dt.month_end()
    days = (
        pl.scan_parquet(paths.interim_dir / "market_returns_daily.parquet")
        .select("excntry", "date", eom=eom)
        .with_columns(trading_date="date")
        .sort("date")
    )
    trading_date = (
        universe.select("excntry", "date")
        .unique()
        .with_columns(eom=eom)
        .sort("date")
        .join_asof(days, on="date", by=["excntry", "eom"], strategy="forward")
        .join(
            days.group_by("excntry", "eom").agg(month_last=pl.col("date").max()),
            on=["excntry", "eom"],
            how="inner",
        )
        .select("excntry", "date", trading_date=pl.coalesce("trading_date", "month_last"))
    )
    rows = universe.join(trading_date, on=["excntry", "date"], how="inner")
    moved = rows.filter(pl.col("date") != pl.col("trading_date")).select(key).unique()
    combined = (
        rows.join(moved, on=key, how="semi")
        .sort([*key, "date"])
        .group_by(key)
        .agg(
            pl.exclude("date", "ret", "me", "ret_lag_dif").last(),
            ret=pl.when(pl.col("ret").is_not_null().any()).then(
                (1.0 + pl.col("ret").fill_null(0.0)).product() - 1.0
            ),
            me=pl.col("me").drop_nulls().last(),
            ret_lag_dif=pl.col("ret_lag_dif").drop_nulls().first()
            + (
                pl.col("date").last()
                - pl.col("date").filter(pl.col("ret_lag_dif").is_not_null()).first()
            ).dt.total_days(),
        )
    )
    return pl.concat(
        [
            frame.with_columns(date="trading_date").select(cols)
            for frame in (rows.join(moved, on=key, how="anti"), combined)
        ],
        how="vertical_relaxed",
    )


def build_ff_firm_panel(paths: DataPaths, freq: Literal["monthly", "daily"]) -> pl.DataFrame:
    """
    Description:
        The FF panel: one row per unit and date in the FF universe, with the same
        aggregation in every country; it forms the portfolios and holds UMD (the
        June legs hold each class, build_ff_return_data). A US firm combines
        its share classes as
        securities in a portfolio: the return weighted by each class's ME at t-1
        over classes with a return and a positive weight, ME JKP's me_company
        where the rows carry it (US monthly) and otherwise the sum of the rows'
        me, and in the breakpoint pool if any row is in bp_pool and passes
        bp_screen. A unit with one row
        that date keeps that row's values, so elsewhere the panel is the security's
        own rows. Rows without ME stay in: momentum counts a priced row whose shares
        are missing. A class priced before the month's last trading day (last_day_prc
        false) has no ME or price in the panel, so it can't form a portfolio that
        month (the June and December sorts, UMD's t-1 ME and t-13 price); its returns
        still count in the holdings (build_ff_return_data). ret, which the momentum
        signal compounds, takes every row; ret_held, the return UMD holds, only the
        rows in the sample at the start of the period (in_sample_at_start), so it is
        null when no class was (load_factor_universe). Daily rows are on the
        country's trading days (move_to_trading_days), so the momentum windows
        count trading days and UMD holds on the dates the other daily factors do.
    Steps:
        1) load_factor_universe, daily on trading days (move_to_trading_days); null
           me, me_company and prc where last_day_prc is false.
        2) Aggregate to (excntry, id, date).
    Output:
        Eager [excntry, id, date, ret, ret_held, me, prc, ret_lag_dif, bp_pool]; prc
        is the largest |price|, used only to check that a price exists.
    """
    me = pl.col("me")
    held = pl.col("in_sample_at_start")
    ok = pl.col("ret").is_not_null() & (pl.col("w_cls") > 0)

    def class_vw_ret(rows: pl.Expr) -> pl.Expr:
        return safe_div(
            (pl.col("ret") * pl.col("w_cls")).filter(rows).sum(),
            pl.col("w_cls").filter(rows).sum(),
            "ret",
        )

    universe = load_factor_universe(paths, freq)
    if freq == "daily":
        universe = move_to_trading_days(paths, universe)
    return (
        universe.with_columns(pl.when("last_day_prc").then(pl.col("me", "me_company", "prc")))
        .group_by("excntry", "id", "date")
        .agg(
            ret=pl.when(pl.len() == 1).then(pl.col("ret").first()).otherwise(class_vw_ret(ok)),
            ret_held=pl.when(pl.len() == 1)
            .then(pl.col("ret").filter(held).first())
            .otherwise(class_vw_ret(ok & held)),
            me=pl.coalesce(
                pl.col("me_company").max(), pl.when(me.is_not_null().any()).then(me.sum())
            ),
            prc=pl.col("prc").abs().max(),
            ret_lag_dif=pl.col("ret_lag_dif").max(),
            bp_pool=(pl.col("bp_pool") & pl.col("bp_screen")).any(),
        )
        .collect()
    )


def load_jkp_annual_accounting(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        JKP's annual accounting at each fiscal record, for the FF loaders. FF
        operating profitability divides JKP's ope_x by book equity plus minority
        interest: Fama and French (2015) divide by book equity alone, and French's
        data library now adds minority interest; we follow the data library.
    Steps:
        1) acc_std_ann report rows: be_x and op = ope_x / (be_x + MI), null when
           be_x is (BE <= 0) or be_x + MI <= 0, with MI = coalesce(mibt, mib + mibn)
           and missing parts 0. A negative denominator would flip OP's sign, so a
           loss-making firm would sort as robust.
           Since 2009 Compustat splits minority interest into redeemable (mib) and
           non-redeemable (mibn) parts, with mibt = mib + mibn; before 2009 mib is
           the total.
        2) Left-join at_gr1 from achars_world at the record's first public_date.
    Output:
        Eager [gvkey, datadate, be_x, op, at_gr1], keyed (gvkey, datadate), USD
        (acc_std_ann is built with convert_to_usd=1). be_x is null when BE <= 0 or
        its inputs are missing.
    """
    mi = pl.coalesce(pl.col("mibt"), pl.col("mib").fill_null(0.0) + pl.col("mibn").fill_null(0.0))
    at_gr1 = (
        pl.scan_parquet(paths.interim_dir / "achars_world.parquet")
        .select("gvkey", "datadate", "public_date", "at_gr1")
        .sort("gvkey", "datadate", "public_date")
        .unique(["gvkey", "datadate"], keep="first", maintain_order=True)
        .drop("public_date")
    )
    return (
        pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet")
        .filter(pl.col("source").is_not_null())
        .select(
            "gvkey",
            "datadate",
            "be_x",
            op=safe_div(pl.col("ope_x"), pl.col("be_x") + mi, "op", mode=3),
        )
        .join(at_gr1, on=["gvkey", "datadate"], how="left")
        .collect()
    )


def select_fiscal_records(jkp_acc: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        Worldwide BE/OP/INV for the FF characteristics in every country: the fiscal
        records a security can take from JKP's annual accounting at each June sort,
        with JKP's values at that record. A record first enters the sort of June
        30 the year after its datadate (formation_eom), so the sort sees the records
        of one calendar year. latest marks the latest of them (a change of fiscal
        year-end can give two in one calendar year), which US securities take;
        latest_known the latest one known at that sort (add_known_at_june), which
        other securities take.
    Steps:
        1) jkp_acc (load_jkp_annual_accounting, add_known_at_june) holds JKP's
           records, Global over North America where both report the same datadate
           (add_helper_vars).
        2) be = be_x: null when BE <= 0, so the DFF splice can fill that year.
        3) Records with no BE, OP or INV drop; then latest and latest_known per
           (gvkey, formation_eom), keeping the records with either.
    Output:
        Eager [gvkey, datadate, formation_eom, be, op, inv, latest, latest_known] (BE
        in USD, OP/INV unitless), at most two records per (gvkey, formation_eom). Securities reach
        these records through link_accounting_to_securities.
    """
    sort = ["gvkey", "formation_eom"]
    return (
        jkp_acc.lazy()
        .select(
            "gvkey",
            "datadate",
            "op",
            "known_at_june",
            formation_eom=pl.date(pl.col("datadate").dt.year() + 1, 6, 30),
            be="be_x",
            inv="at_gr1",
        )
        .filter(
            pl.col("be").is_not_null() | pl.col("op").is_not_null() | pl.col("inv").is_not_null()
        )
        .with_columns(
            latest=pl.col("datadate") == pl.col("datadate").max().over(sort),
            latest_known=(
                pl.col("datadate")
                == pl.col("datadate").filter(pl.col("known_at_june")).max().over(sort)
            ).fill_null(False),
        )
        .filter(pl.col("latest") | pl.col("latest_known"))
        .select("gvkey", "datadate", "formation_eom", "be", "op", "inv", "latest", "latest_known")
        .sort("gvkey", "datadate")
        .collect()
    )


def add_known_at_june(jkp_acc: pl.DataFrame, announced: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        Whether each of JKP's annual records is known at the June sort it would
        feed: a record of calendar year y feeds the June y+1 sort, so a record
        announced after June 30, y+1 is not known at that sort.
    Steps:
        1) Left-join each record's announcement (_report_announcements) on (gvkey,
           fiscal year-end month).
        2) known_at_june: announced by June 30 of the year after its datadate, or
           without an announcement date.
    Output:
        Eager jkp_acc rows plus known_at_june.
    """
    return (
        jkp_acc.lazy()
        .join(
            announced,
            left_on=["gvkey", pl.col("datadate").dt.month_end()],
            right_on=["gvkey", "fye"],
            how="left",
        )
        .select(
            *jkp_acc.columns,
            known_at_june=pl.col("announced").is_null()
            | (pl.col("announced") <= pl.date(pl.col("datadate").dt.year() + 1, 6, 30)),
        )
        .collect()
    )


def load_security_gvkeys(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        The gvkey each security carries each month in world_msf (for a US CRSP
        security, JKP's CCM link), the table every builder links reports through.
    Steps:
        1) world_msf, one row per security-month; gvkey null where the security has
           none that month; us = excntry USA; crsp = a CRSP row.
    Output:
        Lazy [id, eom, excntry, gvkey, us, crsp].
    """
    return pl.scan_parquet(paths.interim_dir / "world_msf.parquet").select(
        pl.col("id").cast(pl.Int64),
        "eom",
        "excntry",
        gvkey=pl.col("gvkey").cast(pl.Utf8),
        us=pl.col("excntry") == US_EXCNTRY,
        crsp=pl.col("source_crsp") == 1,
    )


def link_accounting_to_securities(paths: DataPaths, comp: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        Fiscal records for every security, linked through the gvkey JKP attaches to
        it in world_msf (for a US CRSP security, JKP's CCM link).
    Steps:
        1) A record links through the gvkey on the security's row at its
           formation_eom (the June it first enters a sort, select_fiscal_records).
        2) Early links, US CRSP, June formations FF_CCM_BACKDATE_FROM..THROUGH: when
           the June row has no gvkey, the permno's first gvkey, if it starts after the
           formation and within FF_CCM_BACKDATE_MAX_YEARS of it. Compustat backfilled
           statements of the early 1960s for firms whose link starts years later.
        3) Inner-join comp (select_fiscal_records) on (gvkey, formation_eom), keeping
           the security's record: the latest for a US security (excntry USA, from
           CRSP or not), French's timing, and the latest known at the June sort for
           others, so a late record gives way to the next candidate: an earlier
           record of the same calendar year, or the fiscal year-end link. The June
           row is unique per security and June, so the result is too.
        4) A security with a June row and no record from steps 1-3 takes the latest
           record with that formation_eom by the same rule, linked at the fiscal
           year-end:
           a report goes to the securities that carried its gvkey at the end of its
           fiscal period. This covers a link that ended or moved between the fiscal
           year-end and June.
    Output:
        Eager [gvkey, id, formation_eom, datadate, be, op, inv, crsp]; id is the
        security, the permno for CRSP.
    """
    security_gvkeys = load_security_gvkeys(paths)
    june = security_gvkeys.filter(pl.col("eom").dt.month() == 6).with_columns(
        formation_eom=pl.col("eom")
    )
    first = (
        security_gvkeys.filter(pl.col("crsp") & pl.col("gvkey").is_not_null())
        .sort("id", "eom")
        .group_by("id")
        .agg(first_eom=pl.col("eom").first(), first_gvkey=pl.col("gvkey").first())
    )
    early = (
        june.filter(
            pl.col("crsp")
            & pl.col("gvkey").is_null()
            & pl.col("eom").dt.year().is_between(FF_CCM_BACKDATE_FROM, FF_CCM_BACKDATE_THROUGH)
        )
        .join(first, on="id", how="inner")
        .filter(
            (pl.col("first_eom") > pl.col("eom"))
            & (pl.col("first_eom") <= pl.col("eom").dt.offset_by(f"{FF_CCM_BACKDATE_MAX_YEARS}y"))
        )
        .select("id", "formation_eom", "us", gvkey="first_gvkey", crsp=pl.lit(True))
    )
    link = pl.concat(
        [
            june.filter(pl.col("gvkey").is_not_null()).select(
                "id", "formation_eom", "us", "gvkey", "crsp"
            ),
            early,
        ],
        how="vertical_relaxed",
    )
    cols = ["gvkey", "id", "formation_eom", "datadate", "be", "op", "inv", "crsp"]
    records = comp.lazy().with_columns(pl.col("gvkey").cast(pl.Utf8))
    security_record = (
        pl.when(pl.col("us").fill_null(False)).then("latest").otherwise("latest_known")
    )
    at_june = (
        link.join(records, on=["gvkey", "formation_eom"], how="inner")
        .filter(security_record)
        .select(cols)
    )
    period_end = pl.col("datadate").dt.month_end()
    at_fiscal_end = (
        records.join(security_gvkeys, left_on=["gvkey", period_end], right_on=["gvkey", "eom"])
        .filter(security_record)
        .join(june.select("id", "formation_eom"), on=["id", "formation_eom"], how="semi")
        .join(at_june, on=["id", "formation_eom"], how="anti")
        .sort("id", "formation_eom", "datadate")
        .unique(["id", "formation_eom"], keep="last", maintain_order=True)
        .select(cols)
    )
    return pl.concat([at_june, at_fiscal_end]).sort("id", "formation_eom").collect()


def link_fiscal_records(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        Each security's fiscal records from JKP's annual accounting, the chain every
        builder that sorts on annual accounting shares.
    Steps:
        1) JKP's annual accounting (load_jkp_annual_accounting), flagged known or
           not at the June sort (add_known_at_june).
        2) The candidate records per (gvkey, formation_eom) (select_fiscal_records).
        3) Linked to securities (link_accounting_to_securities).
    Output:
        Eager [gvkey, id, formation_eom, datadate, be, op, inv, crsp], one record
        per security and June sort.
    """
    jkp_acc = add_known_at_june(load_jkp_annual_accounting(paths), _report_announcements(paths))
    return link_accounting_to_securities(paths, select_fiscal_records(jkp_acc))


def load_dff_be(path: Path) -> pl.DataFrame:
    """
    Description:
        Parse the Davis-Fama-French hand-collected Moody's book equity file
        into a long Polars DataFrame. Missing values (-99.990) become null.
        Distributed via Ken French's data library:
        https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html#BookEquity
        The BE columns are the years from DFF_BE_FIRST_YEAR, one per field after
        the three id fields.
    Steps:
        1) Read each line as one string; collapse whitespace; split to a list.
        2) Year range from DFF_BE_FIRST_YEAR and the field count.
        3) Name fields; unpivot BE columns to long; null -99.990; cast dtypes.
    Output:
        DataFrame: permno (i64), year (i32), be (f64 nullable, $ millions).
        BE for year t is publicly available by June 30 of year t.
    """
    raw = pl.read_csv(path, has_header=False, separator="\x01", new_columns=["raw"]).with_columns(
        pl.col("raw").str.strip_chars().str.replace_all(r"\s+", " ").str.split(" ")
    )

    n_fields = raw.select(pl.col("raw").list.len().unique()).to_series()
    if len(n_fields) != 1:
        msg = f"ragged records: field counts {sorted(n_fields)}"
        raise ValueError(msg)
    years = [DFF_BE_FIRST_YEAR + i for i in range(n_fields[0] - 3)]

    fields = ["permno", "first_moody_year", "last_moody_year", *[f"be_{y}" for y in years]]
    return (
        raw.with_columns(pl.col("raw").list.to_struct(fields=fields))
        .unnest("raw")
        .unpivot(
            index="permno",
            on=[f"be_{y}" for y in years],
            variable_name="year",
            value_name="be",
        )
        .with_columns(
            pl.col("permno").cast(pl.Int64),
            pl.col("year").str.strip_prefix("be_").cast(pl.Int32),
            pl.when(pl.col("be").cast(pl.Float64) == -99.99)
            .then(None)
            .otherwise(pl.col("be"))
            .cast(pl.Float64)
            .alias("be"),
        )
        .sort(["permno", "year"])
    )


def add_dff_book_equity(comp_ccm: pl.DataFrame, dff_path: Path) -> pl.DataFrame:
    """
    Description:
        Union the DFF hand-collected Moody's BE with the linked Compustat records, to
        extend coverage back to 1926. DFF rows are keyed by permno, the id of a CRSP
        security, so they match only CRSP records (crsp true). be = coalesce(Compustat,
        DFF) on (id, formation_eom, crsp): the DFF BE fills sorts with no Compustat record or a
        null Compustat BE, as in Davis, Fama and French (2000); a Compustat record keeps
        its op and inv.
    Steps:
        1) DFF rows with BE >= 0 and crsp true; DFF be(t), public by June 30 of t,
           enters the June t sort (formation_eom), with December t-1 ME.
        2) Compustat records with a null BE take the DFF BE on (id, formation_eom, crsp).
        3) DFF rows with no Compustat record on (id, formation_eom, crsp) are appended,
           with null gvkey, datadate, op and inv.
    Output:
        Eager [gvkey, id, formation_eom, datadate, be, op, inv, crsp].
    """
    keep = ["op", "inv"]
    select_cols = ["gvkey", "id", "formation_eom", "datadate", "be", *keep, "crsp"]
    dff = (
        load_dff_be(dff_path)
        .rename({"permno": "id"})
        # Negative DFF BE is dropped; BE == 0 flows through and is later
        # excluded by the beme > 0 eligibility rule.
        .filter(pl.col("be").is_not_null() & (pl.col("be") >= 0))
        .with_columns(
            datadate=pl.lit(None, dtype=pl.Date),
            formation_eom=pl.date(pl.col("year"), 6, 30),
            gvkey=pl.lit(None, dtype=pl.Utf8),
            crsp=pl.lit(True),
            **{c: pl.lit(None, dtype=pl.Float64) for c in keep},
        )
        .select(select_cols)
    )
    # be = coalesce(comp.be, dff.be) on (id, formation_eom, crsp); the Compustat row keeps
    # its op/inv.
    keys = ["id", "formation_eom", "crsp"]
    comp_pool = (
        comp_ccm.select(select_cols)
        .join(dff.select([*keys, "be"]).rename({"be": "_be_dff"}), on=keys, how="left")
        .with_columns(be=pl.coalesce("be", "_be_dff"))
        .drop("_be_dff")
    )
    dff_only = dff.join(comp_pool.select(keys), on=keys, how="anti")
    return pl.concat([comp_pool, dff_only], how="vertical_relaxed")


def compute_ff_annual_characteristics(paths: DataPaths, panel: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        FF book equity, operating profitability, investment, December ME and B/M
        for every unit in world_msf, in the FF universe or not, keyed by the
        June sort they feed (formation_eom): the June y sort uses the records of
        calendar year y-1 and December y-1 ME. The June sorts read this table and keep the units in
        the universe that December (dec_universe). A US CRSP security's records
        belong to its company, the permco in world_msf, so every share class of a
        company carries the company's values.
    Steps:
        1) The sort's records (link_fiscal_records; outside the US the latest
           record known at the June y sort), with the DFF BE of US CRSP permnos
           (add_dff_book_equity), mapped to the unit (the permco for a CRSP security, else the security; a
           security not in world_msf has no unit and drops). A unit-June with several
           records keeps the Compustat record (one with BE, then the latest fiscal
           year-end, then the class with the larger June ME, then gvkey, then
           security), whose BE already includes its own permno's DFF BE
           (add_dff_book_equity); a DFF record on another class fills BE only when the
           Compustat BE is missing.
        2) December y-1 ME, kept when > 0: the panel's for a unit in the FF universe
           that December (dec_universe), else the unit's world_msf December rows,
           aggregated as in build_ff_firm_panel (a US company's me_company, else the
           sum of its rows' me). The B/M, OP and INV sorts need dec_universe.
        3) Full join on (id, formation_eom); beme = be / dec_me.
    Output:
        Eager [id, formation_eom, be, op, inv, dec_me, dec_universe, beme].
    """
    acc_cols = ["be", "op", "inv"]
    crsp = pl.col("source_crsp") == 1
    world_msf = pl.scan_parquet(paths.interim_dir / "world_msf.parquet").with_columns(
        security=pl.col("id").cast(pl.Int64),
        id=pl.when(crsp).then(pl.col("permco")).otherwise(pl.col("id")).cast(pl.Int64),
    )
    unit = world_msf.select("security", "id").drop_nulls().unique()
    june_me = world_msf.filter(pl.col("eom").dt.month() == 6).select(
        "security", formation_eom="eom", june_me="me"
    )
    records = (
        link_fiscal_records(paths)
        .pipe(add_dff_book_equity, get_dff_be_path())
        .lazy()
        .rename({"id": "security"})
        .join(unit, on="security", how="inner")
    )
    compustat = (
        records.filter(pl.col("gvkey").is_not_null())
        .join(june_me, on=["security", "formation_eom"], how="left")
        .sort(
            "id",
            "formation_eom",
            pl.col("be").is_null(),
            "datadate",
            "june_me",
            "gvkey",
            "security",
            descending=[False, False, False, True, True, False, False],
            nulls_last=True,
        )
        .unique(["id", "formation_eom"], keep="first", maintain_order=True)
    )
    dff = (
        records.filter(pl.col("gvkey").is_null())
        .sort("id", "formation_eom", "security")
        .unique(["id", "formation_eom"], keep="first", maintain_order=True)
        .select("id", "formation_eom", be_dff="be")
    )
    accounting = compustat.join(dff, on=["id", "formation_eom"], how="full", coalesce=True).select(
        "id", "formation_eom", pl.coalesce("be", "be_dff").alias("be"), "op", "inv"
    )
    me = pl.col("me")
    world_december = (
        world_msf.filter(pl.col("id").is_not_null() & (pl.col("eom").dt.month() == 12))
        .group_by("id", formation_eom=pl.col("eom").dt.offset_by("6mo"))
        .agg(
            world_me=pl.coalesce(
                pl.col("me_company").filter(crsp).max(),
                pl.when(me.is_not_null().any()).then(me.sum()),
            )
        )
        .filter(pl.col("world_me") > 0)
    )
    december = (
        panel.lazy()
        .filter((pl.col("date").dt.month() == 12) & (me > 0))
        .select("id", formation_eom=pl.col("date").dt.offset_by("6mo"), universe_me="me")
        .join(world_december, on=["id", "formation_eom"], how="full", coalesce=True)
        .select(
            "id",
            "formation_eom",
            dec_me=pl.coalesce("universe_me", "world_me"),
            dec_universe=pl.col("universe_me").is_not_null(),
        )
    )
    return (
        accounting.join(december, on=["id", "formation_eom"], how="full", coalesce=True)
        .select("id", "formation_eom", *acc_cols, "dec_me", pl.col("dec_universe").fill_null(False))
        .with_columns(beme=safe_div(pl.col("be"), pl.col("dec_me"), "beme"))
        .sort("id", "formation_eom")
        .collect()
    )


def ff_sort_definitions() -> dict[str, tuple[str, list[str], pl.Expr]]:
    """
    Description:
        The four FF sorts. B/M, OP and INV form in June; momentum forms every period.
        - B/M: positive beme and June ME, and the unit in the FF universe in
          December t-1 with positive ME (dec_universe).
        - OP and INV: positive June ME and dec_universe (French requires June and
          December t-1 ME for all four FF5 sorts); OP also needs positive BE and
          positive BE plus minority interest.
        - Momentum: the 2-12 signal, which compute_ff_momentum_signal gives only
          with positive ME at t-1.
    Steps:
        1) One entry per sort.
    Output:
        {sort: (signal column, portfolio labels from low to high signal, eligibility)}.
    """
    me_ok = pl.col("me") > 0
    dec_ok = pl.col("dec_universe").fill_null(False)
    return {
        "bm": ("beme", ["L", "M", "H"], (pl.col("beme") > 0) & me_ok & dec_ok),
        "op": (
            "op",
            ["W", "N", "R"],
            me_ok & dec_ok & (pl.col("be") > 0) & pl.col("op").is_not_null(),
        ),
        "inv": ("inv", ["C", "N", "A"], me_ok & dec_ok & pl.col("inv").is_not_null()),
        "mom": ("mom_2_12", ["L", "N", "H"], pl.col("mom_2_12").is_not_null()),
    }


def size_breakpoints(frame: pl.DataFrame, size_pool: pl.Expr, min_stocks_bp: int) -> pl.DataFrame:
    """
    Description:
        The size median per (excntry, date) over the builder's size pool (FF's is
        its breakpoint pool, bp_pool) with ME > 0, with min_stocks_bp stocks in
        every country.
    Steps:
        1) One country_breakpoints call over the pool rows.
    Output:
        [excntry, date, sizemedn], one row per country-date with enough stocks.
    """
    keys = ["excntry", "date"]
    spec = [("me", 0.50, "sizemedn")]
    pool = frame.filter(size_pool & (pl.col("me") > 0))
    return country_breakpoints(pool, spec, group_keys=keys, min_stocks=min_stocks_bp)


def compute_breakpoints(
    frame: pl.DataFrame,
    size_pool: pl.Expr,
    sorts: dict[str, tuple[str, pl.Expr]],
    min_stocks_bp: int,
) -> pl.DataFrame:
    """
    Description:
        Per-country breakpoints at each formation date: the size median over
        size_pool (size_breakpoints), whatever the stock's sort
        eligibility, and the 30th and 70th percentiles of each sort's signal over
        the bp_pool stocks eligible for that sort. sorts maps a sort name to its
        signal column and eligibility expression. A breakpoint needs min_stocks_bp
        pool stocks. The sorts are independent: a country-date with the size
        median forms each sort that has its own breakpoints.
    Steps:
        1) Size median per (excntry, date) (size_breakpoints).
        2) Each sort's 30/70 breakpoints, left-joined to the size median.
    Output:
        [excntry, date, sizemedn, <sort>_lo, <sort>_hi for each sort].
    """
    keys = ["excntry", "date"]
    out = size_breakpoints(frame, size_pool, min_stocks_bp)
    for sort, (signal, eligible) in sorts.items():
        bps = country_breakpoints(
            frame.filter(pl.col("bp_pool") & eligible),
            [(signal, FACTOR_BP_LO_Q, f"{sort}_lo"), (signal, FACTOR_BP_HI_Q, f"{sort}_hi")],
            group_keys=keys,
            min_stocks=min_stocks_bp,
        )
        out = out.join(bps, on=keys, how="left")
    return out


def _assign_bucket(
    val: str,
    breaks: list[str],
    labels: list[str] | list[int],
    *,
    ties: Literal["lower", "upper"] = "lower",
) -> pl.Expr:
    """
    Description:
        Ladder label of `val`: labels[i] for the first breaks[i] with val <= breaks[i]
        (ties="lower"; val < breaks[i] with ties="upper", so a value on a breakpoint
        goes to the bucket above), else labels[-1]. Null when val is null or the
        first breakpoint is, i.e. the group has no breakpoints. Labels are strings
        (FF: "S", "L") or integers (HXZ: 1, 2, 3).
    Steps:
        1) Check len(labels) == len(breaks) + 1.
        2) Null without a value or breakpoints; then one when-branch per breakpoint.
    Output:
        A label expression.
    """
    if len(labels) != len(breaks) + 1:
        raise ValueError("labels must have exactly one more entry than breaks")
    below = operator.le if ties == "lower" else operator.lt
    out = (
        pl.when(pl.col(val).is_null() | pl.col(breaks[0]).is_null())
        .then(pl.lit(None))
        .when(below(pl.col(val), pl.col(breaks[0])))
        .then(pl.lit(labels[0]))
    )
    for br, lab in zip(breaks[1:], labels[1:-1], strict=True):
        out = out.when(below(pl.col(val), pl.col(br))).then(pl.lit(lab))
    return out.otherwise(pl.lit(labels[-1]))


def assign_ff_portfolios(
    frame: pl.DataFrame, breaks: pl.DataFrame, sorts: list[str]
) -> pl.DataFrame:
    """
    Description:
        Each unit's portfolio in each sort at the formation date: S or B by the size
        median, then the sort's label by its 30/70 breakpoints, e.g. "SH". Null when
        the unit is not eligible for the sort or the country-date has no breakpoints
        for it.
    Steps:
        1) Inner-join the breakpoints on (excntry, date).
        2) One <sort>_port column per sort; the breakpoint columns are dropped.
    Output:
        frame's rows in country-dates with breakpoints, plus <sort>_port per sort.
    """
    size = _assign_bucket("me", ["sizemedn"], ["S", "B"])
    ports = {}
    for sort in sorts:
        signal, labels, eligible = ff_sort_definitions()[sort]
        ports[f"{sort}_port"] = pl.when(eligible).then(
            size + _assign_bucket(signal, [f"{sort}_lo", f"{sort}_hi"], labels)
        )
    return (
        frame.join(breaks, on=["excntry", "date"], how="inner")
        .with_columns(**ports)
        .drop([c for c in breaks.columns if c not in ("excntry", "date")])
    )


def assign_ff_june_portfolios(
    monthly_panel: pl.DataFrame, annual_characteristics: pl.DataFrame, min_stocks_bp: int
) -> pl.DataFrame:
    """
    Description:
        The June portfolio assignments for the B/M, OP and INV sorts, formed once a
        year and held from July to June at both frequencies.
    Steps:
        1) June rows of the monthly panel, left-joined to the annual
           characteristics (compute_ff_annual_characteristics), so stocks without
           accounting stay in the size-breakpoint pools; the size pool is the
           breakpoint pool.
        2) Breakpoints per country and June (compute_breakpoints).
        3) Assignments (assign_ff_portfolios).
    Output:
        Eager: the June rows in country-years with breakpoints, plus <sort>_port
        for each June sort.
    """
    june_characteristics = monthly_panel.filter(pl.col("date").dt.month() == 6).join(
        annual_characteristics,
        left_on=["id", "date"],
        right_on=["id", "formation_eom"],
        how="left",
    )
    sorts = {s: (ff_sort_definitions()[s][0], ff_sort_definitions()[s][2]) for s in FF_JUNE_SORTS}
    june_breakpoints = compute_breakpoints(
        june_characteristics, pl.col("bp_pool"), sorts, min_stocks_bp
    )
    return assign_ff_portfolios(june_characteristics, june_breakpoints, FF_JUNE_SORTS)


def compute_ff_momentum_filter(
    src: pl.LazyFrame, calendar: pl.LazyFrame, min_rows: int
) -> pl.LazyFrame:
    """
    Description:
        Momentum eligibility on each stock's dates, the same in every country: a
        price at the window's start date, a good return at its end date, ME > 0 at
        the formation date, and at least `min_rows` rows in (start, end]. me_lag1 and
        pool_lag1 (bp_pool) come from the row at the formation date. A -100% return
        in (start, end] makes the stock ineligible, since its log return is
        undefined. calendar gives, per (excntry, date), start_date, end_date and
        formation_date.
    Steps:
        1) Per (excntry, id): row number, cumulative log return and cumulative
           count of -100% returns, in date order.
        2) Read the stock's rows at start_date, end_date and formation_date by date,
           not by row shift, because interior rows may be missing.
        3) Eligibility from the conditions above.
    Output:
        [excntry, id, date, me_lag1, pool_lag1, cum_log_start, cum_log_end, eligible_mom].
    """
    by = ["excntry", "id"]
    s = src.sort([*by, "date"]).with_columns(
        rn=pl.int_range(pl.len()).over(by, order_by="date"),
        cum_log=pl.col("log_ret").cum_sum().over(by, order_by="date"),
        cum_wipe=pl.col("wipe").cum_sum().over(by, order_by="date"),
    )

    n_rows = pl.col("rn_end") - pl.col("rn_start")
    endpoints_ok = pl.col("prc_start") & pl.col("good_end")
    no_wipe = pl.col("wipe_end") == pl.col("wipe_start")
    return (
        s.select(*by, "date")
        .join(calendar, on=["excntry", "date"], how="left")
        .join(
            s.select(
                *by,
                start_date="date",
                rn_start="rn",
                prc_start="has_prc",
                cum_log_start="cum_log",
                wipe_start="cum_wipe",
            ),
            on=[*by, "start_date"],
            how="left",
        )
        .join(
            s.select(
                *by,
                end_date="date",
                rn_end="rn",
                good_end="good_ret",
                cum_log_end="cum_log",
                wipe_end="cum_wipe",
            ),
            on=[*by, "end_date"],
            how="left",
        )
        .join(
            s.select(*by, formation_date="date", me_lag1="me", pool_lag1="bp_pool"),
            on=[*by, "formation_date"],
            how="left",
        )
        .select(
            *by,
            "date",
            "me_lag1",
            "pool_lag1",
            "cum_log_start",
            "cum_log_end",
            eligible_mom=(
                endpoints_ok & no_wipe & (pl.col("me_lag1") > 0) & (n_rows >= min_rows)
            ).fill_null(False),
        )
    )


def compute_ff_momentum_signal(
    panel: pl.DataFrame, rows: pl.DataFrame, freq: Literal["monthly", "daily"]
) -> pl.DataFrame:
    """
    Description:
        The prior (2-12) return of each factor row, the same rule in every country,
        judged on the panel, every universe row with or without ME. Eligibility
        follows French's detail pages (a price at the window start, a good return at
        its end, ME at t-1), except that instead of requiring the stock listed
        throughout the window, every country needs
        FF_UMD_MIN_MONTHS/DAYS rows in it (compute_ff_momentum_filter); periods outside the
        universe count as missing. The signal compounds the unit's returns, a
        missing return as 0 and a return spanning a gap in full, so the first return
        after a halt counts: monthly t-12..t-2 in calendar months, daily t-250..t-21
        in the country's trading dates (French's daily detail).
        A window holding a -100% return has no signal.
        UMD builds this signal rather than reading JKP's ret_12_1, which covers the
        same t-12..t-2 window, for three reasons: the US unit is the company
        (permco), so a multi-class company's return compounds at company level,
        while ret_12_1 is per security (the two agree for single-class firms);
        months outside the FF universe count as missing in every country, while
        ret_12_1 compounds every month of the security's history, so a stock
        entering the universe (e.g. after a redomicile or a de-SPAC) is not sorted
        at once on returns from before it entered; and the daily signal needs the
        country's trading-day window t-250..t-21.
    Steps:
        1) Per panel row: has_prc (prc > 0), good_ret (a return spanning at most max_gap),
           log_ret, wipe (a -100% return, whose log_ret counts as 0).
        2) Calendar per (excntry, date): the window's start and end dates and the
           formation date, months back or the country's trading dates back;
           compute_ff_momentum_filter.
        3) Join to the factor rows; me and w become ME at t-1, UMD's size and weight,
           and bp_pool the breakpoint pool at t-1, so the sort uses only what is
           known at formation.
    Output:
        Eager [excntry, id, date, ret, bp_pool, me, w, mom_2_12].
    """
    src = panel.lazy().select(
        "excntry",
        "id",
        "date",
        "me",
        "bp_pool",
        has_prc=pl.col("prc") > 0,
        good_ret=pl.col("ret").is_not_null() & (pl.col("ret_lag_dif") <= _max_return_gap(freq)),
        log_ret=pl.when(pl.col("ret") > -1.0).then((1.0 + pl.col("ret")).log()).otherwise(0.0),
        wipe=(pl.col("ret") <= -1.0).fill_null(False).cast(pl.Int64),
    )
    target = rows.lazy().select("excntry", "id", "date", "ret")
    if freq == "monthly":
        start, end, min_rows = FF_UMD_MONTHLY_LOOKBACK, FF_UMD_MONTHLY_SKIP, FF_UMD_MIN_MONTHS

        def back(n: int) -> pl.Expr:
            return pl.col("date").dt.offset_by(f"-{n}mo").dt.month_end()
    else:
        start, end, min_rows = FF_UMD_DAILY_LOOKBACK, FF_UMD_DAILY_SKIP, FF_UMD_MIN_DAYS

        def back(n: int) -> pl.Expr:
            return pl.col("date").shift(n).over("excntry", order_by="date")

    calendar = (
        src.select("excntry", "date")
        .unique()
        .with_columns(start_date=back(start), end_date=back(end), formation_date=back(1))
    )
    mom = (pl.col("cum_log_end") - pl.col("cum_log_start")).exp() - 1.0
    return (
        target.join(
            compute_ff_momentum_filter(src, calendar, min_rows),
            on=["excntry", "id", "date"],
            how="left",
        )
        .select(
            "excntry",
            "id",
            "date",
            "ret",
            bp_pool=pl.col("pool_lag1").fill_null(False),
            me="me_lag1",
            w="me_lag1",
            mom_2_12=pl.when(pl.col("eligible_mom").fill_null(False)).then(mom),
        )
        .collect()
    )


def assign_ff_momentum_portfolios(
    panel: pl.DataFrame, freq: Literal["monthly", "daily"], min_stocks_bp: int
) -> pl.DataFrame:
    """
    Description:
        The UMD portfolio assignments at one frequency, re-formed every period. UMD
        holds the panel's units, with a return spanning a gap nulled, and holds a
        return only from the classes in the sample at the period's start (the
        panel's ret_held); the signal compounds every universe return (ret).
    Steps:
        1) Momentum signal (compute_ff_momentum_signal) on every panel row; the
           size pool is the breakpoint pool.
        2) Breakpoints per country and period (compute_breakpoints).
        3) Assignments (assign_ff_portfolios).
    Output:
        Eager: the momentum rows in country-periods with breakpoints, plus
        mom_port.
    """
    rows = panel.select(
        "excntry",
        "id",
        "date",
        ret=pl.when(pl.col("ret_lag_dif") <= _max_return_gap(freq)).then(pl.col("ret_held")),
    )
    momentum_data = compute_ff_momentum_signal(panel, rows, freq)
    signal, _, eligible = ff_sort_definitions()["mom"]
    momentum_breakpoints = compute_breakpoints(
        momentum_data, pl.col("bp_pool"), {"mom": (signal, eligible)}, min_stocks_bp
    )
    return assign_ff_portfolios(momentum_data, momentum_breakpoints, ["mom"])


def build_ff_return_data(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        The monthly rows the June portfolios hold, with FF value weights (the daily
        rows are these holdings, build_daily_return_data); the same rule in
        every country. The holding is the security: a US firm's classes are held
        separately, so the firm's weight is the sum of its classes' and a class that
        leaves takes its value with it (compute_ff_june_exits). A return spanning a gap (ret_lag_dif over one month) is nulled, not row-dropped, so the row's ME still
        serves formation and the weight lags. Fama and French hold each portfolio from
        July to June, so a stock's weight is its ME at the end of June grown by its
        total return since then (buy-and-hold): share issues, buybacks and share-count
        errors during the year don't move it.
    Steps:
        1) Monthly universe rows (load_factor_universe); null the gap-spanning returns.
           A row without ME stays: weights use ME at t-1 and June, never ME at t.
        2) The row's formation_eom: the June the July-June holding year was formed.
           me_base: ME on the holding's row before the year's first row, the end of
           June when it has a June row.
        3) w = me_base x the year's cumulative (1 + ret) up to t-1, a null ret
           compounding as 0; null unless ME at t-1 is positive.
        4) Listing gap: w is null when the previous row is not the previous period
           (_add_ff_contiguous), or when the security was not in the sample at the
           end of the previous month (in_sample_at_start, load_factor_universe), so
           it leaves its portfolios until the next June (compute_ff_june_exits).
    Output:
        Eager [excntry, id, sec, date, ret, w].
    """
    holding = ["excntry", "id", "sec"]
    holding_year = [*holding, "formation_eom"]
    return (
        load_factor_universe(paths, "monthly")
        .with_columns(
            ret=pl.when(pl.col("ret_lag_dif") <= _max_return_gap("monthly")).then(pl.col("ret"))
        )
        .sort([*holding, "date"])
        .pipe(_add_ff_contiguous, "monthly", holding)
        .with_columns(
            formation_eom=formation_eom(),
            me_lag1=pl.col("me").shift(1).over(holding, order_by="date"),
        )
        .with_columns(
            me_base=pl.col("me_lag1").first().over(holding_year, order_by="date"),
            growth=(1.0 + pl.col("ret").fill_null(0.0))
            .cum_prod()
            .over(holding_year, order_by="date"),
        )
        .select(
            *holding,
            "date",
            "ret",
            w=pl.when(
                pl.col("contiguous") & pl.col("in_sample_at_start") & (pl.col("me_lag1") > 0)
            ).then(
                pl.col("me_base")
                * pl.col("growth").shift(1).over(holding_year, order_by="date").fill_null(1.0)
            ),
        )
        .collect()
    )


@measure_time
def build_trading_day_returns(paths: DataPaths) -> None:
    """
    Description:
        Every world_dsf security's returns on its country's trading days, the table
        the factor builders' daily holdings read (build_daily_return_data). The
        trading days are JKP's daily market-return dates (market_returns,
        drop_non_trading_days), so the factors share the market factor's calendar.
        A return on another date compounds into the month's next trading day, or its
        last when none follows, so no return is lost and none leaves its month.
        DuckDB rather than Polars: nearly every (security, trading day) group has one
        row, and Polars' hash group_by over the ~486M groups needs ~240 GiB, DuckDB's
        ~70 GiB.
    Steps:
        1) Map each world_dsf date to a trading day of its country and month: the
           date itself or the next one (ASOF join), else the month's last. Dates in a
           month without trading days are dropped.
        2) Per security and trading day: the compounded return (a null return as 0)
           and the ME of the latest date with a non-null ME.
    Output:
        interim/world_dsf_trading_days.parquet: [excntry, sec, date, ret, me]; sec is
        the world_dsf id.
    """
    days = (paths.interim_dir / "market_returns_daily.parquet").as_posix()
    dsf = (paths.interim_dir / "world_dsf.parquet").as_posix()
    out = (paths.interim_dir / "world_dsf_trading_days.parquet").as_posix()
    with _duckdb_connect(paths) as con:
        con.execute(f"SET memory_limit = '{TRADING_DAYS_DUCKDB_MEMORY_LIMIT}'")
        con.execute(f"""
        COPY (
            WITH days AS (
                SELECT excntry, date, last_day(date) AS eom FROM read_parquet('{days}')
            ),
            month_last AS (
                SELECT excntry, eom, max(date) AS last_date FROM days GROUP BY excntry, eom
            ),
            dsf AS (
                SELECT excntry, CAST(id AS BIGINT) AS sec, date, ret, me
                FROM read_parquet('{dsf}')
            ),
            dates AS (SELECT DISTINCT excntry, date, last_day(date) AS eom FROM dsf),
            trading_day AS (
                SELECT d.excntry, d.date, coalesce(n.date, l.last_date) AS trading_date
                FROM dates AS d
                ASOF LEFT JOIN days AS n
                    ON d.excntry = n.excntry AND d.eom = n.eom AND d.date <= n.date
                JOIN month_last AS l ON d.excntry = l.excntry AND d.eom = l.eom
            )
            SELECT
                s.excntry,
                s.sec,
                t.trading_date AS date,
                product(1 + coalesce(s.ret, 0)) - 1 AS ret,
                arg_max(s.me, s.date) FILTER (WHERE s.me IS NOT NULL) AS me
            FROM dsf AS s
            JOIN trading_day AS t ON s.excntry = t.excntry AND s.date = t.date
            GROUP BY s.excntry, s.sec, t.trading_date
        ) TO '{out}' (FORMAT PARQUET)
        """)


def build_daily_return_data(
    paths: DataPaths,
    monthly_return_data: pl.DataFrame,
    weight: pl.Expr,
    label_cols: tuple[str, ...] = (),
) -> pl.DataFrame:
    """
    Description:
        The daily rows of monthly holdings: a holding with a monthly return and
        weight is held on every trading day of its country that month, with the
        caller's labels (label_cols of monthly_return_data, e.g. portfolios) on each
        day. Its daily weight is `weight`, evaluated per holding and month in date
        order over w_month (the monthly weight), ret (the day's return, 0 when
        missing) and me (the security's last world_dsf ME that day, null without
        one). For example:
        - grown (Fama-French): pl.col("w_month") * (1.0 + pl.col("ret")).cum_prod()
          .shift(1).fill_null(1.0), the monthly weight grown by the daily returns
          since the start of the month, so the daily portfolio returns compound to
          the monthly ones;
        - previous day's ME (Hou, Xue and Zhang): pl.when(pl.col("me") > 0)
          .then(pl.col("me")).forward_fill().shift(1).fill_null(pl.col("w_month"));
        - the monthly weight on every day (Stambaugh and Yuan): pl.col("w_month").
        The returns are the security's world_dsf returns on its country's trading
        days (build_trading_day_returns), whatever its daily flags: the monthly
        holdings already decide what is held, and a US class kept on its previous
        month's flags (in_sample_at_period_start_or_end) earns its returns to month
        end; a holding not in the sample at the month start has no monthly weight
        (in_sample_at_start), so no daily rows. A day without a return earns 0: a
        stock that stops trading mid-month is held at its last price to month end,
        as its monthly return is, and a return spanning days without a row is kept
        whole.
    Steps:
        1) The monthly rows with a return and a positive weight.
        2) The held rows on each trading day of their month, with the security's
           return that day (build_trading_day_returns; 0 when missing) and ME.
        3) w = weight per holding and month, in date order.
    Output:
        Eager [excntry, id, sec, date, ret, w, *label_cols].
    """
    holding = ["excntry", "id", "sec"]
    month = pl.col("date").dt.month_end()
    days = pl.scan_parquet(paths.interim_dir / "market_returns_daily.parquet").select(
        "excntry", "date", eom=month
    )
    held = (
        monthly_return_data.lazy()
        .filter(pl.col("ret").is_not_null() & (pl.col("w") > 0))
        .select(*holding, *label_cols, eom="date", w_month="w")
    )
    rets = pl.scan_parquet(paths.interim_dir / "world_dsf_trading_days.parquet")
    return (
        held.join(days, on=["excntry", "eom"])
        .join(rets, on=["excntry", "sec", "date"], how="left")
        .with_columns(ret=pl.col("ret").fill_null(0.0))
        .select(
            *holding,
            "date",
            "ret",
            weight.over([*holding, "eom"], order_by="date").alias("w"),
            *label_cols,
        )
        .collect()
    )


def compute_ff_june_exits(monthly_return_data: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        The month each holding (a US share class, a security elsewhere) leaves its
        June portfolios: the first month from July in which it earns no monthly
        return, because it has no row, a null return, or no weight. It stays out
        until the next June, in the monthly and daily portfolios; a US firm keeps
        its other classes. A month in which the whole country has no data is not a
        missing month.
    Steps:
        1) Per holding, the first missing month of each flagged row: its own month for a
           null ret or w, the month after the previous row when the previous row is
           not the previous month (_add_ff_contiguous).
        2) exit_eom per holding and July-June year of that month: the earliest. A
           holding held from June has a June row, so its gaps start in July or later.
    Output:
        Eager [excntry, id, sec, formation_eom, exit_eom].
    """
    holding = ["excntry", "id", "sec"]
    missed = ~pl.col("contiguous").fill_null(True)
    return (
        monthly_return_data.lazy()
        .sort([*holding, "date"])
        .pipe(_add_ff_contiguous, "monthly", holding)
        .with_columns(
            exit_eom=pl.when(missed)
            .then(
                pl.col("date")
                .shift(1)
                .over(holding, order_by="date")
                .dt.offset_by("1mo")
                .dt.month_end()
            )
            .otherwise(pl.col("date"))
        )
        .filter(missed | pl.col("ret").is_null() | pl.col("w").is_null())
        .group_by(*holding, formation_eom=formation_eom("exit_eom"))
        .agg(pl.col("exit_eom").min())
        .collect()
    )


def compute_portfolio_returns(
    frame: pl.DataFrame, sort: str, buckets: list[str], min_stocks_pf: int | pl.Expr
) -> pl.DataFrame:
    """
    Description:
        One sort's value-weighted portfolio returns per (excntry, date), one per
        label in buckets (the values of <sort>_port), over rows with a return and a
        positive weight. A portfolio with fewer than min_stocks_pf units (firms in
        the US; an expression may read excntry) is null, in every country; a portfolio nobody holds that date is a
        null column.
    Steps:
        1) Value-weighted return per (excntry, date, bucket), null below min_stocks_pf.
        2) Pivot to one column per bucket, adding null columns for missing ones.
    Output:
        [excntry, date, <sort>_<bucket> for each bucket], in the order of buckets.
    """
    port = pl.col(f"{sort}_port")
    wide = (
        frame.filter((pl.col("w") > 0) & pl.col("ret").is_not_null() & port.is_not_null())
        .group_by("excntry", "date", port.alias("bucket"))
        .agg(
            vwret=safe_div((pl.col("ret") * pl.col("w")).sum(), pl.col("w").sum(), "vwret"),
            n=pl.col("id").n_unique(),
        )
        .with_columns(vwret=pl.when(pl.col("n") >= min_stocks_pf).then(pl.col("vwret")))
        .pivot(values="vwret", index=["excntry", "date"], on="bucket")
    )
    missing = [pl.lit(None, dtype=pl.Float64).alias(b) for b in buckets if b not in wide.columns]
    return wide.with_columns(*missing).select(
        "excntry", "date", *[pl.col(b).alias(f"{sort}_{b}") for b in buckets]
    )


def _long_short_spread(
    sort: str, long: list[str], short: list[str], ignore_nulls: bool = False
) -> pl.Expr:
    """
    Description:
        A long-short spread of one sort's portfolio returns.
    Steps:
        1) The mean of the sort's `long` portfolio returns minus the mean of its
           `short` ones; a null portfolio makes its leg null, or with ignore_nulls
           drops out of its mean.
    Output:
        A Float64 expression over the <sort>_<bucket> columns.
    """
    long_mean = pl.mean_horizontal(*[f"{sort}_{b}" for b in long], ignore_nulls=ignore_nulls)
    short_mean = pl.mean_horizontal(*[f"{sort}_{b}" for b in short], ignore_nulls=ignore_nulls)
    return long_mean - short_mean


def compute_ff_factor_returns(
    return_data: pl.DataFrame,
    june_assignments: pl.DataFrame,
    june_exits: pl.DataFrame,
    momentum_assignments: pl.DataFrame,
    min_stocks_pf: int,
) -> pl.DataFrame:
    """
    Description:
        FF3/FF5 and UMD factor returns at return_data's frequency. The June
        assignments hold from July to June, so daily FF3/FF5 hold the monthly June
        portfolios and only returns and weights are daily; momentum assignments
        form every period. SMB3 is the
        B/M sort's size spread and SMB5 averages the size spreads of the June sorts.
    Steps:
        1) Broadcast each unit's June assignments to its holdings' rows of the
           following July-June, up to each holding's exit month (compute_ff_june_exits).
        2) One leg per sort (compute_portfolio_returns).
        3) Full join on (excntry, date): a country-date can pass the minimum-stock
           rules for UMD but not for FF3/FF5. Then the spreads.
    Output:
        [excntry, date, smb_ff3, smb_ff5, hml_ff, rmw_ff, cma_ff, umd_ff].
    """
    held = (
        return_data.with_columns(formation_eom=formation_eom())
        .join(
            june_assignments.select(
                "excntry",
                "id",
                *[f"{s}_port" for s in FF_JUNE_SORTS],
                formation_eom="date",
            ),
            on=["excntry", "id", "formation_eom"],
            how="inner",
        )
        .join(june_exits, on=["excntry", "id", "sec", "formation_eom"], how="left")
        .filter(pl.col("exit_eom").is_null() | (pl.col("date").dt.month_end() < pl.col("exit_eom")))
    )
    labels = {s: ff_sort_definitions()[s][1] for s in [*FF_JUNE_SORTS, "mom"]}
    buckets = {s: [f"{size}{lab}" for size in "SB" for lab in labels[s]] for s in labels}
    legs = [
        compute_portfolio_returns(held, s, buckets[s], min_stocks_pf) for s in FF_JUNE_SORTS
    ] + [compute_portfolio_returns(momentum_assignments, "mom", buckets["mom"], min_stocks_pf)]
    smb = {
        s: _long_short_spread(s, [f"S{lab}" for lab in labels[s]], [f"B{lab}" for lab in labels[s]])
        for s in FF_JUNE_SORTS
    }
    return (
        functools.reduce(
            lambda a, b: a.join(b, on=["excntry", "date"], how="full", coalesce=True), legs
        )
        .select(
            "excntry",
            "date",
            smb_ff3=smb["bm"],
            smb_ff5=pl.mean_horizontal(*smb.values(), ignore_nulls=False),
            hml_ff=_long_short_spread("bm", ["SH", "BH"], ["SL", "BL"]),
            rmw_ff=_long_short_spread("op", ["SR", "BR"], ["SW", "BW"]),
            cma_ff=_long_short_spread("inv", ["SC", "BC"], ["SA", "BA"]),
            umd_ff=_long_short_spread("mom", ["SH", "BH"], ["SL", "BL"]),
        )
        .sort("excntry", "date")
    )


@measure_time
def gen_ff_data(
    paths: DataPaths,
    monthly_factors_path: Path,
    daily_factors_path: Path,
) -> None:
    """
    Description:
        Fama-French FF3/FF5/UMD factor returns for every country, monthly and daily.
        Portfolios are formed first: the June B/M, OP and INV sorts once a year,
        shared by both frequencies, and the momentum sort every period at each
        frequency. The factor returns then follow from those assignments.
        Methodology, references and the differences from Fama and French:
        documentation/ff_factors.md. Reads interim/announcement_dates.parquet, so
        build_announcement_dates must run first (main.py does).
    Steps:
        1) Monthly: the firm panel (build_ff_firm_panel), the annual
           characteristics (compute_ff_annual_characteristics), June sorts
           (assign_ff_june_portfolios) and momentum sorts
           (assign_ff_momentum_portfolios); then the held rows
           (build_ff_return_data), each holding's exit month
           (compute_ff_june_exits) and the factor returns.
        2) Daily: momentum sorts on the daily data, the monthly holdings on each
           trading day (build_daily_return_data), then the factor returns with the
           same June sorts and exits.
    Output:
        - <monthly_factors_path> [excntry, eom, smb_ff3, smb_ff5, hml_ff, rmw_ff, cma_ff, umd_ff]
        - <daily_factors_path> [excntry, date, smb_ff3, smb_ff5, hml_ff, rmw_ff, cma_ff, umd_ff]
    """
    # 1) Monthly: June sorts, exits, momentum, factor returns. Each frame is dropped
    # once used, so the daily build runs with only the June sorts, exits and holdings.
    monthly_panel = build_ff_firm_panel(paths, "monthly")
    annual_characteristics = compute_ff_annual_characteristics(paths, monthly_panel)
    june_assignments = assign_ff_june_portfolios(
        monthly_panel, annual_characteristics, FACTOR_MIN_STOCKS_BP
    )
    del annual_characteristics
    monthly_momentum_assignments = assign_ff_momentum_portfolios(
        monthly_panel, "monthly", FACTOR_MIN_STOCKS_BP
    )
    del monthly_panel
    monthly_return_data = build_ff_return_data(paths)
    june_exits = compute_ff_june_exits(monthly_return_data)
    compute_ff_factor_returns(
        monthly_return_data,
        june_assignments,
        june_exits,
        monthly_momentum_assignments,
        FACTOR_MIN_STOCKS_PF,
    ).rename({"date": "eom"}).write_parquet(monthly_factors_path)
    del monthly_momentum_assignments

    # 2) Daily: momentum and factor returns, with the June sorts, exits and holdings.
    daily_momentum_assignments = assign_ff_momentum_portfolios(
        build_ff_firm_panel(paths, "daily"), "daily", FACTOR_MIN_STOCKS_BP
    )
    daily_return_data = build_daily_return_data(
        paths,
        monthly_return_data,
        pl.col("w_month") * (1.0 + pl.col("ret")).cum_prod().shift(1).fill_null(1.0),
    )
    del monthly_return_data
    compute_ff_factor_returns(
        daily_return_data,
        june_assignments,
        june_exits,
        daily_momentum_assignments,
        FACTOR_MIN_STOCKS_PF,
    ).write_parquet(daily_factors_path)


def _compustat_na_filter() -> pl.Expr:
    """Standard Compustat NA screen (INDL/STD/D/C), shared by the FF, HXZ and
    mispricing funda/fundq loaders."""
    return (
        (pl.col("indfmt") == "INDL")
        & (pl.col("datafmt") == "STD")
        & (pl.col("popsrc") == "D")
        & (pl.col("consol") == "C")
    )


def _ibes_tickers_to_gvkeys(
    ibes: pl.LazyFrame, security_master: pl.LazyFrame, ibes_key: pl.Expr, comp_key: pl.Expr
) -> pl.LazyFrame:
    """
    Description:
        IBES ticker -> gvkey through one identifier: the gvkeys whose securities
        match the most IBES rows of the ticker (several on a tie, which
        build_announcement_dates resolves per announcement).
    Steps:
        1) IBES rows keyed by ibes_key joined to security-master rows keyed by
           comp_key.
        2) Per ticker, the gvkeys with the most matching rows.
    Output:
        Lazy [ticker, gvkey].
    """
    identifiers = (
        security_master.filter(comp_key.is_not_null())
        .select(comp_key.alias("identifier"), "gvkey")
        .unique()
    )
    return (
        ibes.filter(pl.col("cusip").is_not_null())
        .select("ticker", ibes_key.alias("identifier"))
        .join(identifiers, on="identifier", how="inner")
        .group_by("ticker", "gvkey")
        .agg(n_rows=pl.len())
        .filter(pl.col("n_rows") == pl.col("n_rows").max().over("ticker"))
        .select("ticker", "gvkey")
    )


@measure_time
def build_announcement_dates(paths: DataPaths) -> None:
    """
    Description:
        Earnings announcement dates as the sources report them, in one table for every
        consumer; main.py builds it once, before the factor builders read it. Raw
        facts only: no date is chosen across sources and no frequency is derived;
        consumers apply their own rules.
    Steps:
        1) Compustat North America quarterly reports (comp_fundq, standard NA filter):
           every report with its rdq as reported (null when Compustat has none) and its
           reporting periodicity rp.
        2) IBES international actuals (ibes_actu_epsint): usfirm == 0
           rows with QTR, SAN or ANN periodicity. Rows repeated across measures (EPS,
           FFO, ...) collapse to one.
        3) IBES ticker -> gvkey, searching both Compustat security masters (global
           and North America): SEDOL, then CUSIP (_ibes_tickers_to_gvkeys), then Compustat's
           ibtic for tickers neither identifier links. The IBES cusip field holds
           either a 2-letter country code plus the first 6 SEDOL characters (matched
           to sedol[:6]) or an 8-character CUSIP (matched to cusip[:8]).
        4) A ticker with several gvkeys (a tie in 3; a predecessor and a successor
           company keeping the ticker) takes, per announcement, the gvkey with a
           security in world_msf in the month of the announcement date, then the
           lowest gvkey.
    Output:
        interim/announcement_dates.parquet: [source ("comp_na" | "ibes"), gvkey,
        datadate (Compustat datadate | IBES pends), fyearq, fqtr, fyr (Compustat only),
        rdq (Compustat rdq | IBES anndats), periodicity (Compustat rp | IBES pdicity)].
    """
    compustat_dates = (
        pl.scan_parquet(paths.raw_tables_dir / "comp_fundq.parquet")
        .filter(_compustat_na_filter())
        .select(
            source=pl.lit("comp_na"),
            gvkey=pl.col("gvkey").cast(pl.Utf8),
            datadate=pl.col("datadate").cast(pl.Date),
            fyearq=pl.col("fyearq").cast(pl.Int64),
            fqtr=pl.col("fqtr").cast(pl.Int64),
            fyr=pl.col("fyr").cast(pl.Int64),
            rdq=pl.col("rdq").cast(pl.Date),
            periodicity=pl.col("rp").cast(pl.Utf8),
        )
    )
    # the link votes over these rows, so it sees the same rows the table keeps
    ibes = pl.scan_parquet(paths.raw_tables_dir / "ibes_actu_epsint.parquet").filter(
        (pl.col("usfirm") == 0)
        & pl.col("pdicity").is_in(["QTR", "SAN", "ANN"])
        & pl.col("ticker").is_not_null()
        & pl.col("anndats").is_not_null()
        & pl.col("pends").is_not_null()
    )
    security_master = pl.concat(
        [
            pl.scan_parquet(paths.raw_tables_dir / f).select("gvkey", "ibtic", "sedol", "cusip")
            for f in ("comp_g_security.parquet", "comp_security.parquet")
        ]
    ).with_columns(pl.col("gvkey").cast(pl.Utf8))
    sedol_coded = pl.col("cusip").str.contains(r"^[A-Z]{2}[0-9A-Z]{6}$")
    by_sedol = _ibes_tickers_to_gvkeys(
        ibes.filter(sedol_coded),
        security_master,
        pl.col("cusip").str.slice(2, 6),
        pl.col("sedol").str.slice(0, 6),
    )
    by_cusip = _ibes_tickers_to_gvkeys(
        ibes.filter(~sedol_coded),
        security_master,
        pl.col("cusip"),
        pl.col("cusip").str.slice(0, 8),
    )
    by_ibtic = (
        security_master.filter(pl.col("ibtic").is_not_null() & pl.col("gvkey").is_not_null())
        .select(pl.col("ibtic").alias("ticker"), "gvkey")
        .unique()
    )
    ticker_gvkey = by_sedol
    for fallback_link in (by_cusip, by_ibtic):
        ticker_gvkey = pl.concat(
            [ticker_gvkey, fallback_link.join(ticker_gvkey, on="ticker", how="anti")]
        )
    listed_months = (
        pl.scan_parquet(paths.interim_dir / "world_msf.parquet")
        .select(pl.col("gvkey").cast(pl.Utf8), "eom", listed=pl.lit(True))
        .unique()
    )
    announcement_key = ["ticker", "pends", "anndats", "pdicity"]
    ibes_dates = (
        ibes.join(ticker_gvkey, on="ticker", how="inner")
        .with_columns(eom=pl.col("anndats").cast(pl.Date).dt.month_end())
        .join(listed_months, on=["gvkey", "eom"], how="left")
        .sort([*announcement_key, pl.col("listed").is_null(), "gvkey"])
        .unique(announcement_key, keep="first", maintain_order=True)
        .select(
            source=pl.lit("ibes"),
            gvkey="gvkey",
            datadate=pl.col("pends").cast(pl.Date),
            fyearq=pl.lit(None, pl.Int64),
            fqtr=pl.lit(None, pl.Int64),
            fyr=pl.lit(None, pl.Int64),
            rdq=pl.col("anndats").cast(pl.Date),
            periodicity=pl.col("pdicity").cast(pl.Utf8),
        )
        .unique()
        .sort(["gvkey", "datadate", "rdq", "periodicity"])
    )
    pl.concat([compustat_dates, ibes_dates]).sink_parquet(
        paths.interim_dir / "announcement_dates.parquet"
    )


def _abr_calendar(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        The day calendar of the abr window, per country: the days with a market
        return, plus every date on a day of the week the country trades regularly
        that year (more than ABR_REGULAR_DAY_SHARE of those days), so holidays count as days, as the
        authors' intck('weekday') for a Monday-to-Friday market. Markets trading on
        Saturday or Sunday count those days; a weekday a market does not trade
        (Friday in a Sunday-to-Thursday week) is not a day, and a one-off weekend
        session adds only itself.
    Steps:
        1) The days with a market return (market_returns_daily) of each country.
        2) Every date from the country's first to its last such day; per (year, day
           of the week), the share of those dates with a market return.
        3) The dates with a market return or a share above ABR_REGULAR_DAY_SHARE, numbered in
           date order.
    Output:
        Lazy [excntry, date, day_number]; two days differ by the number of calendar days
        between them.
    """
    traded = pl.scan_parquet(paths.interim_dir / "market_returns_daily.parquet").select(
        "excntry", "date"
    )
    weekday_trade_share = (
        pl.col("traded")
        .mean()
        .over("excntry", pl.col("date").dt.truncate("1y"), pl.col("date").dt.weekday())
    )
    return (
        traded.group_by("excntry")
        .agg(date=pl.date_ranges(pl.col("date").min(), pl.col("date").max()))
        .explode("date")
        .join(traded.unique().with_columns(traded=pl.lit(True)), on=["excntry", "date"], how="left")
        .with_columns(pl.col("traded").fill_null(False))
        .filter(pl.col("traded") | (weekday_trade_share > ABR_REGULAR_DAY_SHARE))
        .sort("excntry", "date")
        .select("excntry", "date", day_number=pl.int_range(pl.len()).over("excntry"))
    )


def load_announcement_dates(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        The announcement dates (build_announcement_dates) that count as dates: after
        the month-end of their period (datadate) and in or before the month
        ANNOUNCEMENT_MAX_LAG_MONTHS after it. Later dates are mostly recorded late,
        so a period with only such dates counts as having no date.
    Steps:
        1) announcement_dates rows with rdq in that window.
    Output:
        Lazy announcement_dates rows, same columns.
    """
    period_end = pl.col("datadate").dt.month_end()
    return pl.scan_parquet(paths.interim_dir / "announcement_dates.parquet").filter(
        (pl.col("rdq") > period_end)
        & (
            pl.col("rdq").dt.month_end()
            <= period_end.dt.offset_by(f"{ANNOUNCEMENT_MAX_LAG_MONTHS}mo").dt.month_end()
        )
    )


def _expand_to_rules(frame: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        Which rule each security takes: a US security the US rule, a security
        without CRSP data the ex-US rule, so a US security without CRSP data takes
        both and _combine_rules chooses between them.
    Steps:
        1) One copy of each row per rule (us_rule).
        2) The US-rule copy of US rows, the ex-US-rule copy of rows without CRSP
           data.
    Output:
        Lazy frame with us_rule; needs us and crsp.
    """
    return frame.join(pl.LazyFrame({"us_rule": [True, False]}), how="cross").filter(
        pl.when(pl.col("us_rule")).then("us").otherwise(~pl.col("crsp"))
    )


def _combine_rules(frame: pl.LazyFrame, keys: list[str], values: list[str]) -> pl.LazyFrame:
    """
    Description:
        One row per keys from the per-rule rows of _expand_to_rules: each value
        under the security's rule, and for a US security without CRSP data the
        ex-US-rule value where the US rule gives none and its firm files with
        Compustat Global (global_filer_fallback).
    Steps:
        1) Per keys: us, crsp, each value under each rule, and the ex-US rule's
           global_filer.
        2) global_filer_fallback per value.
    Output:
        Lazy [*keys, *values].
    """
    us_rule = pl.col("us_rule")
    return (
        frame.group_by(keys)
        .agg(
            pl.col("us", "crsp").first(),
            *[pl.col(v).filter(us_rule).first().alias(f"{v}_us") for v in values],
            *[pl.col(v).filter(~us_rule).first().alias(f"{v}_ex_us") for v in values],
            global_filer=pl.col("global_filer").filter(~us_rule).first(),
        )
        .select(
            *keys, *[global_filer_fallback(f"{v}_us", f"{v}_ex_us", 1).alias(v) for v in values]
        )
    )


def link_announcements_to_securities(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        Earnings announcements (load_announcement_dates) linked to securities, per
        rule. US rule: Compustat rdq, for every US security; a report goes to the
        securities that carried its gvkey at the end of its fiscal period, as the
        authors' CCM link. Ex-US rule: IBES anndats and Compustat North America rdq
        (Canada's quarterly reports among them), for every security without CRSP
        data, linked through the gvkey in the announcement month. A security keeps
        one announcement per fiscal period end month and rule, the earliest (on the
        same day, the one with the longest age limit), so outside the US a period's
        date is the earliest of the two sources, as for the HXZ Roe
        (_report_announcements), and a same-day tie between the sources does not
        shorten the age limit.
    Steps:
        1) Announcements with their age limit (ABR_MAX_AGE_MONTHS by periodicity: IBES
           pdicity, or Compustat's rp mapped to it by COMPUSTAT_RP_PERIODICITY, an
           unknown rp counting as quarterly), one row per rule they feed (Compustat
           both, IBES the ex-US rule) and its link month.
        2) Joined to the securities that carried the gvkey in the link month
           (load_security_gvkeys), each rule on its securities (_expand_to_rules).
        3) global_filer: the fiscal period has a Compustat Global report
           (acc_std_ann or acc_std_qtr).
        4) The earliest announcement per (id, us_rule, month of datadate).
    Output:
        Lazy [id, excntry, us, us_rule, eom, datadate, rdq, max_age, global_filer],
        eom the announcement month.
    """
    interim = paths.interim_dir
    report_periodicity = (
        pl.when(pl.col("source") == "comp_na")
        .then(pl.col("periodicity").replace_strict(COMPUSTAT_RP_PERIODICITY, default="QTR"))
        .otherwise("periodicity")
    )
    global_periods = (
        pl.concat(
            [
                pl.scan_parquet(interim / f"{f}.parquet").select("gvkey", "datadate", "source")
                for f in ("acc_std_ann", "acc_std_qtr")
            ]
        )
        .filter(pl.col("source") == "GLOBAL")
        .select(
            pl.col("gvkey").cast(pl.Utf8),
            period_end=pl.col("datadate").dt.month_end(),
            global_filer=pl.lit(True),
        )
        .unique(["gvkey", "period_end"])
    )
    return (
        load_announcement_dates(paths)
        .select(
            "source",
            "gvkey",
            "datadate",
            "rdq",
            eom=pl.col("rdq").dt.month_end(),
            max_age=report_periodicity.replace_strict(ABR_MAX_AGE_MONTHS, return_dtype=pl.Int64),
        )
        .join(pl.LazyFrame({"us_rule": [True, False]}), how="cross")
        .filter(~pl.col("us_rule") | (pl.col("source") == "comp_na"))
        .with_columns(
            link_eom=pl.when("us_rule")
            .then(pl.col("datadate"))
            .otherwise(pl.col("rdq"))
            .dt.month_end()
        )
        .join(
            _expand_to_rules(load_security_gvkeys(paths)).select(
                "id", "excntry", "gvkey", "us", "us_rule", link_eom="eom"
            ),
            on=["gvkey", "link_eom", "us_rule"],
        )
        .join(
            global_periods,
            left_on=["gvkey", pl.col("datadate").dt.month_end()],
            right_on=["gvkey", "period_end"],
            how="left",
        )
        .with_columns(period_end=pl.col("datadate").dt.month_end())
        .sort("id", "us_rule", "period_end", "rdq", "max_age", descending=[*[False] * 4, True])
        .unique(["id", "us_rule", "period_end"], keep="first", maintain_order=True)
        .select(
            "id",
            "excntry",
            "us",
            "us_rule",
            "eom",
            "datadate",
            "rdq",
            "max_age",
            global_filer=pl.col("global_filer").fill_null(False),
        )
    )


def compute_abr_by_announcement(paths: DataPaths, announcements: pl.LazyFrame) -> pl.LazyFrame:
    """
    Description:
        abr of each announcement: the sum of the stock's return minus its market's
        (mkt_vw, market_returns_daily) over the days ABR_WINDOW around it on its
        country's calendar (_abr_calendar; an announcement on a day off takes the
        day before), from world_dsf returns at most ABR_MAX_RET_LAG_DAYS days after
        the stock's previous return, with at least ABR_MIN_DAYS returns. An
        announcement whose window ends after its month end has no abr.
    Steps:
        1) The calendar days of each announcement's window, if it ends by the month
           end.
        2) Excess returns on calendar days; summed in day order per announcement.
    Output:
        Lazy [id, rdq, abr].
    """
    window_start, window_end = ABR_WINDOW
    calendar = _abr_calendar(paths).sort("date")
    window_days = (
        announcements.select("id", "excntry", "rdq")
        .unique()
        .with_columns(month_end=pl.col("rdq").dt.month_end())
        # an announcement or month end on a day off takes the calendar day before it
        .sort("rdq")
        .join_asof(calendar, left_on="rdq", right_on="date", by="excntry")
        .rename({"day_number": "rdq_day_number"})
        .sort("month_end")
        .join_asof(calendar, left_on="month_end", right_on="date", by="excntry")
        .filter(pl.col("rdq_day_number") + window_end <= pl.col("day_number"))
        .with_columns(
            day_number=pl.int_ranges(
                pl.col("rdq_day_number") + window_start, pl.col("rdq_day_number") + window_end + 1
            )
        )
        .select("id", "rdq", "day_number")
        .explode("day_number")
    )
    excess_returns = (
        pl.scan_parquet(paths.interim_dir / "world_dsf.parquet")
        .filter(pl.col("ret").is_not_null() & (pl.col("ret_lag_dif") <= ABR_MAX_RET_LAG_DAYS))
        .join(
            pl.scan_parquet(paths.interim_dir / "market_returns_daily.parquet").select(
                "excntry", "date", "mkt_vw"
            ),
            on=["excntry", "date"],
        )
        .join(calendar, on=["excntry", "date"])
        .select("id", "day_number", excess_ret=pl.col("ret") - pl.col("mkt_vw"))
    )
    return (
        window_days.join(excess_returns, on=["id", "day_number"])
        .group_by("id", "rdq")
        # added day by day in calendar order, so the same returns give the same abr on
        # every run (a cumulative sum keeps the order; a plain sum may be reordered)
        .agg(
            abr=pl.col("excess_ret").sort_by("day_number").cum_sum().last(),
            n_days=pl.col("excess_ret").count(),
        )
        .filter(pl.col("n_days") >= ABR_MIN_DAYS)
        .select("id", "rdq", "abr")
    )


@measure_time
def compute_announcement_returns(paths: DataPaths) -> None:
    """
    Description:
        Earnings announcement return (abr) of each security-month: the stock's
        return minus its market's over the days around its latest announcement
        known at month end; the PEAD signal of Daniel, Hirshleifer and Sun (2020).
        A security takes the abr of the announcement of its latest fiscal period
        announced so far, as JKP's accounting, and none once the next month is more
        than ABR_MAX_AGE_MONTHS after that period end. A US security without CRSP
        data keeps its US-rule abr, and where that is missing and the ex-US-rule
        announcement in force is of a Compustat Global report, takes the ex-US-rule
        abr (global_filer_fallback). The departures from the authors' code are in
        documentation/dhs_factors.md.
    Steps:
        1) Announcements linked to securities (link_announcements_to_securities).
        2) abr per announcement (compute_abr_by_announcement).
        3) Per security, rule and month, the announcement in force, carried forward
           to the months without one until its age limit.
        4) Per security-month, the US-rule abr, else the Compustat Global fallback.
    Output:
        interim/announcement_return.parquet: [id, eom, abr], one row per world_msf
        security-month with an abr.
    """
    by_rule = ["id", "us_rule"]
    carried_cols = ["datadate", "max_age", "abr", "global_filer"]
    next_month = pl.col("eom").dt.offset_by("1mo").dt.month_end()
    age_limit = pl.col("datadate").dt.offset_by(pl.format("{}mo", "max_age")).dt.month_end()
    announcements = link_announcements_to_securities(paths)
    in_force = (
        _expand_to_rules(load_security_gvkeys(paths).select("id", "eom", "us", "crsp"))
        .join(
            announcements.join(compute_abr_by_announcement(paths, announcements), on=["id", "rdq"])
            .sort(*by_rule, "eom", "datadate", "rdq")
            .group_by(*by_rule, "eom", maintain_order=True)
            .agg(pl.col(carried_cols).last())
            # a later announcement of an earlier fiscal period does not replace one
            .filter(
                (
                    pl.col("datadate")
                    > pl.col("datadate").cum_max().shift(1).over(by_rule, order_by="eom")
                ).fill_null(True)
            ),
            on=[*by_rule, "eom"],
            how="left",
        )
        .sort(*by_rule, "eom")
        .with_columns(pl.col(carried_cols).forward_fill().over(by_rule, order_by="eom"))
        # none once the next month is too long after the period end
        .filter(next_month <= age_limit)
    )
    (
        _combine_rules(in_force, ["id", "eom"], ["abr"])
        .filter(pl.col("abr").is_not_null())
        .sort("id", "eom")
        .sink_parquet(paths.interim_dir / "announcement_return.parquet")
    )


def _report_announcements(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        When each annual or interim report was first announced: the earliest date
        that counts (load_announcement_dates), from any source or periodicity, for
        the gvkey's period ending in the fiscal year-end month.
    Steps:
        1) load_announcement_dates.
        2) Per (gvkey, fiscal year-end month) the earliest rdq, as its month-end.
    Output:
        Lazy [gvkey, fye, announced]; fye and announced are month-ends.
    """
    return (
        load_announcement_dates(paths)
        .group_by("gvkey", fye=pl.col("datadate").dt.month_end())
        .agg(announced=pl.col("rdq").dt.month_end().min())
    )


def months_between(later: str, earlier: pl.Expr) -> pl.Expr:
    """
    Description:
        The calendar months from earlier to later, e.g. 3 from 2020-03-31 to
        2020-06-30; null when either date is null.
    Steps:
        1) 12 times the difference in years plus the difference in months.
    Output:
        An integer expression.
    """
    return (pl.col(later).dt.year() - earlier.dt.year()) * 12 + (
        pl.col(later).dt.month() - earlier.dt.month()
    )


def report_windows(reports: pl.LazyFrame, by: list[str]) -> pl.LazyFrame:
    """
    Description:
        The months each report is in force, Stambaugh and Yuan's timing (HXZ's ex-US
        Roe; the SY builder under both of its rules). reports carry [*by, datadate,
        quarterly, source, announced, *values], one row per (*by, datadate); by is
        the firm (and, for a caller with two rules, the rule). The caller chooses the
        reports (e.g. without those whose value is null) and their announced date.
    Steps:
        1) start: the month after announced when announced is after datadate, else
           the month after the end of the REPORT_FALLBACK_MONTHS-th month after
           datadate. Of reports with the same start, the latest datadate.
        2) Window: from start to the month before the firm's next start; the last
           report to its cap.
        3) cap: the end of the month the firm's reporting interval plus
           REPORT_STALE_EXTRA_MONTHS after datadate, the interval being the months
           since its previous report under by, at most 12 (first report: 3 if
           quarterly, else 12). stale: the month is after the cap.
    Output:
        LazyFrame [*by, datadate, eom, source, *values, stale]; eom is the month the
        report sorts.
    """
    fixed = {*by, "datadate", "quarterly", "source", "announced"}
    values = [c for c in reports.collect_schema().names() if c not in fixed]
    interval = months_between("datadate", pl.col("datadate").shift(1).over(by, order_by="datadate"))
    cap_months = pl.coalesce(
        interval.clip(upper_bound=12), pl.when("quarterly").then(3).otherwise(12)
    )
    fallback = pl.col("datadate").dt.offset_by(f"{REPORT_FALLBACK_MONTHS}mo").dt.month_end()
    return (
        reports.with_columns(
            start=pl.when(pl.col("announced") > pl.col("datadate"))
            .then(pl.col("announced"))
            .otherwise(fallback)
            .dt.offset_by("1mo")
            .dt.month_end(),
            cap=pl.col("datadate")
            .dt.offset_by(pl.format("{}mo", cap_months + REPORT_STALE_EXTRA_MONTHS))
            .dt.month_end(),
        )
        .sort(*by, "start", "datadate")
        .unique([*by, "start"], keep="last", maintain_order=True)
        .with_columns(
            last=pl.coalesce(
                pl.col("start")
                .shift(-1)
                .over(by, order_by="start")
                .dt.offset_by("-1mo")
                .dt.month_end(),
                "cap",
            )
        )
        .filter(pl.col("last") >= pl.col("start"))
        .select(
            *by,
            "datadate",
            "source",
            "cap",
            *values,
            eom=pl.date_ranges(
                pl.col("start").dt.month_start(), pl.col("last").dt.month_start(), "1mo"
            ),
        )
        .explode("eom")
        .with_columns(pl.col("eom").dt.month_end())
        .with_columns(stale=pl.col("eom") > pl.col("cap"))
        .drop("cap")
    )


def is_financial() -> pl.Expr:
    """
    Description:
        Financial firm, from JKP world_msf's sic, naics and gics of the row's month.
    Steps:
        1) US (excntry USA): SIC 6000-6999.
        2) Elsewhere the first classification present: NAICS sector 52 or 53, else
           SIC 6000-6999, else GICS sector 40 or 60. With no code, non-financial.
    Output:
        A Boolean expression over excntry, sic, naics and gics.
    """
    return (
        pl.when(pl.col("excntry") == US_EXCNTRY)
        .then(pl.col("sic").is_between(6000, 6999))
        .when(pl.col("naics").is_not_null())
        .then(pl.col("naics").cast(pl.Utf8).str.slice(0, 2).is_in(["52", "53"]))
        .when(pl.col("sic").is_not_null())
        .then(pl.col("sic").is_between(6000, 6999))
        .otherwise(pl.col("gics").cast(pl.Utf8).str.slice(0, 2).is_in(["40", "60"]))
        .fill_null(False)
    )


def global_filer_fallback(us_value: str, ex_us_value: str, scale: float) -> pl.Expr:
    """
    Description:
        A security-month's value when a characteristic has a US and an ex-US rule.
        A US security (us) takes the US rule's value. Where it has none, a US
        security without CRSP data (crsp false: an ADR or over-the-counter line)
        whose firm's report in force under the ex-US rule is from Compustat Global
        (global_filer: the firm files outside North America) takes the ex-US value
        divided by scale (HXZ's Roe: QTR_TO_ANNUAL_SCALE, to the US quarterly scale;
        1 for a value on the same scale under both rules). Every other security
        takes the ex-US value.
    Steps:
        1) pl.when(us): coalesce(us_value, the scaled fallback); otherwise ex_us_value.
    Output:
        An expression over us, crsp, global_filer, us_value and ex_us_value.
    """
    fallback = ~pl.col("crsp") & pl.col("global_filer").fill_null(False)
    return (
        pl.when("us")
        .then(
            pl.coalesce(
                us_value,
                pl.when(fallback).then(safe_div(ex_us_value, pl.lit(scale), "fallback")),
            )
        )
        .otherwise(ex_us_value)
    )


def build_hxz_panel(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        The monthly HXZ stock panel: the FF universe (load_factor_universe) with
        each security its own stock, so a US share class is sized and weighted by its
        own ME (permno level), as Hou, Xue and Zhang define ME per stock. The
        breakpoint pool (bp_pool) is the FF universe's: NYSE in the US, size_grp
        small, large or mega elsewhere. The universe carries HXZ's rule columns:
        active_rw, CIZ's trading status active (A) and regular-way trading (RW) at
        the row's own month end (monthly; true outside the US), HXZ's listing
        condition at formation; hxz_start, the first month: HXZ_US_START in
        the US, HXZ_ROW_START elsewhere; and in_sample_at_start, whether the row's
        return may be held (the stock in the sample at the previous month end).
    Steps:
        1) load_factor_universe; id = the security (sec).
        2) A return spanning a gap (ret_lag_dif over one month) is null. US: ME is
           null unless CRSP's price is from the month's last trading day (the
           universe's last_day_prc), as Hou, Xue and Zhang set such a price to
           missing; and ME is null and the row leaves the breakpoint pool unless
           the listing is active and regular-way at the month end (active_rw), as
           Hou, Xue and Zhang define exchange listings. Either way the stock is not
           formed on that month, so it is not held the next, while the row's own
           return still counts when it was held.
        3) me_lag1, the weight, and pool_lag1, the Roe sort's breakpoint pool: the
           security's ME and bp_pool in the previous calendar month, when the Roe
           sort is formed; null when it has no row there. A row without ME stays, in
           every country.
        4) is_fin, which decides sort eligibility, from JKP's world_msf industry
           codes (is_financial). fin_lag1 is is_fin in the previous calendar month,
           when the Roe sort is formed, so only known information decides it, as
           in the DHS builder; null when the security has no row there.
    Output:
        Eager [excntry, id, date, ret, me, me_lag1, bp_pool, pool_lag1, is_fin,
        fin_lag1, hxz_start, in_sample_at_start].
    """
    panel = (
        load_factor_universe(paths, "monthly")
        .with_columns(
            me=pl.when(pl.col("last_day_prc") & pl.col("active_rw")).then(pl.col("me")),
            bp_pool=pl.col("bp_pool") & pl.col("active_rw"),
        )
        .sort("sec", "date")
        .select(
            "excntry",
            "date",
            "me",
            "bp_pool",
            "hxz_start",
            "in_sample_at_start",
            id="sec",
            ret=pl.when(pl.col("ret_lag_dif") <= _max_return_gap("monthly")).then(pl.col("ret")),
            me_lag1=previous_month_value("me", "sec"),
            pool_lag1=previous_month_value("bp_pool", "sec"),
        )
    )
    panel = panel.join(
        pl.scan_parquet(paths.interim_dir / "world_msf.parquet").select(
            pl.col("id").cast(pl.Int64), "sic", "naics", "gics", date=pl.col("eom")
        ),
        on=["id", "date"],
        how="left",
    )
    is_fin = is_financial()
    return panel.select(
        "excntry",
        "id",
        "date",
        "ret",
        "me",
        "me_lag1",
        "bp_pool",
        "pool_lag1",
        "hxz_start",
        "in_sample_at_start",
        is_fin=is_fin,
        fin_lag1=previous_month_value(is_fin, "id"),
    ).collect()


def load_hxz_security_months(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        The world_msf security-months the HXZ signals are linked through: each
        security's gvkey, its company (firm: the CRSP permco, as in the FF builder;
        null outside CRSP) and its ME, read once for the I/A and Roe stages.
    Steps:
        1) world_msf [id, eom, gvkey, me], with us = excntry USA and crsp = a CRSP
           row, named and cast as in load_security_gvkeys; firm = permco on CRSP
           rows.
        2) me_lag1: the ME at the end of the previous calendar month, null when the
           security has no row there (previous_month_value).
    Output:
        Eager [id, eom, gvkey, us, crsp, me, firm, me_lag1].
    """
    crsp = pl.col("source_crsp") == 1
    return (
        pl.scan_parquet(paths.interim_dir / "world_msf.parquet")
        .select(
            pl.col("id").cast(pl.Int64),
            "eom",
            gvkey=pl.col("gvkey").cast(pl.Utf8),
            us=pl.col("excntry") == US_EXCNTRY,
            crsp=crsp,
            me=pl.col("me"),
            firm=pl.when(crsp).then(pl.col("permco")).cast(pl.Int64),
            me_lag1=previous_month_value("me", "id", "eom"),
        )
        .collect()
    )


def _hxz_quarterly_roe(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        jkp's quarterly Roe (niq_be) for every acc_std_qtr record, Compustat North
        America or Global; the US rule reads the NA rows, the ex-US rule all.
    Steps:
        1) ni_qtr (IBQ) over the be_x of 3 months earlier on acc_std_qtr's monthly
           grid, safe_div mode 9 as in create_acc_chars.
    Output:
        Lazy [gvkey, datadate, source, roe].
    """
    return (
        pl.scan_parquet(paths.interim_dir / "acc_std_qtr.parquet")
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(
            count=pl.col("gvkey").cum_count().over(["gvkey", "curcd"], order_by="datadate")
        )
        .with_columns(safe_div("ni_qtr", "be_x", "roe", mode=9))
        .select("gvkey", pl.col("datadate").cast(pl.Date), "source", "roe")
    )


def compute_hxz_us_quarterly_roe(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        US quarterly Roe: each Compustat North America fiscal quarter with its
        announcement date (rdq) and jkp's quarterly Roe, one row per quarter end.
        compute_hxz_roe_by_month times it.
    Steps:
        1) The Compustat rows of announcement_dates (announcement_dates)
           with a fiscal quarter, one row per (gvkey, fyearq, fqtr): FYE changes can
           file the same quarter under two datadate; keep the latest datadate, then
           rdq, then the row whose fyr fits the month of datadate (a quarter end
           3, 6, 9 or 12 months from the fiscal year-end), then the first filing.
        2) One row per quarter end (one_row_per_date): when two fiscal calendars
           report the same quarter end, the established one's row, as the
           accounting stage does.
        3) Roe: the NA rows of _hxz_quarterly_roe.
    Output:
        Eager [gvkey, datadate, rdq, roe], sorted by (gvkey, datadate).
    """
    niq_be = _hxz_quarterly_roe(paths).filter(pl.col("source") == "NA").drop("source")
    return (
        pl.scan_parquet(paths.interim_dir / "announcement_dates.parquet")
        .filter((pl.col("source") == "comp_na") & pl.col("fqtr").is_not_null())
        .with_row_index("n")
        .with_columns(fyr_fits=(pl.col("fyr") - pl.col("datadate").dt.month()) % 3 == 0)
        .sort(
            ["gvkey", "fyearq", "fqtr", "datadate", "rdq", "fyr_fits", "n"],
            descending=[False, False, False, True, True, True, False],
            nulls_last=True,
        )
        .unique(subset=["gvkey", "fyearq", "fqtr"], keep="first", maintain_order=True)
        .sort(["gvkey", "fyearq", "fqtr"])
        .select("gvkey", "datadate", "fyr", "fyearq", "fqtr", "rdq", "n", source=pl.lit("NA"))
        .pipe(one_row_per_date)
        .select("gvkey", "datadate", "rdq")
        .join(niq_be, on=["gvkey", "datadate"], how="left")
        .sort("gvkey", "datadate")
        .collect()
    )


def _hxz_us_class_fill(
    crsp: pl.DataFrame | pl.LazyFrame, firms: pl.DataFrame | pl.LazyFrame, period: str
) -> pl.DataFrame | pl.LazyFrame:
    """
    Description:
        Gives a US share class without its own linked record its company's
        record, so every class of a company carries the company's I/A or Roe.
        The company is the CRSP permco, as in the FF builder.
    Steps:
        1) Source: per (firm, period), the record of the firm's class with the
           largest ME (`me` in `firms`) that has one; the smallest permno on equal
           or missing ME.
        2) Every other class of the firm without its own record that period takes
           the source record, even when its Roe is null: the company's newest report
           has none, so neither has the class.
        Rows whose id has no firm in `firms` (Compustat securities, every security
        outside the US) pass through unchanged.
    Output:
        crsp plus the filled rows, same columns, keyed by (id = permno, period);
        eager or lazy as the inputs (both the same kind).
    """
    source = (
        crsp.join(firms, on=["id", period])
        .sort(["firm", period, "me", "id"], descending=[False, False, True, False], nulls_last=True)
        .unique(["firm", period], keep="first", maintain_order=True)
        .drop("id", "me")
    )
    filled = (
        firms.drop("me")
        .join(source, on=["firm", period])
        .join(crsp, on=["id", period], how="anti")
        .select(crsp.collect_schema().names())
    )
    return pl.concat([crsp, filled], how="vertical_relaxed")


def compute_hxz_annual_characteristics(
    paths: DataPaths, security_months: pl.DataFrame
) -> pl.DataFrame:
    """
    Description:
        HXZ I/A and annual book equity for every security, keyed by the June
        month end of the sort they enter (formation_eom): June 30 of year y uses
        the fiscal year ending in calendar year y-1. The June sorts read this table. The records and the link are the
        FF builder's: JKP's fiscal records (link_fiscal_records; I/A is
        at_gr1, BE is be_x, null when BE <= 0),
        linked through the gvkey on the security's June-y world_msf row
        (link_accounting_to_securities), without the DFF splice and, as in FF,
        without the reports outside the US announced after the June sort.
    Steps:
        1) Fiscal records linked to securities; outside the US, from the records
           known at the June y sort (add_known_at_june), so
           an earlier record of the same year that was public by June takes over.
        2) A CRSP security's I/A also needs a world_msf row (security_months,
           load_hxz_security_months) at the previous fiscal
           year-end: a lag from before the security traded, such as a pre-IPO year,
           is no lag. This is a stricter version of the FF link, which needs the
           security at June (or, as a fallback, at the record's own fiscal year-end);
           as there, the gvkey may differ (a SPAC that becomes the operating company).
        3) A CRSP class without its own record takes its permco's
           (_hxz_us_class_fill).
    Output:
        Eager [id, formation_eom, inv, be_a], sorted by (id, formation_eom).
    """
    classes = security_months.filter(
        (pl.col("eom").dt.month() == 6) & pl.col("firm").is_not_null()
    ).select("id", "firm", "me", formation_eom="eom")
    records = link_fiscal_records(paths)
    return (
        records.with_columns(eom=pl.col("datadate").dt.offset_by("-1y").dt.month_end())
        .join(
            security_months.select("id", "eom", prior_row=pl.lit(True)),
            on=["id", "eom"],
            how="left",
        )
        .join(
            classes.select("id", "formation_eom", "firm"),
            on=["id", "formation_eom"],
            how="left",
        )
        .select(
            "id",
            "formation_eom",
            inv=pl.when(pl.col("firm").is_null() | pl.col("prior_row").fill_null(False)).then(
                pl.col("inv")
            ),
            be_a=pl.col("be"),
        )
        .pipe(_hxz_us_class_fill, classes, "formation_eom")
        .sort("id", "formation_eom")
    )


def compute_hxz_roe_by_month(
    paths: DataPaths, us_quarters: pl.DataFrame, security_months: pl.DataFrame
) -> pl.DataFrame:
    """
    Description:
        HXZ Roe for every security and every month it applies to, keyed by the
        month end (eom). The monthly Roe sorts read this table. Each report is
        usable over a window of months, set per report, so the US and ex-US rules
        differ only in the reports and their windows.
    Steps:
        1) US: quarterly Roe (compute_hxz_us_quarterly_roe), usable from the month
           after the announcement (rdq, after the quarter end) to
           HXZ_US_ROE_MAX_LAG_MONTHS after the quarter end.
        2) Elsewhere: the most recently announced annual or quarterly report is in
           force, from the month after its announcement until the firm's next
           report is usable or the report goes stale (report_windows, Stambaugh
           and Yuan's timing; announcement from _report_announcements).
           - Annual Roe: ni_x over the be_x of 12 months earlier (Hou, Xue and
             Zhang's (2020) 1-year-lagged book equity), jkp's definition.
           - Quarterly Roe: the US formula (_hxz_quarterly_roe, Compustat North
             America or Global) times QTR_TO_ANNUAL_SCALE, to the annual scale.
           - A report without a Roe (no book equity 3 or 12 months earlier, e.g. a
             semi-annual reporter or a fiscal year-end change; book equity <= 0)
             is not a report, so the previous one stays in force.
           - Of an annual and a quarterly report with the same period end, the
             quarterly one. Values in USD at the FX rate of each record's datadate.
        3) US: each quarter over its window; per (gvkey, month) the latest fiscal
           quarter wins, even with a null Roe.
        4) Each security-month takes the Roe of the gvkey on its world_msf row (for a
           CRSP security, JKP's CCM link), the US table in the US; a US security
           without CRSP data and without a US Roe whose firm's report in force under
           the ex-US rule is from Compustat Global (a firm filing outside North
           America, e.g. an ADR or an over-the-counter line) takes that Roe divided
           by QTR_TO_ANNUAL_SCALE, to the US quarterly scale (global_filer_fallback);
           a CRSP class without one takes its permco's Roe (_hxz_us_class_fill; the
           class with the largest ME at the end of the previous calendar month;
           null after a gap). Null Roe rows are dropped last, so a class whose own
           report has no Roe does not take another class's.
    Output:
        Eager [id, eom, roe], sorted by (id, eom).
    """
    fye = pl.col("datadate").dt.month_end()
    grid = pl.col("gvkey").cum_count().over(["gvkey", "curcd"], order_by="datadate")
    annual = (
        pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet")
        .sort(["gvkey", "curcd", "datadate"])
        .with_columns(count=grid)
        .with_columns(safe_div("ni_x", "be_x", "roe", mode=4))
        .filter(pl.col("source").is_not_null() & pl.col("roe").is_not_null())
        .select("gvkey", pl.col("datadate").cast(pl.Date), "roe", "source", quarterly=pl.lit(False))
    )
    quarterly = (
        _hxz_quarterly_roe(paths)
        .filter(pl.col("source").is_not_null() & pl.col("roe").is_not_null())
        .select(
            "gvkey",
            "datadate",
            pl.col("roe") * QTR_TO_ANNUAL_SCALE,
            "source",
            quarterly=pl.lit(True),
        )
    )
    ex_us = (
        pl.concat([annual, quarterly])
        .with_columns(pl.col("gvkey").cast(pl.Utf8))
        # Same period end: the quarterly report; roe only fixes the row order.
        .sort(
            ["gvkey", "datadate", "quarterly", "roe"],
            descending=[False, False, True, True],
            nulls_last=True,
        )
        .unique(["gvkey", "datadate"], keep="first", maintain_order=True)
        .with_columns(fye=fye)
        .join(_report_announcements(paths), on=["gvkey", "fye"], how="left")
        .drop("fye")
        .pipe(report_windows, ["gvkey"])
        .filter(~pl.col("stale"))
        .select(
            "gvkey",
            "eom",
            roe_row="roe",
            global_filer=pl.col("source") == "GLOBAL",
            has_row=pl.lit(True),
        )
    )
    us = (
        us_quarters.lazy()
        # A US quarter without an rdq after its quarter end is not used; unlike ex US,
        # there is no fallback date.
        .filter(pl.col("rdq") > pl.col("datadate"))
        .select(
            "gvkey",
            "datadate",
            "roe",
            first=pl.col("rdq").dt.month_end().dt.offset_by("1mo"),
            last=fye.dt.offset_by(f"{HXZ_US_ROE_MAX_LAG_MONTHS}mo"),
        )
        .with_columns(
            eom=pl.date_ranges(
                pl.col("first").dt.month_start(), pl.col("last").dt.month_start(), "1mo"
            )
        )
        .explode("eom")
        .filter(pl.col("eom").is_not_null())
        # datadate ASC + keep="last": the latest fiscal quarter, even with a null Roe.
        # A gvkey has one quarter per datadate, so roe only fixes the row order.
        .sort(["gvkey", "eom", "datadate", "roe"], descending=[False, False, False, True])
        .unique(subset=["gvkey", "eom"], keep="last", maintain_order=True)
        .select("gvkey", pl.col("eom").dt.month_end(), roe_us="roe", has_us=pl.lit(True))
    )
    has_fallback = ~pl.col("crsp") & pl.col("global_filer").fill_null(False)
    return (
        security_months.lazy()
        .join(us, on=["gvkey", "eom"], how="left")
        .join(ex_us, on=["gvkey", "eom"], how="left")
        .filter(
            pl.when("us")
            .then(pl.col("has_us").fill_null(False) | has_fallback)
            .otherwise(pl.col("has_row").fill_null(False))
        )
        .select(
            "id",
            "eom",
            roe=global_filer_fallback("roe_us", "roe_row", QTR_TO_ANNUAL_SCALE),
        )
        .pipe(
            _hxz_us_class_fill,
            security_months.lazy()
            .filter(pl.col("firm").is_not_null())
            .select("id", "eom", "firm", me="me_lag1"),
            "eom",
        )
        .filter(pl.col("roe").is_not_null())
        .sort("id", "eom")
        .collect()
    )


def assign_hxz_june_portfolios(
    monthly_panel: pl.DataFrame,
    annual: pl.DataFrame,
    min_stocks_bp: int = FACTOR_MIN_STOCKS_BP,
) -> pl.DataFrame:
    """
    Description:
        The June size and I/A assignments, formed once a year and held from July
        to June. Breakpoints are per (excntry, June) over the breakpoint pool (NYSE
        in the US, size_grp elsewhere), each with min_stocks_bp pool stocks.
    Steps:
        1) June rows of the monthly panel joined to the annual characteristics
           (compute_hxz_annual_characteristics) on (id, June month end); eligible when
           not financial with BE > 0 and ME > 0.
        2) The size median and the I/A 30th and 70th percentiles over the eligible
           pool stocks with an I/A (compute_breakpoints). The size pool is the
           breakpoint pool without financials, whatever their book equity, in
           every country.
        3) Size 1 at or below the median, else 2; I/A 1, 2 or 3.
    Output:
        Eager [excntry, id, formation_eom, size_port, inv_port].
    """
    june = (
        monthly_panel.filter(pl.col("date").dt.month() == 6)
        .with_columns(formation_eom="date")
        .join(annual, on=["id", "formation_eom"], how="left")
        .with_columns(sort_elig=~pl.col("is_fin") & (pl.col("be_a") > 0) & (pl.col("me") > 0))
    )
    size_pool = pl.col("bp_pool") & ~pl.col("is_fin")
    june_breaks = compute_breakpoints(
        june,
        size_pool,
        {"inv": ("inv", pl.col("sort_elig") & pl.col("inv").is_not_null())},
        min_stocks_bp,
    )
    return june.join(june_breaks, on=["excntry", "date"], how="left").select(
        "excntry",
        "id",
        "formation_eom",
        size_port=pl.when(pl.col("sort_elig"))
        .then(_assign_bucket("me", ["sizemedn"], [1, 2]))
        .cast(pl.Int64),
        inv_port=pl.when(pl.col("sort_elig"))
        .then(_assign_bucket("inv", ["inv_lo", "inv_hi"], [1, 2, 3]))
        .cast(pl.Int64),
    )


def assign_hxz_roe_portfolios(
    monthly_panel: pl.DataFrame,
    roe: pl.DataFrame,
    min_stocks_bp: int = FACTOR_MIN_STOCKS_BP,
) -> pl.DataFrame:
    """
    Description:
        The monthly Roe assignments, formed at the end of the previous month.
    Steps:
        1) Every month of the monthly panel joined to the Roe table
           (compute_hxz_roe_by_month) on (id, month end); eligible when not
           financial at the end of the previous month, when the sort is formed
           (fin_lag1), with a Roe. A stock without a row in the previous month
           (fin_lag1 null) is not sorted.
        2) Roe 30th and 70th percentiles over the eligible stocks that were in the
           breakpoint pool at the end of the previous month, when the sort is formed
           (pool_lag1; country_breakpoints), each with min_stocks_bp stocks.
        3) Roe 1, 2 or 3.
    Output:
        Eager [excntry, id, date, roe_port].
    """
    keys = ["excntry", "date"]
    roe_months = (
        monthly_panel.select("excntry", "id", "date", "fin_lag1", "pool_lag1")
        .join(roe, left_on=["id", "date"], right_on=["id", "eom"], how="left")
        .with_columns(roe_elig=~pl.col("fin_lag1") & pl.col("roe").is_not_null())
    )
    roe_breaks = country_breakpoints(
        roe_months.filter(pl.col("pool_lag1").fill_null(False) & pl.col("roe_elig")),
        [("roe", FACTOR_BP_LO_Q, "roe_lo"), ("roe", FACTOR_BP_HI_Q, "roe_hi")],
        group_keys=keys,
        min_stocks=min_stocks_bp,
    )
    return roe_months.join(roe_breaks, on=keys, how="left").select(
        "excntry",
        "id",
        "date",
        roe_port=pl.when(pl.col("roe_elig"))
        .then(_assign_bucket("roe", ["roe_lo", "roe_hi"], [1, 2, 3]))
        .cast(pl.Int64),
    )


def build_hxz_return_data(
    monthly_panel: pl.DataFrame,
    june_assignments: pl.DataFrame,
    roe_assignments: pl.DataFrame,
) -> pl.DataFrame:
    """
    Description:
        The monthly rows the factors are computed from: each stock-month with its
        size, I/A and Roe portfolios and its weight, from the row's hxz_start
        (HXZ_US_START in the US, HXZ_ROW_START elsewhere). The start applies after
        the sorts, so the first months take the previous June's portfolios.
    Steps:
        1) The June assignments on (excntry, id, formation_eom), the Roe
           assignments on (excntry, id, month).
        2) Rows from hxz_start on; w = me_lag1, the ME at the end of the previous
           month, null unless the stock was in the sample then (in_sample_at_start).
    Output:
        Eager [excntry, id, sec, date, ret, w, size_port, inv_port, roe_port]; sec,
        the holding, is the security, as id.
    """
    return (
        monthly_panel.with_columns(formation_eom=formation_eom())
        .join(june_assignments, on=["excntry", "id", "formation_eom"], how="left")
        .join(roe_assignments, on=["excntry", "id", "date"], how="left")
        .filter(pl.col("date") >= pl.col("hxz_start"))
        .select(
            "excntry",
            "id",
            "date",
            "ret",
            "size_port",
            "inv_port",
            "roe_port",
            sec="id",
            w=pl.when("in_sample_at_start").then(pl.col("me_lag1")),
        )
    )


def compute_hxz_factor_returns(
    return_data: pl.DataFrame, min_stocks_pf: int = FACTOR_MIN_STOCKS_PF
) -> pl.DataFrame:
    """
    Description:
        HXZ factor returns per (excntry, date) from the 18 size x I/A x Roe
        portfolios, value-weighted by w (compute_portfolio_returns): monthly the ME
        at the end of the previous month, daily the ME at the end of the previous
        trading day (build_daily_return_data). A portfolio
        with fewer than min_stocks_pf stocks is null, in every country.
    Steps:
        1) The 18 portfolio returns, hxz_S<size>I<I/A>R<Roe>.
        2) me_hxz = the 9 small portfolios' mean minus the 9 big ones'; ia_hxz = low
           minus high I/A and roe_hxz = high minus low Roe, each over 6 portfolios
           (_long_short_spread). A null portfolio drops out of its mean, so a thin
           country keeps its legs.
    Output:
        [excntry, date, me_hxz, ia_hxz, roe_hxz], sorted by (excntry, date).
    """
    labels = [f"S{i}I{j}R{k}" for i in (1, 2) for j in (1, 2, 3) for k in (1, 2, 3)]
    frame = return_data.filter(pl.col("w").is_finite() & pl.col("ret").is_finite()).with_columns(
        hxz_port=pl.format("S{}I{}R{}", "size_port", "inv_port", "roe_port"),
    )
    vw = compute_portfolio_returns(frame, "hxz", labels, min_stocks_pf)
    return vw.select(
        "excntry",
        "date",
        me_hxz=_long_short_spread(
            "hxz",
            [b for b in labels if "S1" in b],
            [b for b in labels if "S2" in b],
            ignore_nulls=True,
        ),
        ia_hxz=_long_short_spread(
            "hxz",
            [b for b in labels if "I1" in b],
            [b for b in labels if "I3" in b],
            ignore_nulls=True,
        ),
        roe_hxz=_long_short_spread(
            "hxz",
            [b for b in labels if "R3" in b],
            [b for b in labels if "R1" in b],
            ignore_nulls=True,
        ),
    ).sort(["excntry", "date"])


@measure_time
def gen_hxz_data(
    paths: DataPaths,
    monthly_factors_path: Path,
    daily_factors_path: Path,
) -> None:
    """
    Description:
        Build the q-factors of Hou, Xue and Zhang (2015) for every country, monthly
        and daily, from a 2x3x3 sort on size, I/A and Roe. The rules, which of them
        follow Hou, Xue and Zhang and which are our implementation choices, are in
        documentation/hxz_factors.md.
    Steps:
        1) Panel: the monthly stock panel (build_hxz_panel).
        2) Signals, linked through the world_msf security-months
           (load_hxz_security_months): I/A and annual BE by June sort (formation_eom)
           (compute_hxz_annual_characteristics) and Roe by month
           (compute_hxz_roe_by_month, with the US quarters of
           compute_hxz_us_quarterly_roe, from the announcement dates main.py builds
           first).
        3) Portfolios: the June size and I/A sorts (assign_hxz_june_portfolios) and
           the monthly Roe sorts (assign_hxz_roe_portfolios).
        4) Return data: monthly rows from each row's hxz_start, weighted by ME at
           the end of the previous month (build_hxz_return_data); daily, the monthly
           holdings on each trading day, weighted by ME at the end of the previous
           trading day (build_daily_return_data).
        5) Factor returns at both frequencies (compute_hxz_factor_returns).
    Output:
        - <monthly_factors_path> [excntry, eom, me_hxz, ia_hxz, roe_hxz]
        - <daily_factors_path> [excntry, date, me_hxz, ia_hxz, roe_hxz]
    """
    monthly_panel = build_hxz_panel(paths)
    security_months = load_hxz_security_months(paths)
    annual = compute_hxz_annual_characteristics(paths, security_months)
    roe = compute_hxz_roe_by_month(paths, compute_hxz_us_quarterly_roe(paths), security_months)
    del security_months
    june_assignments = assign_hxz_june_portfolios(monthly_panel, annual, FACTOR_MIN_STOCKS_BP)
    roe_assignments = assign_hxz_roe_portfolios(monthly_panel, roe, FACTOR_MIN_STOCKS_BP)
    del annual, roe
    monthly_return_data = build_hxz_return_data(monthly_panel, june_assignments, roe_assignments)
    del monthly_panel, june_assignments, roe_assignments
    compute_hxz_factor_returns(monthly_return_data, FACTOR_MIN_STOCKS_PF).rename(
        {"date": "eom"}
    ).write_parquet(monthly_factors_path)
    ports = ["size_port", "inv_port", "roe_port"]
    daily_return_data = build_daily_return_data(
        paths,
        # Only stocks in all three sorts are held; without this filter the daily
        # rows would include every stock (same factors, far more memory).
        monthly_return_data.filter(pl.all_horizontal(pl.col(ports).is_not_null())),
        pl.when(pl.col("me") > 0)
        .then(pl.col("me"))
        .forward_fill()
        .shift(1)
        .fill_null(pl.col("w_month")),
        label_cols=tuple(ports),
    )
    del monthly_return_data
    compute_hxz_factor_returns(daily_return_data, FACTOR_MIN_STOCKS_PF).write_parquet(
        daily_factors_path
    )


def build_dhs_panel(paths: DataPaths, first_year: int = DHS_FIRST_YEAR) -> pl.DataFrame:
    """
    Description:
        The monthly stock panel of the DHS factors: the FF universe (load_factor_universe),
        each security its own stock. Daniel, Hirshleifer and Sun keep the
        stock-months with a return and a positive ME (price and shares); here the
        ME screen is judged when the portfolio is formed: a stock is sized, sets
        breakpoints and gives the next month's weight (me_lag1) only from a month
        with a positive ME, and a stock held in month t keeps its month-t return,
        a delisting return included, whatever its ME or exchange at the end of t.
        Judged at t, the screens would drop a stock that delists or loses its price
        in t with information from after the portfolio is formed, and a null return
        at t-1 would drop the stock at t. The universe keeps a month in which the
        stock was in the sample at its start, and a month's return is held only
        when the stock was in the sample at its start (in_sample_at_start,
        build_dhs_return_data). A US row whose CRSP price is from before the
        month's last trading day (last_day_prc false) has no ME, as in the FF and
        HXZ factors. From first_year (DHS_FIRST_YEAR).
    Steps:
        1) load_factor_universe; id = the security (sec); a return spanning a gap
           (ret_lag_dif over one month) is null.
        2) ME null unless positive and last_day_prc.
        3) is_fin from JKP's world_msf (is_financial); fin_june, FIN's financial
           screen at formation: is_fin of the stock's last world_msf month up to the
           June the portfolio was formed (formation_eom), else the month's.
        4) me_lag1, the weight, and fin_lag1, PEAD's financial screen at
           formation: ME and is_fin of the stock's row in the previous calendar
           month, else null.
    Output:
        Eager [excntry, id, date, ret, me, me_lag1, bp_pool, is_fin, fin_lag1,
        fin_june, in_sample_at_start].
    """
    financial = pl.scan_parquet(paths.interim_dir / "world_msf.parquet").select(
        pl.col("id").cast(pl.Int64), "eom", is_fin=is_financial()
    )
    return (
        load_factor_universe(paths, "monthly")
        .select(
            "excntry",
            "date",
            "me",
            "bp_pool",
            "last_day_prc",
            "in_sample_at_start",
            id="sec",
            ret=pl.when(pl.col("ret_lag_dif") <= _max_return_gap("monthly")).then(pl.col("ret")),
        )
        .filter(pl.col("date").dt.year() >= first_year)
        .with_columns(me=pl.when(pl.col("last_day_prc") & (pl.col("me") > 0)).then(pl.col("me")))
        .join(financial.rename({"eom": "date"}), on=["id", "date"], how="left")
        .with_columns(formation_eom=formation_eom())
        # FIN's screen at formation: the stock's last world_msf month up to the June
        .sort("formation_eom")
        .join_asof(
            financial.select("id", formation_eom="eom", fin_june="is_fin").sort("formation_eom"),
            on="formation_eom",
            by="id",
        )
        .with_columns(fin_june=pl.coalesce("fin_june", "is_fin"))
        .sort("id", "date")
        .with_columns(
            me_lag1=previous_month_value("me", "id"),
            fin_lag1=previous_month_value("is_fin", "id"),
        )
        .select(
            "excntry",
            "id",
            "date",
            "ret",
            "me",
            "me_lag1",
            "bp_pool",
            "is_fin",
            "fin_lag1",
            "fin_june",
            "in_sample_at_start",
        )
        .collect()
    )


def select_dhs_reports(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        The fiscal reports the FIN signals use, per rule: the latest acc_std_ann
        report of each gvkey and June sort it first enters (formation_eom, the June
        after the calendar year of its fiscal year end). The
        US rule takes every report, as the authors' code; the ex-US rule only those
        known at the June sort (add_known_at_june), so an earlier report of the
        year that was public by June takes the place of a later one.
    Steps:
        1) JKP's annual accounting with a gvkey and a source, flagged known or not
           at the June sort.
        2) One copy per rule (us_rule); the ex-US copy keeps the known reports.
        3) The latest report per (gvkey, formation_eom, us_rule).
    Output:
        Lazy [gvkey, datadate, source, be_x, csho_gr1, formation_eom, us_rule].
    """
    jkp_acc = (
        pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet")
        .filter(pl.col("gvkey").is_not_null() & pl.col("source").is_not_null())
        .select(
            pl.col("gvkey").cast(pl.Utf8),
            "datadate",
            "source",
            "be_x",
            "csho_gr1",
            formation_eom=pl.date(pl.col("datadate").dt.year() + 1, 6, 30),
        )
    )
    return (
        add_known_at_june(jkp_acc.collect(), _report_announcements(paths))
        .lazy()
        .join(pl.LazyFrame({"us_rule": [True, False]}), how="cross")
        .filter(pl.col("us_rule") | pl.col("known_at_june"))
        .sort("gvkey", "us_rule", "formation_eom", "datadate")
        .unique(["gvkey", "formation_eom", "us_rule"], keep="last", maintain_order=True)
        .drop("known_at_june")
    )


def link_dhs_reports_to_securities(
    paths: DataPaths, reports: pl.LazyFrame, first_year: int
) -> pl.LazyFrame:
    """
    Description:
        Each report of select_dhs_reports linked to its securities, one per
        security, rule and June sort, with the book equity of the previous fiscal year.
        US rule, as the authors' code: a report goes to the securities that
        carried its gvkey at the end of its fiscal period, from Compustat fiscal
        year first_year; the previous book equity is the security's, so for a CRSP
        permno it may come from its previous gvkey. Ex-US rule, as the FF and HXZ
        factors: a report goes to the security that carries its gvkey in the June
        after its fiscal year, from the June of first_year; a security with that
        June row and no report through its June gvkey takes the report through the
        gvkey it carried at the end of the fiscal period. The previous book equity
        is the gvkey's.
    Steps:
        1) Reports from first_year, joined to the securities that carried their
           gvkey in the link month (load_security_gvkeys), each rule on its
           securities: the US rule on US ones, the ex-US rule on those without
           CRSP data.
        2) The ex-US fiscal-year-end fallback for June securities without a link.
        3) The latest report per (id, us_rule, formation_eom); be_prev, the previous fiscal
           year's be_x of the security (US rule) or of the gvkey (ex-US rule).
    Output:
        Lazy [gvkey, datadate, source, be_x, csho_gr1, formation_eom, compustat_fyear,
        us_rule, id, us, crsp, be_prev]; compustat_fyear is Compustat's fiscal year.
    """
    us_rule = pl.col("us_rule")
    by_rule = ["id", "us_rule"]
    # Compustat's fiscal year: one ending in January to May belongs to the year before
    compustat_fyear = pl.col("datadate").dt.year() - (pl.col("datadate").dt.month() <= 5).cast(
        pl.Int32
    )
    # US rule: the fiscal period end; ex-US rule: the June after the fiscal year
    link_month = pl.when(us_rule).then(pl.col("datadate").dt.month_end()).otherwise("formation_eom")
    linked_cols = [
        "gvkey",
        "datadate",
        "source",
        "be_x",
        "csho_gr1",
        "formation_eom",
        "compustat_fyear",
        "us_rule",
        "id",
        "us",
        "crsp",
    ]
    security_gvkeys = _expand_to_rules(load_security_gvkeys(paths))
    reports_in_sample = reports.with_columns(compustat_fyear=compustat_fyear).filter(
        pl.when(us_rule)
        .then(pl.col("compustat_fyear") >= first_year)
        .otherwise(pl.col("formation_eom").dt.year() >= first_year)
    )
    at_link_month = reports_in_sample.join(
        security_gvkeys.filter(pl.col("gvkey").is_not_null()),
        left_on=["us_rule", "gvkey", link_month],
        right_on=["us_rule", "gvkey", "eom"],
    ).select(linked_cols)
    june_securities = security_gvkeys.filter(~us_rule & (pl.col("eom").dt.month() == 6)).select(
        "id", formation_eom="eom"
    )
    # a report goes to the securities that carried its gvkey at the end of its fiscal period
    at_fiscal_end = (
        reports_in_sample.filter(~us_rule)
        .join(
            security_gvkeys.filter(pl.col("gvkey").is_not_null()),
            left_on=["us_rule", "gvkey", pl.col("datadate").dt.month_end()],
            right_on=["us_rule", "gvkey", "eom"],
        )
        .select(linked_cols)
        .join(june_securities, on=["id", "formation_eom"], how="semi")
        .join(at_link_month.filter(~us_rule), on=["id", "formation_eom"], how="anti")
    )
    along_security = {"partition_by": by_rule, "order_by": "formation_eom"}
    return (
        pl.concat([at_link_month, at_fiscal_end])
        .sort(*by_rule, "formation_eom", "datadate", "gvkey")
        .unique([*by_rule, "formation_eom"], keep="last", maintain_order=True)
        .with_columns(
            be_prev_security=pl.when(
                pl.col("formation_eom").shift(1).over(**along_security)
                == pl.col("formation_eom").dt.offset_by("-1y")
            ).then(pl.col("be_x").shift(1).over(**along_security))
        )
        .join(
            reports.filter(us_rule).select(
                "gvkey",
                be_prev_gvkey="be_x",
                formation_eom=pl.col("formation_eom").dt.offset_by("1y"),
            ),
            on=["gvkey", "formation_eom"],
            how="left",
        )
        .select(
            *linked_cols,
            be_prev=pl.when(us_rule).then("be_prev_security").otherwise("be_prev_gvkey"),
        )
    )


def compute_dhs_ir(
    security_months: pl.LazyFrame, linked_reports: pl.LazyFrame, first_year: int
) -> pl.LazyFrame:
    """
    Description:
        IR, the composite issuance of the FIN factor: minus JKP's eqnpo_60m in
        June, null when the be_x of the report of the fiscal year before the June
        is missing or negative. Under the US rule, as the authors' code, IR also
        needs a return in each of the DHS_IR_MONTHS calendar months up to the June,
        counting from first_year.
    Steps:
        1) Per security and rule, the months with a return over the DHS_IR_MONTHS
           calendar months to each month.
        2) June rows from first_year; IR, null under the US rule without every
           return.
        3) The be_x of the security's report of the year before the June.
    Output:
        Lazy [id, us_rule, formation_eom, ir]; formation_eom is the June.
    """
    us_rule = pl.col("us_rule")
    by_rule = ["id", "us_rule"]
    counts_for_ir = (
        pl.col("ret").is_not_null()
        & (pl.col("ret_lag_dif") == 1)
        & (pl.col("eom").dt.year() >= first_year)
    )
    has_all_returns = pl.col("months_with_return") == DHS_IR_MONTHS
    return (
        security_months.with_columns(
            months_with_return=counts_for_ir.cast(pl.Int32)
            .rolling_sum_by("eom", f"{DHS_IR_MONTHS}mo")
            .over(by_rule)
        )
        .filter((pl.col("eom").dt.month() == 6) & (pl.col("eom").dt.year() >= first_year))
        .select(*by_rule, formation_eom="eom", ir=pl.when(~us_rule | has_all_returns).then("ir"))
        # the IR of a June needs only the report of the fiscal year before it, known by then
        .join(
            linked_reports.select(*by_rule, "be_x", "formation_eom"), on=[*by_rule, "formation_eom"]
        )
        .select(*by_rule, "formation_eom", ir=pl.when(pl.col("be_x") >= 0).then(pl.col("ir")))
    )


def compute_dhs_issuance_characteristics(
    paths: DataPaths, first_year: int = DHS_FIRST_YEAR
) -> pl.DataFrame:
    """
    Description:
        The two issuance signals of the FIN factor of Daniel, Hirshleifer and Sun
        (2020) for the sort of each June: NS, log(1 + csho_gr1) of the report of
        the year before the June, null when zero or when the be_x of the year
        before that report is missing or negative; and IR (compute_dhs_ir). A US
        security takes the US rule, any other the ex-US rule; a US security
        without CRSP data takes the ex-US-rule signal where the US rule gives none
        and its firm files with Compustat Global (global_filer_fallback). Under the
        US rule the first fiscal year (first_year) has no NS. The departures from
        the authors' code are in documentation/dhs_factors.md.
    Steps:
        1) The securities of each rule: world_data_prelim, US securities under the
           US rule and those without CRSP data under the ex-US rule.
        2) Reports (select_dhs_reports), linked to securities
           (link_dhs_reports_to_securities); NS.
        3) IR (compute_dhs_ir).
        4) Per security and June, each rule's signals; the Compustat Global
           fallback.
    Output:
        Eager [id, formation_eom, ns, ir], one row per security and June
        (formation_eom) with either signal.
    """
    us_rule = pl.col("us_rule")
    by_rule = ["id", "us_rule"]
    security_months = _expand_to_rules(
        pl.scan_parquet(paths.interim_dir / "world_data_prelim.parquet").select(
            "eom",
            "ret",
            "ret_lag_dif",
            pl.col("id").cast(pl.Int64),
            gvkey=pl.col("gvkey").cast(pl.Utf8),
            ir=-pl.col("eqnpo_60m"),
            us=pl.col("excntry") == US_EXCNTRY,
            crsp=pl.col("source_crsp") == 1,
        )
    )
    linked_reports = link_dhs_reports_to_securities(paths, select_dhs_reports(paths), first_year)
    valid_ns = (pl.col("be_prev") >= 0) & (pl.col("csho_gr1").log1p() != 0)
    return (
        linked_reports.select(
            *by_rule,
            "us",
            "crsp",
            "formation_eom",
            ns=pl.when(valid_ns & (~us_rule | (pl.col("compustat_fyear") > first_year))).then(
                pl.col("csho_gr1").log1p()
            ),
            global_filer=pl.col("source") == "GLOBAL",
        )
        .join(
            compute_dhs_ir(security_months, linked_reports, first_year),
            on=[*by_rule, "formation_eom"],
            how="left",
        )
        .pipe(_combine_rules, ["id", "formation_eom"], ["ns", "ir"])
        .filter(pl.col("ns").is_not_null() | pl.col("ir").is_not_null())
        .collect()
    )


def compute_dhs_pead_signal(paths: DataPaths) -> pl.DataFrame:
    """
    Description:
        The signal of the PEAD factor of Daniel, Hirshleifer and Sun (2020) on its
        holding month: the announcement return (abr, compute_announcement_returns)
        known at the end of month t, for holding in month t + 1.
    Steps:
        1) interim/announcement_return.parquet, eom moved to the next month-end.
    Output:
        Eager [id, date, abr], date the holding month.
    """
    return pl.read_parquet(paths.interim_dir / "announcement_return.parquet").select(
        id=pl.col("id").cast(pl.Int64),
        date=pl.col("eom").dt.offset_by("1mo").dt.month_end(),
        abr="abr",
    )


def assign_dhs_fin_portfolios(
    monthly_panel: pl.DataFrame,
    issuance_characteristics: pl.DataFrame,
    size_medians: pl.DataFrame,
    min_stocks_bp: int,
) -> pl.DataFrame:
    """
    Description:
        The FIN portfolios of Daniel, Hirshleifer and Sun (2020): size (S, B) x
        issuance (L, M, H), formed each June and held from July to June. NS is L at
        or below the median of the negative NS and H above the 70th percentile of
        the positive NS; IR is L at or below its 20th and H above its 80th
        percentile. Issuance is H when one class is H and the other H or missing, L
        likewise, else M. Size is the June ME against the June size median.
    Steps:
        1) Sorted stock-months: not financial in June (fin_june), with NS or IR for
           the year; one row per stock and year, its first.
        2) NS and IR breakpoints per (excntry, formation_eom) from the June rows of the
           non-financial pool stocks with ME (country_breakpoints); the issuance
           class, none without breakpoints.
        3) June size; fin_port on every sorted month.
    Output:
        Eager [id, date, fin_port], e.g. "SL".
    """
    formation_keys = ["excntry", "formation_eom"]
    ir_lo_q, ir_hi_q = DHS_QUINTILE_BREAKPOINTS
    sorted_months = (
        monthly_panel.filter(~pl.col("fin_june"))
        .with_columns(formation_eom=formation_eom())
        .join(issuance_characteristics, on=["id", "formation_eom"])
    )
    june_pool = (
        monthly_panel.filter(
            (pl.col("date").dt.month() == 6)
            & ~pl.col("is_fin")
            & pl.col("bp_pool").fill_null(False)
            & pl.col("me").is_not_null()
        )
        .select("excntry", "id", formation_eom="date")
        .join(issuance_characteristics, on=["id", "formation_eom"])
    )
    ns_lo, ns_hi, ir_breakpoints = (
        country_breakpoints(
            june_pool.filter(signal), spec, group_keys=formation_keys, min_stocks=min_stocks_bp
        )
        for spec, signal in [
            ([("ns", DHS_NS_NEG_BREAKPOINT, "ns_lo")], pl.col("ns") < 0),
            ([("ns", DHS_NS_POS_BREAKPOINT, "ns_hi")], pl.col("ns") > 0),
            ([("ir", ir_lo_q, "ir_lo"), ("ir", ir_hi_q, "ir_hi")], pl.col("ir").is_not_null()),
        ]
    )
    ns_class = (
        pl.when(pl.col("ns") < 0)
        .then(_assign_bucket("ns", ["ns_lo"], ["L", "M"]))
        .when(pl.col("ns") > 0)
        .then(_assign_bucket("ns", ["ns_hi"], ["M", "H"]))
    )
    ir_class = _assign_bucket("ir", ["ir_lo", "ir_hi"], ["L", "M", "H"])
    class_cols = pl.col("ns_class", "ir_class")
    issuance_class = (
        sorted_months.sort("id", "date")
        .unique(["id", "formation_eom"], keep="first", maintain_order=True)
        .join(ns_lo, on=formation_keys, how="left")
        .join(ns_hi, on=formation_keys, how="left")
        .join(ir_breakpoints, on=formation_keys, how="left")
        .with_columns(ns_class=ns_class, ir_class=ir_class)
        .filter(pl.any_horizontal(class_cols.is_not_null()))
        .select(
            "id",
            "formation_eom",
            issuance=pl.when(pl.all_horizontal(class_cols.fill_null("H") == "H"))
            .then(pl.lit("H"))
            .when(pl.all_horizontal(class_cols.fill_null("L") == "L"))
            .then(pl.lit("L"))
            .otherwise(pl.lit("M")),
        )
    )
    june_me = monthly_panel.filter(pl.col("date").dt.month() == 6).select(
        "id", me_june="me", formation_eom="date"
    )
    june_median = size_medians.filter(pl.col("date").dt.month() == 6).select(
        "excntry", "sizemedn", formation_eom="date"
    )
    size = _assign_bucket("me_june", ["sizemedn"], ["S", "B"])
    return (
        sorted_months.join(issuance_class, on=["id", "formation_eom"])
        .join(june_me, on=["id", "formation_eom"], how="left")
        .join(june_median, on=formation_keys, how="left")
        .select("id", "date", fin_port=size + pl.col("issuance"))
        .filter(pl.col("fin_port").is_not_null())
    )


def assign_dhs_pead_portfolios(
    monthly_panel: pl.DataFrame,
    pead_signal: pl.DataFrame,
    size_medians: pl.DataFrame,
    min_stocks_bp: int,
) -> pl.DataFrame:
    """
    Description:
        The PEAD portfolios of Daniel, Hirshleifer and Sun (2020): size (S, B) x
        announcement return (L, M, H), formed each month. abr is L at or below its
        20th and H above its 80th percentile, else M. Size is the previous month's
        ME against the previous month's size median.
    Steps:
        1) Sorted stock-months: not financial at the end of the previous month
           (fin_lag1), with an abr then (compute_dhs_pead_signal) and ME then
           (me_lag1).
        2) abr breakpoints per (excntry, date) from the previous month's rows of the
           non-financial pool stocks with ME (country_breakpoints).
        3) The previous month's size median; pead_port.
    Output:
        Eager [id, date, pead_port], e.g. "BH".
    """
    month_keys = ["excntry", "date"]
    abr_lo_q, abr_hi_q = DHS_QUINTILE_BREAKPOINTS
    in_pool = ~pl.col("is_fin") & pl.col("bp_pool").fill_null(False) & pl.col("me").is_not_null()
    sorted_months = monthly_panel.join(pead_signal, on=["id", "date"]).filter(
        ~pl.col("fin_lag1").fill_null(True) & pl.col("me_lag1").is_not_null()
    )
    previous_month_rows = monthly_panel.with_columns(
        date=pl.col("date").dt.offset_by("1mo").dt.month_end()
    ).join(pead_signal, on=["id", "date"])
    breakpoints = country_breakpoints(
        previous_month_rows.filter(in_pool),
        [("abr", abr_lo_q, "abr_lo"), ("abr", abr_hi_q, "abr_hi")],
        group_keys=month_keys,
        min_stocks=min_stocks_bp,
    )
    previous_median = size_medians.select(
        "excntry", "sizemedn", date=pl.col("date").dt.offset_by("1mo").dt.month_end()
    )
    size = _assign_bucket("me_lag1", ["sizemedn"], ["S", "B"])
    return (
        sorted_months.join(breakpoints, on=month_keys)
        .join(previous_median, on=month_keys, how="left")
        .select(
            "id",
            "date",
            pead_port=size + _assign_bucket("abr", ["abr_lo", "abr_hi"], ["L", "M", "H"]),
        )
        .filter(pl.col("pead_port").is_not_null())
    )


def build_dhs_return_data(
    monthly_panel: pl.DataFrame, fin_assignments: pl.DataFrame, pead_assignments: pl.DataFrame
) -> pl.DataFrame:
    """
    Description:
        The monthly holdings of the DHS factors: each panel stock-month held in a
        FIN or a PEAD portfolio, with its return and its weight, the ME at the end
        of the previous month, null unless the stock was in the sample then
        (in_sample_at_start).
    Steps:
        1) The FIN and PEAD portfolios on the panel rows; keep rows in either.
    Output:
        Eager [excntry, id, date, ret, w, fin_port, pead_port, sec]; sec = id, each
        security its own stock (build_daily_return_data reads it).
    """
    return (
        monthly_panel.join(fin_assignments, on=["id", "date"], how="left")
        .join(pead_assignments, on=["id", "date"], how="left")
        .filter(pl.col("fin_port").is_not_null() | pl.col("pead_port").is_not_null())
        .select(
            "excntry",
            "id",
            "date",
            "ret",
            w=pl.when("in_sample_at_start").then(pl.col("me_lag1")),
            fin_port="fin_port",
            pead_port="pead_port",
            sec="id",
        )
    )


def compute_dhs_factor_returns(return_data: pl.DataFrame, min_stocks_pf: int) -> pl.DataFrame:
    """
    Description:
        FIN and PEAD returns per (excntry, date) from their six size x signal
        portfolios, value-weighted by w (compute_portfolio_returns): monthly the ME at the
        end of the previous month, daily that weight grown by the stock's daily
        returns since the start of the month (build_daily_return_data). A portfolio
        with fewer than min_stocks_pf stocks is null, and so is a factor with a null
        portfolio.
    Steps:
        1) The six portfolio returns of each factor.
        2) fin_dhs = low minus high issuance, (SL + BL)/2 - (SH + BH)/2; pead_dhs =
           high minus low announcement return (_long_short_spread).
    Output:
        [excntry, date, fin_dhs, pead_dhs], sorted by (excntry, date).
    """
    labels = [f"{size}{signal}" for size in "SB" for signal in "LMH"]
    held = return_data.filter(pl.col("w").is_finite() & pl.col("ret").is_finite())
    legs = [compute_portfolio_returns(held, s, labels, min_stocks_pf) for s in ("fin", "pead")]
    return (
        functools.reduce(
            lambda a, b: a.join(b, on=["excntry", "date"], how="full", coalesce=True), legs
        )
        .select(
            "excntry",
            "date",
            fin_dhs=_long_short_spread("fin", ["SL", "BL"], ["SH", "BH"]),
            pead_dhs=_long_short_spread("pead", ["SH", "BH"], ["SL", "BL"]),
        )
        .sort("excntry", "date")
    )


@measure_time
def gen_dhs_data(
    paths: DataPaths,
    monthly_factors_path: Path,
    daily_factors_path: Path,
    first_year: int = DHS_FIRST_YEAR,
) -> None:
    """
    Description:
        Build the FIN and PEAD factors of Daniel, Hirshleifer and Sun (2020) for
        every country, monthly and daily. The rules, which of them follow the
        authors and which are our implementation choices, are in
        documentation/dhs_factors.md. first_year (DHS_FIRST_YEAR) starts the data
        in that year; the default precedes the data, 1966 reproduces the authors'.
        Reads interim/announcement_return.parquet, so compute_announcement_returns
        must run first (main.py does).
    Steps:
        1) Panel: the monthly stock panel (build_dhs_panel).
        2) Signals: NS and IR (compute_dhs_issuance_characteristics); the
           announcement return on its holding month (compute_dhs_pead_signal).
        3) Portfolios: FIN (assign_dhs_fin_portfolios) and PEAD
           (assign_dhs_pead_portfolios), sized against the FF size medians
           (size_breakpoints over build_ff_firm_panel).
        4) Return data: the monthly holdings (build_dhs_return_data) and their daily
           rows (build_daily_return_data, the weight grown by the stock's daily
           returns since the start of the month).
        5) Factor returns (compute_dhs_factor_returns), monthly and daily.
    Output:
        - <monthly_factors_path> [excntry, eom, fin_dhs, pead_dhs]
        - <daily_factors_path> [excntry, date, fin_dhs, pead_dhs]
    """
    monthly_panel = build_dhs_panel(paths, first_year)
    issuance_characteristics = compute_dhs_issuance_characteristics(paths, first_year)
    pead_signal = compute_dhs_pead_signal(paths)
    size_medians = size_breakpoints(
        build_ff_firm_panel(paths, "monthly"), pl.col("bp_pool"), FACTOR_MIN_STOCKS_BP
    )
    fin_assignments = assign_dhs_fin_portfolios(
        monthly_panel, issuance_characteristics, size_medians, FACTOR_MIN_STOCKS_BP
    )
    pead_assignments = assign_dhs_pead_portfolios(
        monthly_panel, pead_signal, size_medians, FACTOR_MIN_STOCKS_BP
    )
    del issuance_characteristics, pead_signal, size_medians
    monthly_return_data = build_dhs_return_data(monthly_panel, fin_assignments, pead_assignments)
    del monthly_panel, fin_assignments, pead_assignments
    compute_dhs_factor_returns(monthly_return_data, FACTOR_MIN_STOCKS_PF).rename(
        {"date": "eom"}
    ).write_parquet(monthly_factors_path)
    daily_return_data = build_daily_return_data(
        paths,
        monthly_return_data,
        pl.col("w_month") * (1.0 + pl.col("ret")).cum_prod().shift(1).fill_null(1.0),
        label_cols=("fin_port", "pead_port"),
    )
    compute_dhs_factor_returns(daily_return_data, FACTOR_MIN_STOCKS_PF).write_parquet(
        daily_factors_path
    )


def _build_industry_daily_returns(
    data: pl.DataFrame,
    daily: pl.DataFrame,
    industry_col: str,
    bp_min_n: int,
    excntry: str,
    industry_transform: pl.Expr | None = None,
) -> pl.DataFrame:
    """Build daily industry portfolio returns from monthly formation-month weights.

    Description:
        Form (industry, eom) weights on the monthly frame, then apply them to
        the next month's daily returns. Weights are EW, VW (by ``me``), and
        VW-cap (by ``me_cap``). Groups with fewer than ``bp_min_n`` stocks
        are dropped.
    Output:
        DataFrame with columns [industry_col, date, n, ret_ew, ret_vw,
        ret_vw_cap, excntry].
    """
    weights_data = (
        data.lazy()
        .filter(pl.col(industry_col).is_not_null())
        .select("id", "eom", industry_col, "me", "me_cap")
    )
    if industry_transform is not None:
        weights_data = weights_data.with_columns(industry_transform)

    grp = [industry_col, "eom"]
    weights = (
        weights_data.filter(pl.len().over(grp) >= bp_min_n)
        .with_columns(
            (1 / pl.len().over(grp)).alias("w_ew"),
            (pl.col("me") / pl.col("me").sum().over(grp)).alias("w_vw"),
            (pl.col("me_cap") / pl.col("me_cap").sum().over(grp)).alias("w_vw_cap"),
        )
        .join(daily.lazy(), left_on=["id", "eom"], right_on=["id", "eom_lag1"], how="left")
        .filter(pl.col("ret_exc").is_not_null())
        .group_by(industry_col, "date")
        .agg(
            pl.len().alias("n"),
            (pl.col("w_ew") * pl.col("ret_exc")).sum().alias("ret_ew"),
            (pl.col("w_vw") * pl.col("ret_exc")).sum().alias("ret_vw"),
            (pl.col("w_vw_cap") * pl.col("ret_exc")).sum().alias("ret_vw_cap"),
        )
        .with_columns(pl.lit(excntry).str.to_uppercase().alias("excntry"))
    )
    return weights.collect()


def _build_industry_monthly_returns(
    data: pl.DataFrame,
    industry_col: str,
    bp_min_n: int,
    excntry: str,
    industry_transform: pl.Expr | None = None,
) -> pl.DataFrame:
    """Build monthly industry portfolio returns.

    Description:
        Group `data` by `(industry_col, eom)` and compute EW / VW / VW-cap
        returns of `ret_exc_lead1m`. Optionally recode the industry column
        before grouping (e.g. extracting the first 2 GICS digits).
    Steps:
        1) Filter rows where `industry_col` is non-null; select required cols.
        2) Optionally apply `industry_transform`.
        3) Group by `(industry_col, eom)` and aggregate (n, ret_ew, ret_vw,
           ret_vw_cap).
        4) Attach uppercase `excntry`, advance `eom` by 1mo to month-end,
           and drop industry-month groups with fewer than `bp_min_n` stocks.
    Output:
        DataFrame with columns [industry_col, eom, n, ret_ew, ret_vw,
        ret_vw_cap, excntry].
    """
    ind_data = data.filter(pl.col(industry_col).is_not_null()).select(
        ["eom", industry_col, "ret_exc_lead1m", "me", "me_cap"]
    )
    if industry_transform is not None:
        ind_data = ind_data.with_columns(industry_transform)

    return (
        ind_data.group_by([industry_col, "eom"])
        .agg(
            [
                pl.len().alias("n"),
                (pl.col("ret_exc_lead1m").mean()).alias("ret_ew"),
                ((pl.col("ret_exc_lead1m") * pl.col("me")).sum() / pl.col("me").sum()).alias(
                    "ret_vw"
                ),
                (
                    (pl.col("ret_exc_lead1m") * pl.col("me_cap")).sum() / pl.col("me_cap").sum()
                ).alias("ret_vw_cap"),
            ]
        )
        .with_columns(
            pl.lit(excntry).str.to_uppercase().alias("excntry"),
            (pl.col("eom").dt.offset_by("1mo").dt.month_end()).alias("eom"),
        )
        .filter(pl.col("n") >= bp_min_n)
    )


def _build_hml(
    pf_df: pl.DataFrame,
    n_pfs: int,
    date_col: str,
    include_signal: bool,
) -> pl.DataFrame:
    """Build HML (top minus bottom pf) factor returns.

    Description:
        Join the top and bottom portfolios on
        ``["excntry", "characteristic", date_col]`` and take top-minus-bottom diffs
        for return columns (and optionally ``signal``). The inner join keeps only
        groups containing both extreme portfolios, and one portfolio has no top minus
        bottom, so it gives no rows.
    Output:
        DataFrame sorted by ``["excntry", "characteristic", date_col]``. Raises if a group
        has more than one row for an extreme portfolio.
    """
    keys = ["excntry", "characteristic", date_col]
    ret_cols = ["ret_ew", "ret_vw", "ret_vw_cap"]
    signal_cols = ["signal"] if include_signal else []
    extreme_pfs = pf_df.lazy().select(*keys, "pf", "n", *signal_cols, *ret_cols)
    diff = lambda c: (pl.col(c) - pl.col(f"{c}_bottom")).alias(c)  # noqa: E731

    return (
        extreme_pfs.filter(pl.col("pf") == n_pfs)
        .join(
            extreme_pfs.filter(pl.col("pf") == 1, pl.lit(n_pfs > 1)),
            on=keys,
            how="inner",
            suffix="_bottom",
            nulls_equal=True,
            validate="1:1",
        )
        .select(
            *keys,
            *[diff(c) for c in signal_cols],
            (pl.col("n") + pl.col("n_bottom")).alias("n_stocks"),
            pl.min_horizontal("n", "n_bottom").alias("n_stocks_min"),
            *[diff(c) for c in ret_cols],
        )
        .sort(keys)
        .collect()
    )


def load_themes(path: Path) -> pl.DataFrame:
    """Read one themes version.

    Description:
        ``path`` is a v0 folder (``cluster_labels.csv`` and ``factor_directions.csv``),
        a folder holding ``themes.csv``, or a themes file in the v1.0 format. In v0
        each theme is its only subtheme and ``direction`` is the v0 direction. From
        v1.0 on, ``direction`` is ``subtheme_sign * theme_sign * factor_sign``.
    Steps:
        1) Read the v0 files or the v1.0-format file.
        2) Check that no name is blank, that every direction is -1 or 1, that each characteristic appears
           once and that each subtheme belongs to one theme.
    Output:
        DataFrame with ``characteristic``, ``theme``, ``subtheme`` and ``direction``
        (Int32). Raises ``ValueError`` naming the rows that fail a check.
    """
    if (path / "cluster_labels.csv").exists():
        themes = (
            pl.read_csv(path / "cluster_labels.csv")
            .join(pl.read_csv(path / "factor_directions.csv"), on="characteristic", how="left")
            .select("characteristic", theme="cluster", subtheme="cluster", direction="direction")
        )
    else:
        file = path / "themes.csv" if path.is_dir() else path
        themes = pl.read_csv(file)
        signs = ["subtheme_sign", "theme_sign", "factor_sign"]
        missing = sorted({"characteristic", "theme", "subtheme", *signs} - set(themes.columns))
        if missing:
            raise ValueError(f"{file}: missing columns {missing}")
        themes = themes.select(
            "characteristic",
            "theme",
            "subtheme",
            direction=pl.col("subtheme_sign") * pl.col("theme_sign") * pl.col("factor_sign"),
        )

    names = ["characteristic", "theme", "subtheme"]
    blank = (
        themes.with_row_index("_row")
        .filter(
            pl.any_horizontal(pl.col(names).cast(pl.String).str.strip_chars().fill_null("") == "")
        )["_row"]
        .to_list()
    )
    if blank:
        raise ValueError(f"{path}: blank names in rows {[i + 2 for i in blank]}")

    bad_sign = themes.filter(~pl.col("direction").is_in([-1, 1]).fill_null(False))
    repeated = themes.filter(pl.col("characteristic").is_duplicated())
    split = themes.group_by("subtheme").agg(pl.col("theme").n_unique()).filter(pl.col("theme") > 1)
    errors = [
        f"{label}: {sorted(set(names))}"
        for label, names in [
            ("signs other than -1 and 1", bad_sign["characteristic"]),
            ("characteristics listed more than once", repeated["characteristic"]),
            ("subthemes under more than one theme", split["subtheme"]),
        ]
        if len(names)
    ]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return themes.with_columns(pl.col("direction").cast(pl.Int32))


def theme_versions(themes_dir: Path) -> dict[str, Path]:
    """Map each released themes version to its source.

    Description:
        The released versions are the current ``themes.csv``, named by its
        ``version`` column, and each folder in ``superseded_themes/``, named by
        the folder. A new version therefore needs no code change.
    Output:
        Dict from version name to a path that ``load_themes`` reads, with the
        current version first. Raises
        ``ValueError`` when a superseded folder has the current version's name.
    """
    current = themes_dir / "themes.csv"
    versions = {
        pl.read_csv(current, columns=["version"], schema_overrides={"version": pl.String})[
            "version"
        ][0]: current
    }
    for folder in sorted((themes_dir / "superseded_themes").iterdir()):
        if folder.is_dir():
            if folder.name in versions:
                raise ValueError(
                    f"superseded_themes/{folder.name} has the version name of themes.csv"
                )
            versions[folder.name] = folder
    return versions


def _sign_factors(factors: pl.DataFrame, themes: pl.DataFrame) -> pl.DataFrame:
    """Sign the factors of a themes version: HML into LMS, or the unsigned CMP.

    Description:
        Keep the factors of the characteristics in ``themes`` and multiply their
        return and signal columns (``ret_*`` and ``signal*``) by ``direction``, so
        each factor buys the side its theme favours. For HML factors, the caller
        checks that every characteristic has a factor (``_write_theme_versions`` in
        ``portfolio.py``).
    Steps:
        1) Join ``direction`` to ``factors`` by characteristic, in ``factors``' row order.
        2) Multiply the return and signal columns by ``direction``.
    Output:
        DataFrame with ``characteristic``, ``direction`` and the ``factors`` columns,
        in ``factors``' row order.
    """
    resign = [c for c in factors.columns if c.startswith(("ret_", "signal"))]
    return (
        themes.select("characteristic", "direction")
        .join(factors, on="characteristic", how="inner", maintain_order="right")
        .with_columns(pl.col(resign) * pl.col("direction"))
    )


def _theme_returns(
    lms: pl.DataFrame, themes: pl.DataFrame, date_col: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Average signed factors within subthemes, and subthemes within themes.

    Description:
        A subtheme's return is the mean return of its characteristics' factors in
        a country and period. A theme's return is the mean of its subtheme
        returns, so each subtheme counts equally however many characteristics it
        has. Null returns are skipped by the means but counted in ``n_factors``.
    Steps:
        1) Join each factor to its theme and subtheme, and average by country,
           subtheme and period.
        2) Average the subtheme returns by country, theme and period.
    Output:
        ``(subthemes, themes)``: returns by ``excntry``, ``theme``, ``subtheme``
        and ``date_col`` with ``n_factors``, and by ``excntry``, ``theme`` and
        ``date_col`` with ``n_subthemes`` and ``n_factors``.
    """
    rets = ["ret_ew", "ret_vw", "ret_vw_cap"]
    subthemes = (
        lms.join(
            themes.select("characteristic", "theme", "subtheme"),
            on="characteristic",
            maintain_order="left",
        )
        .group_by("excntry", "theme", "subtheme", date_col)
        .agg(pl.len().alias("n_factors"), pl.col(rets).mean())
        .sort("excntry", "theme", "subtheme", date_col)
    )
    theme_returns = (
        subthemes.group_by("excntry", "theme", date_col)
        .agg(pl.len().alias("n_subthemes"), pl.col("n_factors").sum(), pl.col(rets).mean())
        .sort("excntry", "theme", date_col)
    )
    return subthemes, theme_returns


def _period_tasks(periods: pl.Series) -> tuple[pl.Series, np.ndarray, np.ndarray]:
    """Split a sorted period column into runs of periods for the threads of a kernel.

    Description:
        Each thread gets periods with a similar row count, since the number of stocks in
        a period varies widely.
    Output:
        The distinct periods; each period's first row, then the row count; and each
        task's first period, then the period count.
    """
    runs = periods.rle().struct.unnest()
    period_starts = np.concatenate(([0], np.cumsum(runs["len"].to_numpy(), dtype=np.int64)))
    task_starts = np.unique(
        np.searchsorted(period_starts, np.linspace(0, periods.len(), get_num_threads() + 1))
    )
    return runs["value"].alias(periods.name), period_starts, task_starts.astype(np.int64)


# Values per row in ``_sum_rows_kernel``. A fixed count lets the compiler vectorize the
# innermost loop.
_SUM_VALUES = 16


@njit(parallel=True, cache=True, error_model="numpy")
def _sum_rows_kernel(
    task_starts: np.ndarray,
    period_starts: np.ndarray,
    stock_months: np.ndarray,
    values: np.ndarray,
    pf_by_row: np.ndarray,
    n_chars: int,
    n_bins: int,
    out: np.ndarray,
) -> None:
    """Add each row's values to the totals of its period, characteristic and portfolio.

    Description:
        Threads take runs of periods, and rows within a period are added in the given
        order, so the sums are the same for any number of threads. Bin 0 of each
        characteristic collects its unassigned stocks, which spares the loop a branch.
    Output:
        Fills ``out``, flattened by period, characteristic, bin and value.
    """
    per_period = n_chars * n_bins * _SUM_VALUES
    for task in prange(task_starts.size - 1):
        for period in range(task_starts[task], task_starts[task + 1]):
            totals = np.zeros(per_period)
            for row in range(period_starts[period], period_starts[period + 1]):
                pf_row = stock_months[row] * n_chars
                value_row = row * _SUM_VALUES
                for char in range(n_chars):
                    # int(): with the uint8 portfolio the index stays uint8 and overflows
                    # past 255 when the kernel runs as plain Python (NUMBA_DISABLE_JIT).
                    at = (char * n_bins + int(pf_by_row[pf_row + char])) * _SUM_VALUES
                    for k in range(_SUM_VALUES):
                        totals[at + k] += values[value_row + k]
            out[period * per_period : (period + 1) * per_period] = totals


def _sum_by_portfolio(
    rows: pl.DataFrame,
    period: str,
    value_cols: list[str],
    pf_by_row: np.ndarray,
    n_pfs: int,
) -> tuple[pl.Series, np.ndarray]:
    """Sum row values by period, characteristic and portfolio, for all characteristics at once.

    Description:
        Every characteristic sums the same values and differs only in which portfolio
        holds each stock-month, so one pass over ``rows`` does the work of a filter and
        group-by per characteristic. NaN stays in its own portfolio's sum.
    Steps:
        1) Split the periods among the threads. ``rows`` must be sorted by ``period``,
           hold the stock-month number ``sm``, and have no nulls in ``value_cols``.
        2) Pad to ``_SUM_VALUES`` columns, run the kernel and drop the unassigned bin.
    Output:
        The periods, and an array indexed by ``(period, characteristic, pf - 1, value)``
        with values in the order of ``value_cols``.
    """
    if len(value_cols) > _SUM_VALUES:
        raise ValueError(f"{len(value_cols)} value columns, at most {_SUM_VALUES} fit")
    periods, period_starts, task_starts = _period_tasks(rows[period])
    padding = [pl.lit(0.0).alias(f"_pad_{i}") for i in range(_SUM_VALUES - len(value_cols))]
    n_chars = pf_by_row.shape[1]
    out = np.zeros(periods.len() * n_chars * (n_pfs + 1) * _SUM_VALUES)
    _sum_rows_kernel(
        task_starts,
        period_starts,
        rows["sm"].to_numpy().astype(np.int64),
        rows.select(*value_cols, *padding).to_numpy(order="c").ravel(),
        pf_by_row.ravel(),
        n_chars,
        n_pfs + 1,
        out,
    )
    totals = out.reshape(periods.len(), n_chars, n_pfs + 1, _SUM_VALUES)
    return periods, totals[:, :, 1:, : len(value_cols)]


def _month_totals(
    data: pl.DataFrame, pf_by_row: np.ndarray, n_pfs: int
) -> tuple[pl.Series, np.ndarray]:
    """Sum each month's portfolios for all characteristics.

    Description:
        These totals give the monthly returns, and their stock counts and market caps
        are the denominators of the following month's daily returns.
    Output:
        The months, and an array indexed by ``(month, characteristic, pf - 1, value)``
        with values ``n``, return, return times ``me``, return times ``me_cap``, ``me``
        and ``me_cap``.
    """
    value_cols = ["n", "ret", "ret_me", "ret_me_cap", "me", "me_cap"]
    return _sum_by_portfolio(
        data.select(
            "sm",
            "eom",
            pl.lit(1.0).alias("n"),
            pl.col("ret_exc_lead1m").alias("ret"),
            (pl.col("ret_exc_lead1m") * pl.col("me")).alias("ret_me"),
            (pl.col("ret_exc_lead1m") * pl.col("me_cap")).alias("ret_me_cap"),
            "me",
            "me_cap",
        ),
        "eom",
        value_cols,
        pf_by_row,
        n_pfs,
    )


@njit(parallel=True, cache=True, error_model="numpy")
def _portfolio_rows_kernel(
    numerators: np.ndarray,
    denominators: np.ndarray,
    formation: np.ndarray,
    char_order: np.ndarray,
    n_tasks: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pick the portfolios with stocks and divide their sums, in parallel over characteristics.

    Description:
        ``numerators`` is indexed by ``(period, characteristic, pf - 1, value)`` with the
        count and the three sums; ``denominators`` by ``(month, characteristic, pf - 1,
        value)``, and ``formation`` gives each period's month. Rows come out by
        characteristic in ``char_order``, then portfolio, then period. Each of ``n_tasks``
        threads takes a block of adjacent characteristics and walks the periods in order,
        so it reads neighbouring memory; each cell's rows go to that cell's own place in the
        output, so the rows are the same for any number of threads.
    Steps:
        1) Count each characteristic's and portfolio's periods with a positive count.
        2) Give each cell its first row, in ``char_order`` and portfolio order.
        3) Write each period's indexes, count and the three sums divided by the
           denominators at its cell's next row.
    Output:
        Per row: period, characteristic and ``pf - 1`` indexes, the count, and an array of
        the three returns indexed by ``(return, row)``.
    """
    n_periods, n_chars, n_pfs = numerators.shape[0], numerators.shape[1], numerators.shape[2]
    block = -(-n_chars // n_tasks)
    counts = np.zeros((n_chars, n_pfs), dtype=np.int64)
    for task in prange(n_tasks):
        for period in range(n_periods):
            for char in range(task * block, min(n_chars, (task + 1) * block)):
                for pf in range(n_pfs):
                    if numerators[period, char, pf, 0] > 0:
                        counts[char, pf] += 1
    next_row = np.empty((n_chars, n_pfs), dtype=np.int64)
    n_rows = 0
    for rank in range(n_chars):
        for pf in range(n_pfs):
            next_row[char_order[rank], pf] = n_rows
            n_rows += counts[char_order[rank], pf]
    period_i = np.empty(n_rows, dtype=np.int64)
    char_i = np.empty(n_rows, dtype=np.int64)
    pf_i = np.empty(n_rows, dtype=np.int64)
    n = np.empty(n_rows, dtype=np.uint32)
    returns = np.empty((3, n_rows))
    for task in prange(n_tasks):
        for period in range(n_periods):
            month = formation[period]
            for char in range(task * block, min(n_chars, (task + 1) * block)):
                for pf in range(n_pfs):
                    n_stocks = numerators[period, char, pf, 0]
                    if n_stocks > 0:
                        at = next_row[char, pf]
                        period_i[at] = period
                        char_i[at] = char
                        pf_i[at] = pf
                        n[at] = np.uint32(n_stocks)
                        for k in range(3):
                            returns[k, at] = (
                                numerators[period, char, pf, k + 1]
                                / denominators[month, char, pf, k]
                            )
                        next_row[char, pf] = at + 1
    return period_i, char_i, pf_i, n, returns


def _portfolio_rows(
    periods: pl.Series,
    numerators: np.ndarray,
    denominators: np.ndarray,
    formation: np.ndarray,
    chars: list[str],
    signals: np.ndarray | None = None,
) -> pl.DataFrame:
    """Turn portfolio sums into returns, one row per period, characteristic and portfolio.

    Description:
        ``numerators`` holds the count and the EW, VW and VW-cap sums by period,
        characteristic and portfolio; ``denominators`` holds each month's stock count,
        ``me`` and ``me_cap`` in the same layout, and ``formation`` gives the month that
        weights each period. A portfolio with a count of zero has no row. Rows are sorted
        by characteristic name, portfolio and period, so stacking countries in sorted
        order needs no sort. The division is raw rather than ``safe_div``, since a zero
        denominator gives NaN or infinity in the published series.
    Output:
        DataFrame with columns ``[pf, <period>, characteristic, n, ret_ew, ret_vw,
        ret_vw_cap]``, and ``signal`` from ``signals`` (indexed like the sums) when given.
    """
    # The kernel does not check bounds, so check its indexes here.
    if numerators.shape[1:3] != denominators.shape[1:3] or len(formation) != len(numerators):
        raise ValueError("numerators, denominators and formation do not line up")
    if len(formation) and not 0 <= formation.min() <= formation.max() < len(denominators):
        raise ValueError("formation holds a month outside denominators")
    char_order = np.argsort(np.array(chars), kind="stable")
    period_i, char_i, pf_i, n, returns = _portfolio_rows_kernel(
        numerators, denominators, formation, char_order, get_num_threads()
    )
    rows = pl.DataFrame(
        {
            "pf": pf_i + 1.0,
            periods.name: periods.gather(period_i),
            "characteristic": pl.Series(chars).gather(char_i),
            "n": n,
            "ret_ew": returns[0],
            "ret_vw": returns[1],
            "ret_vw_cap": returns[2],
        }
    )
    if signals is not None:
        rows = rows.with_columns(pl.Series("signal", signals[period_i, char_i, pf_i]))
    return rows


def _pf_returns(
    months: pl.Series, month_totals: np.ndarray, medians: np.ndarray, chars: list[str]
) -> pl.DataFrame:
    """Build the monthly portfolio returns of all characteristics.

    Output:
        DataFrame with columns ``[pf, eom, characteristic, n, signal, ret_ew, ret_vw,
        ret_vw_cap]``, with ``eom`` moved to the return month.
    """
    return (
        _portfolio_rows(
            months,
            month_totals[:, :, :, :4],
            month_totals[:, :, :, [0, 4, 5]],
            np.arange(months.len()),
            chars,
            signals=medians,
        )
        .with_columns(pl.col("eom").dt.offset_by("1mo").dt.month_end().alias("eom"))
        .select("pf", "eom", "characteristic", "n", "signal", "ret_ew", "ret_vw", "ret_vw_cap")
    )


# Size groups of the characteristics-managed portfolios: the first slot of each grouping in
# ``_rank_rows_kernel`` and its labels. Every stock is in one group per grouping.
_CMP_GROUPS = {
    1: (0, ["all"]),
    2: (1, ["big", "small"]),
    5: (3, ["mega", "large", "small", "micro", "nano"]),
}


@njit(cache=True, error_model="numpy")
def _sorted_median(vals: np.ndarray, order: np.ndarray, start: int, stop: int) -> float:
    """Median of ``vals[order[start:stop]]``, which is sorted, using the arithmetic of Polars."""
    middle = start + (stop - start) // 2
    if (stop - start) % 2 == 1:
        return vals[order[middle]]
    low = vals[order[middle - 1]]
    high = vals[order[middle]]
    return low if low == high else 0.5 * (high - low) + low


@njit(parallel=True, cache=True, error_model="numpy")
def _rank_rows_kernel(
    task_starts: np.ndarray,
    month_starts: np.ndarray,
    values: np.ndarray,
    bp_stock: np.ndarray,
    size_code: np.ndarray,
    ret: np.ndarray,
    n_chars: int,
    n_pfs: int,
    bp_min_n: int,
    min_std: float,
    pf_by_row: np.ndarray,
    medians: np.ndarray,
    cmp_totals: np.ndarray,
) -> None:
    """Sort each characteristic within each month and read the results off the sorted order.

    Description:
        Threads take runs of months. Each characteristic's stocks are walked from the
        lowest value to the highest, one group of tied values at a time, which gives:

        Portfolios: a stock's ECDF value is the share of the month's breakpoint stocks
        at or below its value. Stocks at the month's lowest ECDF value get 1e-8, so they
        are in portfolio 1. A month with under ``bp_min_n`` breakpoint stocks has none.

        Medians: a portfolio's stocks sit next to each other in the sorted order.

        Characteristics-managed portfolios: within a size group, tied stocks share their
        average rank. The centered rank is the whole number ``2 * rank - (n + 1)``, which
        is ``rank / (n + 1) - 0.5`` times ``2 * (n + 1)``. That factor cancels in the ratios
        of ``_cmp_returns``, and whole numbers add without rounding error. A group needs
        two stocks and a sample standard deviation above ``min_std``, or it would rank
        rounding noise. It is built up over the sorted values, so it doesn't depend on row
        order. Infinite values count as varying.
    Output:
        Fills ``pf_by_row``, flattened by row and characteristic; ``medians``, indexed by
        ``(month, characteristic, pf - 1)``; and ``cmp_totals``, indexed by ``(month,
        characteristic, group, value)``, with values stock count, sum of return times
        centered rank, sum of characteristic times centered rank, and sum of absolute
        centered ranks. Groups are all, big, small, then the five of ``size_grp``.
    """
    two_groups = np.array([1, 1, 2, 2, 2])
    for task in prange(task_starts.size - 1):
        first_month, stop_month = task_starts[task], task_starts[task + 1]
        most_rows = np.diff(month_starts[first_month : stop_month + 1]).max()
        vals = np.empty(most_rows)
        rows = np.empty(most_rows, dtype=np.int64)
        group_n = np.zeros(8, dtype=np.int64)
        group_seen = np.zeros(8, dtype=np.int64)
        tie_n = np.zeros(8, dtype=np.int64)
        group_mean = np.zeros(8)
        group_ss = np.zeros(8)
        sums = np.zeros((8, 3))
        for month in range(first_month, stop_month):
            for char in range(n_chars):
                n = 0
                n_bp = 0
                group_n[:] = 0
                for row in range(month_starts[month], month_starts[month + 1]):
                    value = values[row * n_chars + char]
                    if value == value:
                        vals[n] = value
                        rows[n] = row
                        n += 1
                        n_bp += bp_stock[row]
                        size = size_code[row]
                        group_n[0] += 1
                        group_n[two_groups[size]] += 1
                        group_n[3 + size] += 1
                if n == 0:
                    continue
                order = np.argsort(vals[:n])
                seen_bp = 0
                lowest_bp = -1
                pf = 0
                pf_start = 0
                group_seen[:] = 0
                group_mean[:] = 0.0
                group_ss[:] = 0.0
                sums[:] = 0.0
                tie = 0
                while tie < n:
                    value = vals[order[tie]]
                    tie_stop = tie + 1
                    while tie_stop < n and vals[order[tie_stop]] == value:
                        tie_stop += 1
                    tie_n[:] = 0
                    for i in range(tie, tie_stop):
                        row = rows[order[i]]
                        seen_bp += bp_stock[row]
                        size = size_code[row]
                        tie_n[0] += 1
                        tie_n[two_groups[size]] += 1
                        tie_n[3 + size] += 1
                    tie_pf = 0
                    if n_bp >= bp_min_n:
                        if lowest_bp < 0:
                            lowest_bp = seen_bp
                        cdf = 0.00000001 if seen_bp == lowest_bp else seen_bp / n_bp
                        tie_pf = int(min(max(np.ceil(cdf * n_pfs), 1.0), n_pfs))
                        if tie_pf != pf:
                            if pf > 0:
                                medians[month, char, pf - 1] = _sorted_median(
                                    vals, order, pf_start, tie
                                )
                            pf = tie_pf
                            pf_start = tie
                    for i in range(tie, tie_stop):
                        row = rows[order[i]]
                        size = size_code[row]
                        pf_by_row[row * n_chars + char] = tie_pf
                        for group in (0, two_groups[size], 3 + size):
                            centered = 2 * group_seen[group] + tie_n[group] - group_n[group]
                            sums[group, 0] += ret[row] * centered
                            sums[group, 1] += value * centered
                            sums[group, 2] += abs(centered)
                    for group in range(8):
                        if tie_n[group] > 0:
                            group_seen[group] += tie_n[group]
                            delta = value - group_mean[group]
                            group_mean[group] += delta * (tie_n[group] / group_seen[group])
                            group_ss[group] += tie_n[group] * delta * (value - group_mean[group])
                    tie = tie_stop
                if pf > 0:
                    medians[month, char, pf - 1] = _sorted_median(vals, order, pf_start, n)
                for group in range(8):
                    if group_n[group] < 2:
                        continue
                    # An infinite value makes this NaN, which isn't <= min_std, so the group stays.
                    if not np.sqrt(group_ss[group] / (group_n[group] - 1)) <= min_std:
                        cmp_totals[month, char, group, 0] = group_n[group]
                        cmp_totals[month, char, group, 1:] = sums[group]


def _rank_by_month(
    data: pl.DataFrame, chars: list[str], n_pfs: int, bp_min_n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Form the portfolios, their medians and the CMP sums of all characteristics.

    Description:
        Portfolio assignment, medians and CMP ranks all follow from one sort of a
        characteristic within a month, so they are computed together in ``_rank_rows_kernel``.
        ``data`` must be sorted by ``eom``.
    Output:
        ``pf_by_row``, indexed by ``(row, characteristic)`` with 0 for no portfolio;
        ``medians``, indexed by ``(month, characteristic, pf - 1)``; and ``cmp_totals``,
        laid out as in ``_rank_rows_kernel``.
    """
    if n_pfs > np.iinfo(np.uint8).max:
        raise ValueError(f"{n_pfs} portfolios, at most {np.iinfo(np.uint8).max} fit")
    months, month_starts, task_starts = _period_tasks(data["eom"])
    size_codes = {label: code for code, label in enumerate(_CMP_GROUPS[5][1])}
    n_chars = len(chars)
    pf_by_row = np.zeros(data.height * n_chars, dtype=np.uint8)
    medians = np.full((months.len(), n_chars, n_pfs), np.nan)
    cmp_totals = np.zeros((months.len(), n_chars, 8, 4))
    _rank_rows_kernel(
        task_starts,
        month_starts,
        data.select(pl.col(chars).cast(pl.Float64)).to_numpy(order="c").ravel(),
        # Int64, not UInt8: as plain Python (NUMBA_DISABLE_JIT) NumPy keeps uint8
        # arithmetic in uint8, so a count of breakpoint stocks would wrap past 255.
        data["bp_stock"].fill_null(False).cast(pl.Int64).to_numpy(),
        data["size_grp"].replace_strict(size_codes, return_dtype=pl.UInt8).to_numpy(),
        data["ret_exc_lead1m"].to_numpy(),
        n_chars,
        n_pfs,
        bp_min_n,
        CMP_MIN_STD,
        pf_by_row,
        medians,
        cmp_totals,
    )
    return pf_by_row.reshape(data.height, n_chars), medians, cmp_totals


def _stock_days(data: pl.DataFrame, daily: pl.DataFrame, ret_cols: list[str]) -> pl.DataFrame:
    """Join daily returns to their formation month and prepare the values to sum.

    Steps:
        1) Keep daily rows with at least one non-null return column.
        2) Join to the stock-months of the preceding month, which carry the number ``sm``.
        3) Sort by ``(date, sm)``, so sums add up in the same order on every run.
        4) Per return column ``c``, compute the non-null flag ``n_{c}`` and the values
           ``c``, ``vw_{c}`` = ``c * me`` and ``cap_{c}`` = ``c * me_cap``, with nulls as
           0 so they add nothing to the sums.
    Output:
        DataFrame with ``sm``, ``date`` and the four columns per return column.
    """
    return (
        daily.lazy()
        .filter(pl.any_horizontal(pl.col(ret_cols).is_not_null()))
        .join(
            data.lazy().select("id", "eom", "sm", "me", "me_cap"),
            left_on=["id", "eom_lag1"],
            right_on=["id", "eom"],
            how="inner",
        )
        .sort("date", "sm")
        .select(
            "sm",
            "date",
            *[
                expr
                for c in ret_cols
                for expr in (
                    pl.col(c).is_not_null().cast(pl.Float64).alias(f"n_{c}"),
                    pl.col(c).fill_null(0.0),
                    (pl.col(c) * pl.col("me")).fill_null(0.0).alias(f"vw_{c}"),
                    (pl.col(c) * pl.col("me_cap")).fill_null(0.0).alias(f"cap_{c}"),
                )
            ],
        )
        .collect()
    )


def _pf_daily_returns(
    stock_days: pl.DataFrame,
    pf_by_row: np.ndarray,
    months: pl.Series,
    month_totals: np.ndarray,
    chars: list[str],
    ret_cols: list[str],
    n_pfs: int,
) -> dict[str, pl.DataFrame]:
    """Build the daily portfolio returns of all characteristics, per return column.

    Description:
        Apply each stock's formation-month EW/VW/VW-cap weight within its portfolio to
        the following month's daily returns. Weights are not renormalised when a stock
        has no return on a date. A date where a return column has no values has no row
        for that column.
    Output:
        One DataFrame per return column, with the columns of ``_portfolio_rows``.
    """
    dates, day_totals = _sum_by_portfolio(
        stock_days,
        "date",
        [f"{prefix}{c}" for c in ret_cols for prefix in ("n_", "", "vw_", "cap_")],
        pf_by_row,
        n_pfs,
    )
    formation_month = np.searchsorted(
        months.to_numpy(), dates.dt.month_start().dt.offset_by("-1d").to_numpy()
    )
    denominators = month_totals[:, :, :, [0, 4, 5]]
    return {
        c: _portfolio_rows(
            dates, day_totals[:, :, :, 4 * i : 4 * i + 4], denominators, formation_month, chars
        )
        for i, c in enumerate(ret_cols)
    }


def _cmp_returns(
    months: pl.Series, cmp_totals: np.ndarray, chars: list[str], n_groups: int, excntry: str
) -> pl.DataFrame:
    """Build a country's characteristics-managed portfolios for one size grouping.

    Description:
        Scale the return and characteristic sums of ``_rank_by_month`` by half the sum of
        absolute centered ranks, so each side's weights sum to one. The division is raw
        rather than ``safe_div``, since a group of infinite values gives NaN in the
        published series.
    Output:
        DataFrame with columns ``[characteristic, size_grp, eom, n_stocks, ret_weighted,
        signal_weighted, excntry]``, with ``eom`` moved to the return month.
    """
    first_slot, labels = _CMP_GROUPS[n_groups]
    totals = cmp_totals[:, :, first_slot : first_slot + len(labels)]
    month_i, char_i, group_i = np.nonzero(totals[:, :, :, 0] > 0)
    sums = totals[month_i, char_i, group_i]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_weighted = sums[:, 1] / (sums[:, 3] / 2)
        signal_weighted = sums[:, 2] / (sums[:, 3] / 2)
    return pl.DataFrame(
        {
            "characteristic": pl.Series(chars).gather(char_i),
            "size_grp": pl.Series(labels).gather(group_i),
            "eom": months.gather(month_i),
            "n_stocks": sums[:, 0].astype(np.uint32),
            "ret_weighted": ret_weighted,
            "signal_weighted": signal_weighted,
        }
    ).with_columns(
        pl.col("eom").dt.offset_by("1mo").dt.month_end().alias("eom"),
        pl.lit(excntry.upper()).alias("excntry"),
    )


# main portfolios function to create the portfolios
def portfolios(
    paths: DataPaths,
    excntry,
    chars,
    pfs,  # Number of portfolios
    bps,  # What should breakpoints be based on? Non-Microcap stocks ("non_mc") or NYSE stocks "nyse"
    bp_min_n,  # Minimum number of stocks used for breakpoints
    nyse_size_cutoffs,  # Data frame with NYSE size breakpoints
    source=None,  # Use data from "CRSP", "Compustat" or both: ["CRSP", "COMPUSTAT"]. Default: both.
    wins_ret=True,  # Should Compustat returns be winsorized at the 0.1% and 99.9% of CRSP returns?
    cmp_key=False,  # Create characteristics managed size portfolios?
    daily_pf=False,  # Should daily return be estimated
    ind_pf=True,  # Should industry portfolio returns be estimated
    ret_cutoffs=None,  # Data frame for monthly winsorization. Neccesary when wins_ret=T
    ret_cutoffs_daily=None,  # Data frame for daily winsorization. Neccesary when wins_ret=T and daily_pf=T
    daily_oi_cols: list[str]
    | None = None,  # Extra daily return columns aggregated alongside ret_exc (not winsorized), at most 3
):
    if source is None:
        source = ["CRSP", "COMPUSTAT"]
    daily_ret_cols = ["ret_exc", *(daily_oi_cols or [])]
    # Each daily return column sums four values.
    if daily_pf and 4 * len(daily_ret_cols) > _SUM_VALUES:
        raise ValueError(
            f"{len(daily_ret_cols)} daily return columns, at most {_SUM_VALUES // 4} fit"
        )
    # characerteristics data
    file_path = paths.processed_dir / "characteristics" / f"{excntry}.parquet"

    # Select the required columns
    columns = (
        [
            "id",
            "eom",
            "source_crsp",
            "comp_exchg",
            "crsp_nyse",
            "size_grp",
            "ret_exc",
            "ret_exc_lead1m",
            "me",
            "gics",
            "ff49",
        ]
        + chars
        + ["excntry"]
    )

    # Build the full preprocessing chain as a single lazy pipeline. This lets
    # polars push predicate/null filters into the parquet reader (skipping row
    # groups on real production files) and fuse the ~15 intermediate steps into
    # one pass instead of allocating ~15 intermediate DataFrames.
    cast_exclude = {
        "id",
        "eom",
        "source_crsp",
        "size_grp",
        "excntry",
        "crsp_nyse",
    }
    cast_cols = [c for c in columns if c not in cast_exclude]

    if bps == "nyse":
        bp_stock_expr = (
            ((pl.col("crsp_nyse") == 1) & pl.col("comp_exchg").is_null())
            | ((pl.col("comp_exchg") == 11) & (pl.col("crsp_nyse") != 1))
        ).alias("bp_stock")
    else:  # "non_mc"
        bp_stock_expr = pl.col("size_grp").is_in(["mega", "large", "small"]).alias("bp_stock")

    data_lazy = (
        pl.scan_parquet(file_path)
        .select(columns)
        .join(nyse_size_cutoffs.lazy().select(["eom", "nyse_p80"]), on="eom", how="left")
        .with_columns(pl.min_horizontal(pl.col("me"), pl.col("nyse_p80")).alias("me_cap"))
        .drop("nyse_p80")
        .with_columns([pl.col(c).cast(pl.Float64) for c in cast_cols])
        # NaN counts as missing: Polars ranks and sorts it above every number,
        # so it would land in the top portfolio.
        .with_columns(pl.col(chars).fill_nan(None))
        .filter(
            (pl.col("size_grp").is_not_null())
            & (pl.col("me").is_not_null())
            & (pl.col("ret_exc_lead1m").is_not_null())
        )
        .with_columns(bp_stock_expr)
    )

    # Conditional source screen
    if len(source) == 1:
        if source[0] == "CRSP":
            data_lazy = data_lazy.filter(pl.col("source_crsp") == 1)
        elif source[0] == "COMPUSTAT":
            data_lazy = data_lazy.filter(pl.col("source_crsp") == 0)

    # Daily returns as a lazy chain (scan_parquet + winsorization).
    daily_file_path = (
        paths.processed_dir / "return_data" / "daily_rets_by_country" / f"{excntry}.parquet"
    )
    if daily_pf:
        daily_lazy = (
            pl.scan_parquet(daily_file_path)
            .select(["id", "date", *daily_ret_cols])
            .with_columns((pl.col("date").dt.month_start().dt.offset_by("-1d")).alias("eom_lag1"))
            .with_columns(pl.col(daily_ret_cols).cast(pl.Float64))
        )
    else:
        daily_lazy = None

    # Monthly winsorization: clip Compustat ret_exc_lead1m to CRSP quantiles.
    if wins_ret:
        data_lazy = (
            data_lazy.join(
                ret_cutoffs.lazy()
                .select(["eom_lag1", "ret_exc_0_1", "ret_exc_99_9"])
                .rename({"eom_lag1": "eom", "ret_exc_0_1": "p001", "ret_exc_99_9": "p999"}),
                on="eom",
                how="left",
            )
            .with_columns(
                pl.when((pl.col("source_crsp") == 0) & (pl.col("ret_exc_lead1m") > pl.col("p999")))
                .then(pl.col("p999"))
                .when((pl.col("source_crsp") == 0) & (pl.col("ret_exc_lead1m") < pl.col("p001")))
                .then(pl.col("p001"))
                .otherwise(pl.col("ret_exc_lead1m"))
                .alias("ret_exc_lead1m")
            )
            .drop(["source_crsp", "p001", "p999"])
        )

        # Daily winsorization (only for standard ret_exc; O/I component
        # returns are not excess returns and use different distributions).
        if daily_pf:
            daily_lazy = (
                daily_lazy.with_columns(pl.col("date").dt.month_end().alias("eom"))
                .join(
                    ret_cutoffs_daily.lazy()
                    .select(["eom", "ret_exc_0_1", "ret_exc_99_9"])
                    .rename({"ret_exc_0_1": "p001", "ret_exc_99_9": "p999"}),
                    on="eom",
                    how="left",
                )
                .with_columns(
                    pl.when((pl.col("id") > 99999) & (pl.col("ret_exc") > pl.col("p999")))
                    .then(pl.col("p999"))
                    .when((pl.col("id") > 99999) & (pl.col("ret_exc") < pl.col("p001")))
                    .then(pl.col("p001"))
                    .otherwise(pl.col("ret_exc"))
                    .alias("ret_exc")
                )
                .drop(["p001", "p999", "eom"])
            )

    # Collect the lazy chain once — the single fused read + preprocess pass. Stock-months are
    # numbered in (month, id) order: the kernels read each month's rows side by side, and the
    # numbering does not depend on the scan's row order, so sums add up the same way every run.
    data = data_lazy.collect().sort("eom", "id").with_row_index("sm")

    # Collect daily lazy frame if present (needed for industry returns and per-char daily).
    daily = daily_lazy.collect() if daily_lazy is not None else None

    if ind_pf:
        ind_gics = _build_industry_monthly_returns(
            data,
            "gics",
            bp_min_n,
            excntry,
            industry_transform=(
                pl.col("gics").cast(pl.Utf8).str.slice(0, 2).cast(pl.Int64).alias("gics")
            ),
        )

        # Estimate industry portfolios by Fama-French portfolios for US data
        if excntry.lower() == "usa":
            ind_ff49 = _build_industry_monthly_returns(data, "ff49", bp_min_n, excntry)

        if daily_pf:
            ind_gics_daily = _build_industry_daily_returns(
                data,
                daily,
                "gics",
                bp_min_n,
                excntry,
                industry_transform=pl.col("gics")
                .cast(pl.Utf8)
                .str.slice(0, 2)
                .cast(pl.Int64)
                .alias("gics"),
            )

            if excntry.lower() == "usa":
                ind_ff49_daily = _build_industry_daily_returns(
                    data,
                    daily,
                    "ff49",
                    bp_min_n,
                    excntry,
                )

    # One sort per month and characteristic forms the portfolios of all characteristics. Their
    # monthly and daily returns then come from one pass over the rows.
    pf_by_row, medians, cmp_totals = _rank_by_month(data, chars, pfs, bp_min_n)
    data = data.drop(chars)
    output = {}
    months, month_totals = _month_totals(data, pf_by_row, pfs)
    pf_returns = _pf_returns(months, month_totals, medians, chars)
    if pf_returns.height > 0:
        output["pf_returns"] = pf_returns
    if daily_pf:
        # One long frame per return column: ret_exc -> "pf_daily", each
        # O/I column c -> "pf_daily_{c}". Empty legs are left out.
        stock_days = _stock_days(data, daily, daily_ret_cols)
        del data, daily
        legs = _pf_daily_returns(
            stock_days, pf_by_row, months, month_totals, chars, daily_ret_cols, pfs
        )
        for c, leg in legs.items():
            if leg.height > 0:
                output["pf_daily" if c == "ret_exc" else f"pf_daily_{c}"] = leg
        del stock_days

    # Handle industry portfolio returns if ind_pf is true
    if ind_pf:
        output["gics_returns"] = ind_gics
        if excntry.lower() == "usa":
            output["ff49_returns"] = ind_ff49
        if daily_pf:
            output["gics_daily"] = ind_gics_daily
            if excntry.lower() == "usa":
                output["ff49_daily"] = ind_ff49_daily

    # Add excntry to pf_returns and pf_daily
    for key in [k for k in output if k == "pf_returns" or k.startswith("pf_daily")]:
        output[key] = output[key].with_columns(pl.lit(excntry).str.to_uppercase().alias("excntry"))

    if cmp_key:
        for n_groups in CMP_SIZE_GROUPS:
            output[f"cmp_{n_groups}"] = _cmp_returns(months, cmp_totals, chars, n_groups, excntry)

    return output


def regional_data(
    data: pl.DataFrame,
    mkt: pl.DataFrame,
    date_col: str,
    char_col: str,
    countries: pl.Series,
    weighting: str,
    countries_min: int,
    periods_min: int,
    stocks_min: int,
) -> pl.DataFrame:
    """Aggregate per-country factor returns up to a region.

    Description:
        Combine factor returns from each country in ``countries`` into a
        single regional series per (characteristic, date). Country weights
        come from ``weighting`` ∈ ``{"market_cap", "stocks", "ew"}``. Sparse
        rows are dropped at two stages: cohorts with fewer than
        ``countries_min`` countries, then characteristics with fewer than
        ``periods_min`` total dates.
    Steps:
        1) Build per-(country, date) weights from ``mkt``.
        2) Restrict ``data`` to in-scope countries with enough stocks.
        3) Join weights; drop rows where the country has no market return.
        4) Aggregate to one row per (char, date).
        5) Apply sparsity filters.
        6) Sort.
    Output:
        DataFrame with columns ``[char_col, date_col, n_countries, direction,
        ret_ew, ret_vw, ret_vw_cap, mkt_vw_exc]``, sorted by
        ``(char_col, date_col)``.
    """
    # 1) Per-country weights — one row per (excntry, date).
    country_weight_expr = (
        pl.when(weighting == "market_cap")
        .then(pl.col("me_lag1"))
        .when(weighting == "stocks")
        .then(pl.col("stocks").cast(pl.Float64))
        .when(weighting == "ew")
        .then(pl.lit(1.0))
        .alias("country_weight")
    )
    country_weights = mkt.select("excntry", date_col, "mkt_vw_exc", country_weight_expr)

    # 2) Restrict input to in-scope countries with enough stocks.
    in_scope = data.filter(
        pl.col("excntry").is_in(countries) & (pl.col("n_stocks_min") >= stocks_min)
    )

    # 3) Attach country weights; drop rows missing market data for that date.
    joined = in_scope.join(country_weights, on=["excntry", date_col], how="left").filter(
        pl.col("mkt_vw_exc").is_not_null()
    )

    # 4) Aggregate to one row per (char, date) — country-weighted means
    #    plus the count of contributing countries and the (constant) direction.
    aggregated = joined.group_by(char_col, date_col).agg(
        pl.len().alias("n_countries"),
        pl.col("direction").first(),
        *(
            ((pl.col(c) * pl.col("country_weight")).sum() / pl.col("country_weight").sum()).alias(c)
            for c in ("ret_ew", "ret_vw", "ret_vw_cap", "mkt_vw_exc")
        ),
    )

    # 5) Sparsity filters: drop cohorts with too few countries, then chars
    #    with too few surviving dates.
    dense = aggregated.filter(pl.col("n_countries") >= countries_min).filter(
        pl.len().over(char_col) >= periods_min
    )

    # 6) Deterministic ordering.
    return dense.sort(char_col, date_col)


def _build_regional_loop(
    data: pl.DataFrame,
    mkt: pl.DataFrame,
    regions: pl.DataFrame,
    date_col: str,
    char_col: str,
    output_cols: list[str],
    weighting: str,
    periods_min: int,
    stocks_min: int,
) -> pl.DataFrame:
    """Aggregate `data` across all regions and concatenate.

    Description:
        Iterate over `regions`, call `regional_data` for each region's country
        set, attach a `region` literal column, and project `output_cols`.
    Output:
        Concatenated DataFrame with one block of rows per region.
    """
    return pl.concat(
        regional_data(
            data=data,
            mkt=mkt,
            countries=pl.Series(region["country_codes"]),
            date_col=date_col,
            char_col=char_col,
            weighting=weighting,
            countries_min=region["countries_min"],
            periods_min=periods_min,
            stocks_min=stocks_min,
        )
        .with_columns(pl.lit(region["name"]).alias("region"))
        .select(output_cols)
        for region in regions.iter_rows(named=True)
    )


def _stack_outputs(
    portfolio_data: dict,
    key: str,
    sort_cols: list[str] | None,
    select_cols: list[str] | None = None,
) -> pl.DataFrame | None:
    """Concatenate per-country sub-results under `key`, sort, optionally project.

    ``sort_cols=None`` keeps the concatenation order, for pieces that already come sorted
    from countries in sorted order. Returns None when no country produced this key.
    """
    pieces = [d[key] for d in portfolio_data.values() if d and key in d]
    if not pieces:
        return None
    out = pl.concat(pieces)
    if select_cols is not None:
        out = out.select(select_cols)
    return out if sort_cols is None else out.sort(sort_cols)


def _write_filtered(
    df: pl.DataFrame,
    path: Path,
    date_col: str,
    end_date: date,
) -> None:
    """Filter `df` to rows where `date_col <= end_date` and write to `path`."""
    write_dataframe(df.filter(pl.col(date_col) <= end_date), path)


def _write_split_by_key(
    df: pl.DataFrame,
    folder_path: Path,
    key_col: str,
    date_col: str,
    end_date: date,
) -> None:
    """Partition `df` by `key_col` and write one parquet per key into `folder_path`.

    Description:
        Apply the `date_col <= end_date` filter, then for each unique key value
        that is neither None nor the empty string, write the matching rows to
        ``{folder_path}/{key}.parquet``. Numeric/boolean keys (including 0 and
        False) are kept; only None and "" are skipped. A key with no rows up to
        ``end_date`` gets an empty file. The files are written together, in one
        ``collect_all`` of lazy sinks.
    """
    folder_path.mkdir(parents=True, exist_ok=True)
    rows = df.lazy().filter(pl.col(date_col) <= end_date)
    pl.collect_all(
        [
            rows.filter(pl.col(key_col) == key).sink_parquet(
                folder_path / f"{key}.parquet", lazy=True
            )
            for key in df[key_col].unique()
            if key is not None and key != ""
        ]
    )


def load_sy_universe(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        Every security-month of world_msf with the returns and flags SY's sample and
        portfolios use. Returns, ME and price are JKP's in every country (in the US,
        CRSP's with delisting returns, prepare_crsp_sf); a return spanning a gap
        (ret_lag_dif != 1) is null. The universe (sy_univ) is the Fama-French one
        (load_factor_universe): the listing conditions hold at the start or the end of the
        month, so a stock that delists mid-month keeps its last return; the return is
        held only when they held at the start (in_sample_at_start, false outside the
        Fama-French universe; build_sy_return_data). A US row also
        needs CIZ's active, regular-way status at the month end (active_rw), SY's
        remaining screen, and a price, a return and positive ME; elsewhere the row is
        from SY_EXUS_START. As in the FF, HXZ and DHS builders, a US CRSP row priced
        before the month's last trading day (last_day_prc false) has no ME and no price,
        so it is not in the universe, is not ranked or sorted and gets no weight that
        month. Outside the US nothing changes.
    Steps:
        1) World rows, the load_factor_universe rows of the month joined on (sec, eom);
           ME and price null on a US CRSP row with last_day_prc false.
        2) sy_univ per row from us (excntry USA); crsp, a CRSP row (with us, the
           securities SY's US screens apply to); nyse, a US NYSE listing; main_sample,
           JKP's main sample; scored, a row that can carry anomaly values and scores (US:
           price, return and positive ME; elsewhere from SY_EXUS_START, with a country).
    Output:
        Lazy [id, gvkey, excntry, eom, size_grp, source_crsp, ret, me, prc, us, crsp,
        sy_univ, main_sample, scored, nyse, in_sample_at_start].
    """
    us = pl.col("excntry") == US_EXCNTRY
    factor_universe = load_factor_universe(paths, "monthly").select(
        "active_rw", "in_sample_at_start", "last_day_prc", id="sec", eom="date", in_ff=pl.lit(True)
    )
    in_ff = pl.col("in_ff").fill_null(False)
    stale_price = (
        us & (pl.col("source_crsp") == 1) & ~pl.col("last_day_prc").fill_null(True)
    ).fill_null(False)
    has_price_ret_me = (
        pl.col("prc").is_not_null() & (pl.col("me") > 0) & pl.col("ret").is_not_null()
    )
    return (
        pl.scan_parquet(paths.interim_dir / "world_msf.parquet")
        .with_columns(pl.col("id").cast(pl.Int64))
        .join(factor_universe, on=["id", "eom"], how="left")
        .with_columns(pl.when(~stale_price).then(pl.col("me", "prc")))
        .select(
            "id",
            pl.col("gvkey").cast(pl.Utf8),
            "excntry",
            "eom",
            "size_grp",
            "source_crsp",
            ret=pl.when(pl.col("ret_lag_dif") == 1).then(pl.col("ret")).cast(pl.Float64),
            me=pl.col("me").cast(pl.Float64),
            prc=pl.col("prc").cast(pl.Float64).abs(),
            us=us.fill_null(False),
            crsp=(pl.col("source_crsp") == 1).fill_null(False),
            sy_univ=(
                in_ff
                & pl.when(us)
                .then(pl.col("active_rw") & has_price_ret_me)
                .otherwise(pl.col("eom") >= SY_EXUS_START)
            ).fill_null(False),
            main_sample=(
                (pl.col("common") == 1)
                & (pl.col("primary_sec") == 1)
                & (pl.col("obs_main") == 1)
                & (pl.col("exch_main") == 1)
            ).fill_null(False),
            scored=pl.when(us)
            .then(has_price_ret_me)
            .otherwise((pl.col("eom") >= SY_EXUS_START) & pl.col("excntry").is_not_null())
            .fill_null(False),
            nyse=(us & (pl.col("primaryexch") == "N")).fill_null(False),
            in_sample_at_start=pl.col("in_sample_at_start").fill_null(False),
        )
    )


def build_sy_panel(universe: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        The monthly panel SY rank and sort on: each universe month carries the security's
        ME (me_lag1), absolute price, size group and NYSE listing of the previous calendar
        month when the security was in the universe then (null after a gap), and two
        sample flags, keyed on date (the universe's eom). held, the stocks the portfolios
        of month date hold, judged when they are formed: a stock in the sample at the
        start of the month (in_sample_at_start) whose previous calendar month was in SY's
        universe with a positive ME and a price above $5 (US) or not a nano cap
        (elsewhere). The US universe's month-end screens (active_rw, a price, a return and
        a positive ME) are thus applied at t-1, and a held stock keeps its month-t
        return, a delisting return included, whatever its status at the end of t; a
        null return at t only leaves it out of that month's portfolio returns. ranked,
        the stocks the percentiles of a score dated date are ranked among, known at its
        end: a universe month with a positive ME and a price, the price above $5 (US) or
        the stock not a nano cap (elsewhere), all in that month.
    Steps:
        1) Lags: the previous calendar month's values when that month was in the
           universe (previous_month_value), whether or not this month is.
        2) held and ranked.
    Output:
        Eager: the universe columns, eom renamed date, plus me_lag1, prc_lag1,
        size_grp_lag1, nyse_lag1, held and ranked.
    """
    passes_screen_lag1 = (
        pl.when("us")
        .then(pl.col("prc_lag1") > SY_US_MIN_PRC)
        .otherwise(pl.col("size_grp_lag1") != SY_EXUS_EXCLUDED_SIZE_GRP)
    )
    passes_screen = (
        pl.when("us")
        .then(pl.col("prc") > SY_US_MIN_PRC)
        .otherwise(pl.col("size_grp") != SY_EXUS_EXCLUDED_SIZE_GRP)
    )
    return (
        universe.rename({"eom": "date"})
        .with_columns(
            previous_month_value(pl.when("sy_univ").then(pl.col(c)), "id").alias(f"{c}_lag1")
            for c in ("me", "prc", "size_grp", "nyse")
        )
        .with_columns(
            held=(
                pl.col("in_sample_at_start")
                & (pl.col("me_lag1") > 0)
                & pl.col("prc_lag1").is_not_null()
                & passes_screen_lag1
            ).fill_null(False),
            ranked=(
                pl.col("sy_univ") & (pl.col("me") > 0) & pl.col("prc").is_not_null() & passes_screen
            ).fill_null(False),
        )
        .collect()
    )


def select_sy_annual_reports(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        SY's annual reports: one row per achars_world report [gvkey, datadate], its first
        public_date's, with the seven anomaly values (SY_ANNUAL_JKP_CHAR; STOCK_ISSUE =
        log1p(csho_c_gr1)) and the two US screens that keep SY's raw-item coverage.
    Steps:
        1) us_items_reported: act, che, lct, dlc and txp reported this year and 12 rows
           earlier on acc_std_ann's monthly grid (per gvkey, curcd), dp reported, at > 0 in
           both years. act_lct_reported: act and lct reported. A screen holds for a report
           if it holds in any of its currencies; false without an acc_std_ann row.
        2) The first public_date's values per report, with fye, its fiscal year-end month.
    Output:
        Lazy [gvkey, datadate, *SY_ANNUAL_JKP_CHAR, fye, us_items_reported,
        act_lct_reported].
    """
    items = ["act", "che", "lct", "dlc", "txp"]
    by = ["gvkey", "curcd"]
    us_screens = (
        pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet")
        .select(
            pl.col("gvkey").cast(pl.Utf8),
            "datadate",
            us_items_reported=pl.col("source").is_not_null()
            & pl.all_horizontal(
                *[
                    pl.col(c).is_not_null()
                    & pl.col(c).shift(12).over(by, order_by="datadate").is_not_null()
                    for c in items
                ],
                pl.col("dp").is_not_null(),
                pl.col("at") > 0,
                pl.col("at").shift(12).over(by, order_by="datadate") > 0,
            ),
            act_lct_reported=pl.col("act").is_not_null() & pl.col("lct").is_not_null(),
        )
        .group_by("gvkey", "datadate")
        .agg(pl.col("us_items_reported").any(), pl.col("act_lct_reported").any())
    )
    return (
        pl.scan_parquet(paths.interim_dir / "achars_world.parquet")
        .select(
            pl.col("gvkey").cast(pl.Utf8),
            "datadate",
            "public_date",
            *[pl.col(c).alias(a) for a, c in SY_ANNUAL_JKP_CHAR.items()],
        )
        .sort("gvkey", "datadate", "public_date")
        .unique(["gvkey", "datadate"], keep="first", maintain_order=True)
        .drop("public_date")
        .with_columns(pl.col("STOCK_ISSUE").log1p(), fye=pl.col("datadate").dt.month_end())
        .join(us_screens, on=["gvkey", "datadate"], how="left")
        .with_columns(pl.col("us_items_reported", "act_lct_reported").fill_null(False))
    )


def compute_sy_annual_anomalies(paths: DataPaths, universe: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        SY's seven annual anomalies from JKP's annual characteristics (SY_ANNUAL_JKP_CHAR), a
        report sorting months SY_LAG_M + 1 to SY_LAG_M + 12 after its fiscal year-end and the
        latest report winning. Outside the US a report sorts only once it has been
        announced, as in the FF, HXZ and DHS factors (add_known_at_june): its first month is
        the later of SY_LAG_M + 1 months after its fiscal year-end and the month after its
        announcement (_report_announcements); a report without an announcement date keeps
        SY_LAG_M + 1. US securities keep SY's fixed lag.
    Steps:
        1) The reports with their values and raw-item screens (select_sy_annual_reports);
           linked_year_before, a CRSP security carrying the gvkey in the fiscal year-end
           month also has a linked acc_std_ann report 12 months earlier.
        2) In every country, a report goes to the securities that carried its gvkey at the
           end of its fiscal period (load_security_gvkeys).
        3) US CRSP values are kept only where SY's screens hold: ACCRUAL_ADJ
           us_items_reported; ASSET_GROWTH, INVASSET, NOA, STOCK_ISSUE linked_year_before;
           OSCORE act_lct_reported and linked_year_before. Other securities keep JKP's
           values.
        4) First sorting month: SY_LAG_M + 1 months after the fiscal year-end, outside the
           US no earlier than the month after the announcement; a report announced too late
           to sort any month drops.
        5) Per security-month and anomaly, the value of the latest report with one whose
           window holds the month (ties: lowest gvkey): a backward as-of join from the month
           to the reports' first sorting month, the report's months running to SY_LAG_M + 12
           after its fiscal year-end.
    Output:
        Eager [id, eom, ACCRUAL_ADJ, ASSET_GROWTH, GP_ADJ, INVASSET, NOA, OSCORE,
        STOCK_ISSUE], one row per security-month of the universe frame (in or out of SY's
        universe) with at least one value.
    """
    annual = list(SY_ANNUAL_JKP_CHAR)
    period_end = pl.col("datadate").dt.month_end()
    security_gvkeys = (
        load_security_gvkeys(paths)
        .filter(pl.col("gvkey").is_not_null())
        .select("id", "eom", "gvkey", "us", "crsp")
    )
    crsp_security_gvkeys = security_gvkeys.filter(pl.col("us") & pl.col("crsp")).select(
        "gvkey", "id", fye="eom"
    )
    reported_months = (
        pl.scan_parquet(paths.interim_dir / "acc_std_ann.parquet")
        .filter(pl.col("source").is_not_null())
        .select(pl.col("gvkey").cast(pl.Utf8), fye=period_end)
        .join(crsp_security_gvkeys, on=["gvkey", "fye"])
        .select("id", "fye")
        .unique()
    )
    linked_year_before = (
        crsp_security_gvkeys.join(
            reported_months,
            left_on=["id", pl.col("fye").dt.offset_by("-12mo").dt.month_end()],
            right_on=["id", "fye"],
            how="semi",
        )
        .select("gvkey", "fye", linked_year_before=pl.lit(True))
        .unique()
    )
    us_screen = {
        "ACCRUAL_ADJ": pl.col("us_items_reported"),
        "ASSET_GROWTH": pl.col("linked_year_before"),
        "GP_ADJ": pl.lit(True),
        "INVASSET": pl.col("linked_year_before"),
        "NOA": pl.col("linked_year_before"),
        "OSCORE": pl.col("act_lct_reported") & pl.col("linked_year_before"),
        "STOCK_ISSUE": pl.col("linked_year_before"),
    }
    lag_start = pl.col("datadate").dt.offset_by(f"{SY_LAG_M + 1}mo").dt.month_end()
    after_announcement = pl.col("announced").dt.offset_by("1mo").dt.month_end()
    reports = (
        select_sy_annual_reports(paths)
        .join(linked_year_before, on=["gvkey", "fye"], how="left")
        .with_columns(pl.col("linked_year_before").fill_null(False))
        .join(
            _report_announcements(paths).with_columns(pl.col("gvkey").cast(pl.Utf8)),
            on=["gvkey", "fye"],
            how="left",
        )
        .join(security_gvkeys, left_on=["gvkey", period_end], right_on=["gvkey", "eom"])
        .select(
            "id",
            "gvkey",
            "datadate",
            pl.when(pl.col("us").fill_null(False))
            .then(lag_start)
            .otherwise(pl.max_horizontal(lag_start, after_announcement))
            .alias("start"),
            pl.col("datadate").dt.offset_by(f"{SY_LAG_M + 12}mo").dt.month_end().alias("end"),
            *(
                pl.when(~(pl.col("us") & pl.col("crsp")).fill_null(False) | us_screen[a])
                .then(pl.col(a))
                .alias(a)
                for a in annual
            ),
        )
        .filter(pl.col("start") <= pl.col("end"))
    )
    months = universe.select("id", "eom").sort("eom")
    for a in annual:
        latest = (
            reports.filter(pl.col(a).is_not_null())
            .sort("id", "start", "datadate", "gvkey", descending=[False, False, True, False])
            .unique(["id", "start"], keep="first", maintain_order=True)
            .select("id", "start", "end", a)
            .sort("start")
        )
        months = months.join_asof(
            latest, left_on="eom", right_on="start", by="id", strategy="backward"
        ).select(
            pl.exclude("start", "end", a), pl.when(pl.col("eom") <= pl.col("end")).then(a).alias(a)
        )
    return months.filter(pl.any_horizontal(pl.exclude("id", "eom").is_not_null())).collect()


def compute_sy_market_anomalies(paths: DataPaths, universe: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        MOMENTUM (JKP ret_12_1 at t-1) and COMPOSITE_ISSUE (-eqnpo_12m at t-5) of each
        security-month, read from the security's own row of the source month, in or out
        of SY's universe.
    Steps:
        1) Source rows: universe rows with market_chars_m; full_momentum_window: the
           universe has a return (not spanning a gap) in each of the SY_MOM_RETURNS months
           before the source month.
        2) Join the source month eom - 1 (MOMENTUM) and eom - 5 (COMPOSITE_ISSUE); US CRSP
           MOMENTUM needs full_momentum_window (SY).
    Output:
        Eager [id, eom, MOMENTUM, COMPOSITE_ISSUE] on the universe rows.
    """
    has_ret = pl.col("ret").is_not_null().cast(pl.Int32)
    market_chars = (
        universe.select("id", "eom", "ret")
        .join(
            pl.scan_parquet(paths.interim_dir / "market_chars_m.parquet").select(
                "id", "eom", "ret_12_1", "eqnpo_12m"
            ),
            on=["id", "eom"],
            how="left",
        )
        .select(
            "id",
            source_eom="eom",
            full_momentum_window=(
                has_ret.rolling_sum_by("eom", f"{SY_MOM_RETURNS}mo", closed="left").over("id")
                == SY_MOM_RETURNS
            ).fill_null(False),
            momentum="ret_12_1",
            composite_issue=-pl.col("eqnpo_12m"),
        )
    )
    return (
        universe.select(
            "id",
            "eom",
            "us",
            "crsp",
            momentum_eom=pl.col("eom").dt.offset_by("-1mo").dt.month_end(),
            composite_issue_eom=pl.col("eom").dt.offset_by("-5mo").dt.month_end(),
        )
        .join(
            market_chars.select("id", "source_eom", "full_momentum_window", "momentum"),
            left_on=["id", "momentum_eom"],
            right_on=["id", "source_eom"],
            how="left",
        )
        .join(
            market_chars.select("id", "source_eom", "composite_issue"),
            left_on=["id", "composite_issue_eom"],
            right_on=["id", "source_eom"],
            how="left",
        )
        .select(
            "id",
            "eom",
            MOMENTUM=pl.when(
                ~(pl.col("us") & pl.col("crsp")) | pl.col("full_momentum_window")
            ).then("momentum"),
            COMPOSITE_ISSUE="composite_issue",
        )
        .collect()
    )


def compute_sy_announced_anomalies(paths: DataPaths, universe: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        Stambaugh and Yuan's ROA and DISTRESS per security-month of world_msf, in and out of
        SY's universe. eom is the month whose return the value sorts.
    Steps:
        1) Universe rows; in_history_sample, the months DISTRESS's history counts: sy_univ
           for CRSP securities, JKP's main sample for the others. Values go to scored rows.
        2) history_months of a security: a security's history restarts when it enters SY's
           sample or after a gap. In an in_history_sample month, the consecutive
           in_history_sample months up to eom; otherwise the consecutive months in world_msf.
        3) DISTRESS: JKP's distress of the row (compute_distress, interim/distress.parquet),
           where the security whose market data the score uses has
           SY_DISTRESS_MIN_SEC_MONTHS months of history; as for ROA, a report goes to the
           securities that carried its gvkey at the end of its fiscal period
           (load_security_gvkeys).
        4) ROA: compute_sy_roa on the US quarterly ROA (compute_sy_us_quarterly_roa).
    Output:
        Eager [id, eom, DISTRESS, ROA]; rows with at least one value.
    """
    security_months = universe.select(
        "id",
        "gvkey",
        "excntry",
        "eom",
        "source_crsp",
        "scored",
        in_history_sample=pl.when(pl.col("source_crsp") == 1)
        .then(pl.col("sy_univ"))
        .otherwise("main_sample")
        .fill_null(False),
    ).collect()
    new_run = pl.col("eom").shift(1) != pl.col("eom").dt.offset_by("-1mo").dt.month_end()
    in_sample = ["id", "in_history_sample"]
    history_months = (
        security_months.lazy()
        .select("id", "eom", "in_history_sample")
        .with_columns(
            run=new_run.over("id", order_by="eom")
            .fill_null(True)
            .cum_sum()
            .over("id", order_by="eom"),
            run_in_sample=new_run.over(in_sample, order_by="eom")
            .fill_null(True)
            .cum_sum()
            .over(in_sample, order_by="eom"),
        )
        .select(
            distress_market_id="id",
            eom="eom",
            history_months=pl.when("in_history_sample")
            .then(pl.int_range(1, pl.len() + 1).over([*in_sample, "run_in_sample"], order_by="eom"))
            .otherwise(pl.int_range(1, pl.len() + 1).over(["id", "run"], order_by="eom")),
        )
    )
    scored = security_months.lazy().filter("scored").select("id", "gvkey", "eom")
    period_end = pl.col("datadate").dt.month_end()
    distress = (
        pl.scan_parquet(paths.interim_dir / "distress.parquet")
        .join(history_months, on=["distress_market_id", "eom"], how="left")
        .filter(pl.col("history_months") >= SY_DISTRESS_MIN_SEC_MONTHS)
        .select("id", "eom", "distress", datadate="distress_datadate")
        .join(scored, on=["id", "eom"])
        .join(
            load_security_gvkeys(paths),
            left_on=["id", "gvkey", period_end],
            right_on=["id", "gvkey", "eom"],
            how="semi",
        )
    )
    roa = compute_sy_roa(paths, security_months, compute_sy_us_quarterly_roa(paths))
    return (
        scored.join(distress.select("id", "eom", DISTRESS="distress"), on=["id", "eom"], how="left")
        .join(roa, on=["id", "eom"], how="left")
        .filter(pl.col("DISTRESS").is_not_null() | pl.col("ROA").is_not_null())
        .select("id", "eom", "DISTRESS", "ROA")
        .sort("id", "eom")
        .collect()
    )


def compute_sy_us_quarterly_roa(paths: DataPaths) -> pl.LazyFrame:
    """
    Description:
        Stambaugh and Yuan's US ROA per security-month: JKP's quarterly niq_at
        (qchars_world: quarterly net income over total assets three months earlier) on SY's
        own quarterly timing, live from the month after the quarter's announcement until
        the next quarter's.
    Steps:
        1) SY's quarterly rows per security from comp_fundq (standard NA filter): a report
           goes to the US securities that carried its gvkey at the end of its fiscal period
           (load_security_gvkeys). One row per fiscal quarter (latest datadate, then
           latest rdq, as HXZ), then per datadate (earliest fiscal quarter).
        2) Announcement month: rdq if after datadate, else datadate plus
           REPORT_FALLBACK_MONTHS months. The value is live from the next month until the
           month before next_start, the next quarter's first month; for the last quarter,
           until the end of the calendar quarter after its first month.
        3) A quarter needs a previous one less than SY_ROA_MAX_QTR_GAP_M months earlier, a
           niq_at value and total assets (nonzero) in the quarter three months before; of
           overlapping quarters the latest datadate wins.
    Output:
        Lazy [id, eom, us_roa].
    """
    period_end = pl.col("datadate").dt.month_end()
    us_security_gvkeys = (
        load_security_gvkeys(paths)
        .filter(pl.col("us") & pl.col("gvkey").is_not_null())
        .select("id", "eom", "gvkey")
    )
    niq_at_reports = (
        pl.scan_parquet(paths.interim_dir / "qchars_world.parquet")
        .select(pl.col("gvkey").cast(pl.Utf8), "datadate", "public_date", "niq_at_qitem")
        .sort("gvkey", "datadate", "public_date")
        .filter(pl.col("niq_at_qitem").is_not_null())
        .unique(["gvkey", "datadate"], keep="first", maintain_order=True)
    )
    at_reported = (
        pl.scan_parquet(paths.interim_dir / "acc_std_qtr.parquet")
        .filter(pl.col("at").is_not_null() & (pl.col("at") != 0))
        .select(
            pl.col("gvkey").cast(pl.Utf8),
            at_lag3_eom=pl.col("datadate").dt.offset_by("3mo").dt.month_end(),
        )
        .unique()
    )
    return (
        pl.scan_parquet(paths.raw_tables_dir / "comp_fundq.parquet")
        .filter(_compustat_na_filter() & pl.col("datadate").is_not_null())
        .select(pl.col("gvkey").cast(pl.Utf8), "datadate", "fyearq", "fqtr", "rdq")
        .join(
            us_security_gvkeys,
            left_on=["gvkey", period_end],
            right_on=["gvkey", "eom"],
        )
        .sort("id", "fyearq", "fqtr", "datadate", "rdq", nulls_last=False)
        .unique(["id", "fyearq", "fqtr"], keep="last", maintain_order=True)
        .sort("id", "datadate", "fyearq", "fqtr")
        .unique(["id", "datadate"], keep="first", maintain_order=True)
        .with_columns(
            start=pl.when(pl.col("rdq") > pl.col("datadate"))
            .then(pl.col("rdq"))
            .otherwise(
                pl.col("datadate").dt.offset_by(f"{REPORT_FALLBACK_MONTHS}mo").dt.month_end()
            )
            .dt.offset_by("1mo")
            .dt.month_end()
        )
        .filter(pl.col("start").is_not_null())
        .with_columns(
            next_start=pl.coalesce(
                pl.col("start").shift(-1).over("id", order_by=["start", "datadate"]),
                # The last day of the calendar quarter after start's.
                pl.col("start")
                .dt.offset_by("3mo")
                .dt.truncate("1q")
                .dt.offset_by("2mo")
                .dt.month_end(),
            ),
        )
        .sort("id", "datadate")
        .filter(
            pl.col("datadate").dt.month_end()
            < pl.col("datadate")
            .shift(1)
            .over("id", order_by="datadate")
            .dt.offset_by(f"{SY_ROA_MAX_QTR_GAP_M}mo")
            .dt.month_end()
        )
        .join(niq_at_reports.drop("public_date"), on=["gvkey", "datadate"])
        .join(
            at_reported,
            left_on=["gvkey", period_end],
            right_on=["gvkey", "at_lag3_eom"],
            how="semi",
        )
        .filter(pl.col("next_start") > pl.col("start"))
        .select(
            "id",
            "datadate",
            us_roa="niq_at_qitem",
            eom=pl.date_ranges(
                pl.col("start").dt.month_start(),
                pl.col("next_start").dt.offset_by("-1mo").dt.month_start(),
                "1mo",
            ),
        )
        .explode("eom")
        .with_columns(pl.col("eom").dt.month_end())
        .sort(["id", "eom", "datadate"], descending=[False, False, True])
        .unique(["id", "eom"], keep="first", maintain_order=True)
        .drop("datadate")
    )


def compute_sy_roa(
    paths: DataPaths, security_months: pl.DataFrame, us_quarterly_roa: pl.LazyFrame
) -> pl.LazyFrame:
    """
    Description:
        Stambaugh and Yuan's ROA per security-month: the US quarterly ROA for US
        securities (compute_sy_us_quarterly_roa), ex US quarterly niq_at times
        QTR_TO_ANNUAL_SCALE or annual ni_atl1 on the ex-US announcement windows, and
        global_filer_fallback between them.
    Steps:
        1) Ex US: quarterly and annual reports on the ex-US rule's windows
           (_report_windows_by_rule), so the most recently announced report with a value
           is in force and, for the same period end, the quarterly one; stale months
           dropped. A security takes the report in force for the gvkey on its row that
           month; as for DISTRESS, a report goes to the securities that carried its gvkey
           at the end of its fiscal period (load_security_gvkeys).
        2) ROA = global_filer_fallback(us_roa, ex-US roa, QTR_TO_ANNUAL_SCALE).
    Output:
        Lazy [id, eom, ROA].
    """
    reports = pl.concat(
        [
            pl.scan_parquet(paths.interim_dir / "qchars_world.parquet")
            .sort(pl.col("gvkey").cast(pl.Utf8), "datadate", "public_date")
            .select(
                pl.col("gvkey").cast(pl.Utf8),
                "datadate",
                "public_date",
                "source",
                quarterly=pl.lit(True),
                roa=pl.col("niq_at_qitem") * QTR_TO_ANNUAL_SCALE,
            ),
            pl.scan_parquet(paths.interim_dir / "achars_world.parquet").select(
                pl.col("gvkey").cast(pl.Utf8),
                "datadate",
                "public_date",
                "source",
                quarterly=pl.lit(False),
                roa=pl.col("ni_atl1"),
            ),
        ]
    )
    period_end = pl.col("datadate").dt.month_end()
    windows = (
        _report_windows_by_rule(paths, reports, ["roa"]).filter(~pl.col("us_rule")).drop("us_rule")
    )
    ex_us_roa = (
        security_months.lazy()
        .select("id", "gvkey", "eom")
        .join(windows.filter(~pl.col("stale")).drop("stale", "source"), on=["gvkey", "eom"])
        .join(
            load_security_gvkeys(paths),
            left_on=["id", "gvkey", period_end],
            right_on=["id", "gvkey", "eom"],
            how="semi",
        )
        .select("id", "eom", "roa")
    )
    return (
        security_months.lazy()
        .select(
            "id",
            "gvkey",
            "eom",
            us=pl.col("excntry") == US_EXCNTRY,
            crsp=pl.col("source_crsp") == 1,
        )
        .join(us_quarterly_roa, on=["id", "eom"], how="left")
        .join(ex_us_roa, on=["id", "eom"], how="left")
        .join(
            windows.select("gvkey", "eom", global_filer=pl.col("source") != "NA"),
            on=["gvkey", "eom"],
            how="left",
        )
        .select(
            "id",
            "eom",
            ROA=global_filer_fallback("us_roa", "roa", QTR_TO_ANNUAL_SCALE),
        )
        .filter(pl.col("ROA").is_not_null())
    )


def compute_sy_anomalies(paths: DataPaths, universe: pl.LazyFrame) -> pl.DataFrame:
    """
    Description:
        SY's 11 anomalies per scored security-month of the universe, in and out of SY's
        universe; eom is the month whose return the value sorts.
    Steps:
        1) Annual (compute_sy_annual_anomalies), market (compute_sy_market_anomalies) and
           announcement-timed (compute_sy_announced_anomalies) anomalies, joined on (id, eom).
        2) Scored rows only, with their country.
    Output:
        Eager [id, excntry, eom, *SY_ANOMALIES]; rows with at least one value.
    """
    return (
        universe.filter("scored")
        .select("id", "excntry", "eom")
        .join(compute_sy_annual_anomalies(paths, universe).lazy(), on=["id", "eom"], how="left")
        .join(compute_sy_market_anomalies(paths, universe).lazy(), on=["id", "eom"], how="left")
        .join(compute_sy_announced_anomalies(paths, universe).lazy(), on=["id", "eom"], how="left")
        .filter(pl.any_horizontal(pl.col(SY_ANOMALIES).is_not_null()))
        .select("id", "excntry", "eom", *SY_ANOMALIES)
        .collect()
    )


def compute_sy_percentiles(panel: pl.DataFrame, anomalies: pl.DataFrame) -> pl.LazyFrame:
    """
    Description:
        Percentile (1 to 100) of every anomaly value within its country-month, from the 99
        discrete quantile breakpoints of the ranking sample. Breakpoint k (k = 1..99) is the
        ceil(n * k / 100)-th smallest of the n sample values (DuckDB quantile_disc at k/100),
        and a value's percentile is 1 plus the number of breakpoints at or below it. With c
        the number of sample values at or below the value, that count is
        min(99, floor(100 * c / n)), so the percentile needs no breakpoint table. Values
        outside the sample are placed into the sample's breakpoints the same way. Anomalies
        in SY_POSITIVE_ANOMALIES are ranked on the negated value.
    Steps:
        1) Long frame of the non-null anomaly values [id, excntry, eom, *SY_ANOMALIES],
           sign-flipped for positive anomalies, with the panel's ranked flag (the ranking
           sample; false where the security-month is not in the panel).
        2) Per (excntry, eom, anomaly): n sample values; keep groups with n >= SY_MIN_STKS_US
           (US) or SY_MIN_STKS_EXUS (ex US). Per distinct sample value, the cumulative count
           of sample values at or below it.
        3) As-of join each value to the largest sample value at or below it (c, 0 if none).
        4) pct = 1 + min(99, 100 * c // n).
    Output:
        Lazy [id, excntry, eom, anomaly, pct] (pct an integer; anomaly an Enum of
        SY_ANOMALIES).
    """
    group = ["excntry", "eom", "anomaly"]
    min_stks = (
        pl.when(pl.col("excntry") == US_EXCNTRY).then(SY_MIN_STKS_US).otherwise(SY_MIN_STKS_EXUS)
    )
    values = (
        anomalies.lazy()
        .unpivot(SY_ANOMALIES, index=["id", "excntry", "eom"], variable_name="anomaly")
        .filter(pl.col("value").is_not_null())
        .with_columns(
            pl.col("anomaly").cast(pl.Enum(SY_ANOMALIES)),
            value=pl.when(pl.col("anomaly").is_in(SY_POSITIVE_ANOMALIES))
            .then(-pl.col("value"))
            .otherwise(pl.col("value")),
        )
        .join(panel.lazy().select("id", "ranked", eom="date"), on=["id", "eom"], how="left")
        .with_columns(pl.col("ranked").fill_null(False))
        .with_columns(n=pl.col("ranked").sum().over(group))
        .filter(pl.col("n") >= min_stks)
    )
    cum_counts = (
        values.filter(pl.col("ranked"))
        .group_by(*group, "value")
        .agg(n_at=pl.len())
        .with_columns(n_le=pl.col("n_at").cum_sum().over(group, order_by="value"))
    )
    return (
        values.sort("value")
        .join_asof(
            cum_counts.select(*group, "value", "n_le").sort("value"),
            on="value",
            by=group,
            strategy="backward",
            check_sortedness=False,
        )
        .select(
            "id",
            "excntry",
            "eom",
            "anomaly",
            pct=1 + pl.min_horizontal(99, (100 * pl.col("n_le").fill_null(0)) // pl.col("n")),
        )
    )


def compute_sy_scores(panel: pl.DataFrame, anomalies: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        SY's management and performance mispricing scores per security-month: the mean of
        the leg's anomaly percentiles when at least SY_MIN_ANOMALIES of them exist. A score
        dated eom uses only information known at the end of eom (JKP's convention): the
        anomalies of the month after eom, whose inputs end at eom, ranked among the
        panel's ranked stocks of eom. assign_sy_portfolios sorts the next month's stocks on
        it.
    Steps:
        1) Anomalies (compute_sy_anomalies, dated by the month whose return they sort)
           dated one month earlier; percentiles (compute_sy_percentiles) among the panel's
           ranked stocks.
        2) Per security-month and leg: the mean of the leg's percentiles where it has
           SY_MIN_ANOMALIES or more.
    Output:
        [id, excntry, eom, mispricing_mgmt, mispricing_perf], one row per security-month
        with a score.
    """
    leg = (
        pl.when(pl.col("anomaly").is_in(SY_MGMT_ANOMALIES))
        .then(pl.lit("mispricing_mgmt"))
        .otherwise(pl.lit("mispricing_perf"))
    )
    keys = ["id", "excntry", "eom"]
    return (
        compute_sy_percentiles(
            panel,
            anomalies.with_columns(pl.col("eom").dt.offset_by("-1mo").dt.month_end()),
        )
        .group_by(keys)
        .agg(
            pl.when((leg == name).sum() >= SY_MIN_ANOMALIES)
            .then(pl.col("pct").filter(leg == name).mean())
            .alias(name)
            for name in ("mispricing_mgmt", "mispricing_perf")
        )
        .filter(pl.any_horizontal(pl.col("mispricing_mgmt", "mispricing_perf").is_not_null()))
        .sort("id", "eom")
        .collect()
    )


def assign_sy_portfolios(scores: pl.DataFrame, monthly_panel: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        SY's 2x3 sorts of the ranking sample, per leg and country-month: size split at the
        median me_lag1, score split at the 20th and 80th percentiles (port_var 1 = low
        score = underpriced). Both are taken over the leg's scored held stocks: US, the
        median over those on NYSE at the end of the previous month (when me_lag1 is
        measured) and the score cutoffs over all of them, as SY's code; ex US, both over
        those that were small, large or mega caps at that month end (FF's pool). Micro
        caps ex US are held and sorted but set neither breakpoint; ours, to keep coverage:
        with micro caps setting the score cutoffs, the big high-score portfolio often had
        fewer than SY_MIN_OBS_EXUS stocks and the month had no factors. Breakpoints are
        discrete quantiles (country_breakpoints, QUANTILE_DISC). A value equal to a
        breakpoint goes to the upper group (_assign_bucket ties="upper"), as in SY's code,
        where FF and HXZ use the lower. SMB holds the stocks neutral (port_var 2) in both legs with the
        same size group.
    Steps:
        1) Scores (compute_sy_scores) moved to the month after their eom, on the panel's
           held rows, one per (security-month, leg) with a score.
        2) Breakpoints per (excntry, eom, leg) over each pool; port_size and port_var.
        3) SMB rows: mgmt-neutral stocks joined to perf-neutral stocks on (id, eom,
           port_size); tagged leg "smb", stacked under the two legs.
    Output:
        Eager [id, excntry, date, leg ("mgmt" | "perf" | "smb"), port_size, port_var]
        (port_var 2 for "smb"; port_size null where the month has no size median).
    """
    group = ["excntry", "date", "leg"]
    scored_stocks = (
        scores.lazy()
        .select(
            "id",
            "excntry",
            "mispricing_mgmt",
            "mispricing_perf",
            date=pl.col("eom").dt.offset_by("1mo").dt.month_end(),
        )
        .join(
            monthly_panel.lazy()
            .filter("held")
            .select("id", "date", "me_lag1", "size_grp_lag1", pl.col("nyse_lag1").fill_null(False)),
            on=["id", "date"],
        )
        .unpivot(
            ["mispricing_mgmt", "mispricing_perf"],
            index=["id", "excntry", "date", "me_lag1", "nyse_lag1", "size_grp_lag1"],
            variable_name="leg",
            value_name="score",
        )
        .filter(pl.col("score").is_not_null())
        .with_columns(pl.col("leg").str.strip_prefix("mispricing_"))
    )
    size_pool = (
        pl.when(pl.col("excntry") == US_EXCNTRY)
        .then(pl.col("nyse_lag1"))
        .otherwise(pl.col("size_grp_lag1").is_in(SY_EXUS_SIZE_POOL_GRPS))
        .fill_null(False)
        & pl.col("me_lag1").is_not_null()
    )
    breakpoints = country_breakpoints(
        scored_stocks.filter((pl.col("excntry") == US_EXCNTRY) | size_pool),
        [("score", SY_SCORE_LOW_Q, "score_lo"), ("score", SY_SCORE_HIGH_Q, "score_hi")],
        group_keys=group,
    ).join(
        country_breakpoints(
            scored_stocks.filter(size_pool),
            [("me_lag1", SY_SIZE_Q, "sizemedn")],
            group_keys=group,
        ),
        on=group,
        how="left",
    )
    assigned = scored_stocks.join(breakpoints, on=group, how="left").select(
        "id",
        "excntry",
        "date",
        "leg",
        port_size=_assign_bucket("me_lag1", ["sizemedn"], [1, 2], ties="upper"),
        port_var=_assign_bucket("score", ["score_lo", "score_hi"], [1, 2, 3], ties="upper"),
    )
    neutral = assigned.filter(pl.col("port_var") == 2)
    smb = (
        neutral.filter(pl.col("leg") == "mgmt")
        .join(
            neutral.filter(pl.col("leg") == "perf").select("id", "date", "port_size"),
            on=["id", "date", "port_size"],
            how="inner",
        )
        .with_columns(leg=pl.lit("smb"))
    )
    return pl.concat([assigned, smb]).sort("leg", "excntry", "date", "id").collect()


def build_sy_return_data(
    leg_assignments: pl.DataFrame, monthly_panel: pl.DataFrame
) -> pl.DataFrame:
    """
    Description:
        The monthly holdings of the SY factors: each held stock-month of the panel in a
        portfolio of some leg, with its return, its weight (me_lag1, the ME at the end of
        the previous month; null unless the stock was in the sample then,
        in_sample_at_start) and its portfolio in each leg (<port_size><port_var>,
        e.g. "13"; null where the leg does not hold it). The daily holdings are these
        (build_daily_return_data with the monthly weight on every day, as Stambaugh and
        Yuan's daily factors).
    Steps:
        1) Per security-month, the portfolio of each leg (assign_sy_portfolios) with
           port_size and port_var.
        2) Join the panel's held rows (build_sy_panel).
    Output:
        Eager [excntry, id, date, ret, w, mgmt_port, perf_port, smb_port, sec]; sec = id,
        each security its own stock (build_daily_return_data reads it).
    """
    return (
        leg_assignments.lazy()
        .filter(pl.col("port_size").is_not_null() & pl.col("port_var").is_not_null())
        .group_by("excntry", "id", "date")
        .agg(
            pl.format("{}{}", "port_size", "port_var")
            .filter(pl.col("leg") == leg)
            .first()
            .alias(f"{leg}_port")
            for leg in ("mgmt", "perf", "smb")
        )
        .join(
            monthly_panel.lazy()
            .filter("held")
            .select("id", "date", "ret", "me_lag1", "in_sample_at_start"),
            on=["id", "date"],
        )
        .select(
            "excntry",
            "id",
            "date",
            "ret",
            pl.when("in_sample_at_start").then(pl.col("me_lag1")).alias("w"),
            "mgmt_port",
            "perf_port",
            "smb_port",
            sec="id",
        )
        .collect()
    )


def compute_sy_factor_returns(return_data: pl.DataFrame) -> pl.DataFrame:
    """
    Description:
        SY factor returns per country and month (or day): value-weighted portfolio returns
        (compute_portfolio_returns, weighted by w), mgmt_sy and perf_sy = mean of the two
        low-score portfolios minus mean of the two high-score portfolios, smb_sy = small
        minus big of the SMB stocks. A portfolio needs SY_MIN_OBS_US (US) or
        SY_MIN_OBS_EXUS (ex US) stocks with a return in the period; a leg needs all its
        portfolios (6, or 2 for SMB) and a period all three factors. Dropping a thin
        portfolio and then requiring every portfolio equals the reference's US rule (drop
        the month when any portfolio is thin), so one rule serves all countries.
    Steps:
        1) VW return per (excntry, date) and portfolio of each leg, null below the
           minimum, from build_sy_return_data's monthly rows or their daily rows
           (build_daily_return_data).
        2) Long-minus-short per leg where all its portfolios have a return; keep periods
           with all three factors from SY_START_FACTOR.
    Output:
        Eager [excntry, date, smb_sy, mgmt_sy, perf_sy], sorted by excntry and date.
    """
    ports = {
        "mgmt": [f"{s}{v}" for s in (1, 2) for v in (1, 2, 3)],
        "perf": [f"{s}{v}" for s in (1, 2) for v in (1, 2, 3)],
        "smb": ["12", "22"],
    }
    long_short = {
        "mgmt": (["11", "21"], ["13", "23"]),
        "perf": (["11", "21"], ["13", "23"]),
        "smb": (["12"], ["22"]),
    }
    min_obs = (
        pl.when(pl.col("excntry") == US_EXCNTRY).then(SY_MIN_OBS_US).otherwise(SY_MIN_OBS_EXUS)
    )
    factors = {
        f"{leg}_sy": pl.when(
            pl.all_horizontal(pl.col(f"{leg}_{p}").is_not_null() for p in ports[leg])
        ).then(_long_short_spread(leg, *long_short[leg]))
        for leg in ("smb", "mgmt", "perf")
    }
    return (
        functools.reduce(
            lambda a, b: a.join(b, on=["excntry", "date"], how="full", coalesce=True),
            [compute_portfolio_returns(return_data, leg, ports[leg], min_obs) for leg in ports],
        )
        .select("excntry", "date", **factors)
        .filter(
            pl.all_horizontal(pl.col(f).is_not_null() for f in factors)
            & (pl.col("date") >= SY_START_FACTOR)
        )
        .sort("excntry", "date")
    )


@measure_time
def gen_sy_data(
    paths: DataPaths, monthly_factors_path: Path, daily_factors_path: Path, scores_path: Path
) -> None:
    """
    Description:
        Build the Stambaugh and Yuan (2017) mispricing factors SMB, MGMT and PERF for every
        country, monthly and daily, and the stocks' MGMT and PERF scores. The rules, which
        follow the authors and which are our choices, are in documentation/sy_factors.md.
    Steps:
        1) Panel: universe and ranking panel (load_sy_universe, build_sy_panel).
        2) Signals: anomalies (compute_sy_anomalies) and scores (compute_sy_scores), dated
           by the month at whose end they are known.
        3) Portfolios: 2x3 sorts of each month on the scores of the month before
           (assign_sy_portfolios).
        4) Return data: the monthly holdings with their me_lag1 weights
           (build_sy_return_data), and their daily rows with the monthly weight on every
           day of the month (build_daily_return_data).
        5) Factor returns (compute_sy_factor_returns), monthly and daily.
    Output:
        - <scores_path> [id, eom, mispricing_mgmt, mispricing_perf]
        - <monthly_factors_path> [excntry, eom, smb_sy, mgmt_sy, perf_sy]
        - <daily_factors_path> [excntry, date, smb_sy, mgmt_sy, perf_sy]
    """
    universe = load_sy_universe(paths)
    monthly_panel = build_sy_panel(universe)
    scores = compute_sy_scores(monthly_panel, compute_sy_anomalies(paths, universe))
    scores.select("id", "eom", "mispricing_mgmt", "mispricing_perf").write_parquet(scores_path)
    leg_assignments = assign_sy_portfolios(scores, monthly_panel)
    monthly_return_data = build_sy_return_data(leg_assignments, monthly_panel)
    del universe, monthly_panel, scores, leg_assignments
    compute_sy_factor_returns(monthly_return_data).rename({"date": "eom"}).write_parquet(
        monthly_factors_path
    )
    daily_return_data = build_daily_return_data(
        paths,
        monthly_return_data,
        pl.col("w_month"),
        label_cols=("mgmt_port", "perf_port", "smb_port"),
    )
    compute_sy_factor_returns(daily_return_data).write_parquet(daily_factors_path)
