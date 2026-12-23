"""Synthetic inputs for ``prepare_comp_sf``.

Used by ``tests/golden/generate_prepare_comp_sf_golden.py`` and
``tests/golden/test_prepare_comp_sf_golden.py``. All values are invented; none come from
WRDS. Column types are those of the real Compustat files.

Each security plants one case, named by the constants below. Unless its case says otherwise
a security trades on every business day from October 2001 to May 2002, near 20 per share
with 50 million shares, so the Compustat correction leaves it alone.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from jkp.data.paths import DataPaths

# North America file (comp_secd)
DIVIDENDS = "910001"  # pays dividends; June to December 2001 are also in comp_secm
NASDAQ = "910002"  # exchg 14, December 2000 to February 2004: each volume divisor
PAYER_WITHOUT_TRFD = "910003"  # pays a dividend but trfd is missing: no return
CURRENCY_SWITCH = "910004"  # CAD to USD in February 2002; dividends always in USD
SHARES_FROM_REPORTS = "910005"  # cshoc missing: taken from the firm's reports
SHARES_EXPIRED = "910006"  # as above, but the only report expires on 30 December 2001
DELISTED_BAD = "910007"  # delisted for bankruptcy (dlrsni 02), then stale prices
DELISTED_MERGER = "910008"  # delisted by merger (dlrsni 01), then stale prices
PRICE_STATUS = "910009"  # invalid prices, some of them on the last days of a month
DECIMAL_ERROR = "910010"  # one price ten times too high, three a hundred times too high
SPLIT = "910011"  # 2-for-1 split in February 2002
LOW_VOLUME = "910012"  # lowest dollar volume of all: removed by the correction
HUGE_RETURN = "910013"  # price rises 15-fold in one day: that return is set to null
SECM_ONLY = "910014"  # only in comp_secm; shares come from each fallback in turn
# Global file (comp_g_secd)
QUOTED_IN_PENCE = "920001"  # GBP with qunit 100; pays dividends
MISSING_MONTH = "920002"  # JPY, never pays a dividend, does not trade in January 2002
TWO_ISSUES = "920003"  # 01W and 02W; the primary issue changes, with an overlap
SEVERAL_COUNTRIES = "920004"  # its exchange maps to two countries: not a main exchange
LOW_MARKET_VALUE = "920005"  # below $1M from January 2002: later months are removed
SHARES_JUMP = "920006"  # shares reported ten times too high from February 2002 on
NO_FX = "920007"  # currency without an exchange rate
# Both files, with different values on the same dates
BOTH_FILES = "930001"

START, END = date(2001, 10, 1), date(2002, 5, 31)

_KEYS = {"gvkey": pl.String, "iid": pl.String, "datadate": pl.Date}
_DAILY = {
    **_KEYS,
    "tpci": pl.String,
    "exchg": pl.Int32,
    "prcstd": pl.Int32,
    "curcdd": pl.String,
    "prccd": pl.Decimal(28, 8),
    "prchd": pl.Decimal(28, 8),
    "prcld": pl.Decimal(28, 8),
    "prcod": pl.Decimal(28, 8),
    "ajexdi": pl.Decimal(18, 8),
    "cshoc": pl.Decimal(19, 0),
    "cshtrd": pl.Decimal(28, 8),
    "trfd": pl.Float64,
    "curcddv": pl.String,
    "div": pl.Decimal(16, 4),
    "divd": pl.Decimal(16, 4),
    "divsp": pl.Decimal(16, 4),
}
SCHEMA_SECD = {**_DAILY, "adrrc": pl.Decimal(18, 4)}
SCHEMA_G_SECD = {**_DAILY, "qunit": pl.Decimal(16, 4)}
SCHEMA_SECM = {
    **_KEYS,
    "tpci": pl.String,
    "exchg": pl.Int32,
    "curcdm": pl.String,
    "prccm": pl.Decimal(19, 4),
    "prchm": pl.Decimal(19, 4),
    "prclm": pl.Decimal(19, 4),
    "ajexm": pl.Decimal(18, 8),
    "cshom": pl.Decimal(19, 0),
    "csfsm": pl.Decimal(19, 4),
    "cshoq": pl.Decimal(18, 4),
    "cshtrm": pl.Decimal(19, 4),
    "trfm": pl.Decimal(23, 4),
    "curcddvm": pl.String,
    "dvpsxm": pl.Decimal(19, 4),
}

_datadate = pl.col("datadate")


def _daily(
    gvkey: str,
    *,
    iid: str = "01",
    exchg: int = 11,
    curcdd: str = "USD",
    prc: float = 20.0,
    dividends: bool = False,
    start: date = START,
    end: date = END,
    every: int = 1,
) -> pl.DataFrame:
    """Daily rows of one security, on every ``every``-th business day; the price is a random
    walk seeded by gvkey and iid. Payers pay on the first trading day of each quarter."""
    dates = (
        pl.date_range(start, end, "1d", eager=True)
        .alias("datadate")
        .to_frame()
        .filter(_datadate.dt.weekday() <= 5)
        .gather_every(every)
    )
    rng = np.random.default_rng(int(gvkey) * 10 + int(iid[:2]))
    n = dates.height
    close = np.round(prc * np.cumprod(1 + np.clip(rng.normal(0, 0.01, n), -0.02, 0.02)), 4)
    pays = (
        _datadate.dt.month().is_in([1, 4, 7, 10])
        & (_datadate.dt.month() != _datadate.dt.month().shift(1)).fill_null(False)
        if dividends
        else pl.lit(False)
    )
    return dates.with_columns(
        gvkey=pl.lit(gvkey),
        iid=pl.lit(iid),
        tpci=pl.lit("0"),
        exchg=pl.lit(exchg),
        prcstd=pl.lit(10),
        curcdd=pl.lit(curcdd),
        prccd=pl.Series(close),
        prchd=pl.Series(np.round(close * 1.01, 4)),
        prcld=pl.Series(np.round(close * 0.99, 4)),
        prcod=pl.Series(np.round(close * (1 + rng.uniform(-0.005, 0.005, n)), 4)),
        ajexdi=pl.lit(1.0),
        cshoc=pl.lit(50_000_000),
        cshtrd=pl.Series(rng.integers(10_000, 90_000, n)),
        trfd=1.01 ** pays.cast(pl.Int32).cum_sum() if dividends else pl.lit(None),
        curcddv=pl.when(pays).then(pl.lit(curcdd)),
        div=pl.when(pays).then(0.25),
        divd=pl.when(pays).then(0.20),
        divsp=pl.when(pays).then(0.05),
        adrrc=pl.lit(None),
        qunit=pl.lit(1.0),
    )


def _scale(cols: list[str], by: float, when: pl.Expr) -> list[pl.Expr]:
    return [pl.when(when).then(pl.col(c) * by).otherwise(pl.col(c)).alias(c) for c in cols]


_PRICES = ["prccd", "prchd", "prcld", "prcod"]


def _stale_after(df: pl.DataFrame, last_trade: date) -> pl.DataFrame:
    """Repeat the last traded price on every later day."""
    return df.with_columns(
        pl.when(_datadate <= last_trade).then(pl.col(c)).forward_fill().alias(c) for c in _PRICES
    )


def _both_files() -> tuple[pl.DataFrame, pl.DataFrame]:
    """North America and Global rows of BOTH_FILES. The North America price is 2% higher, so
    the output shows which row was kept. The rows of a date differ in, by period:
    October to November: prcstd; December to January: main exchange; February to March:
    dollar volume; April to May: whether the price is valid."""
    g = _daily(BOTH_FILES, exchg=194)
    by_status = _datadate < date(2001, 12, 1)
    by_exchange = _datadate.is_between(date(2001, 12, 1), date(2002, 1, 31))
    by_validity = _datadate >= date(2002, 4, 1)
    na = g.with_columns(
        *_scale(_PRICES, 1.02, pl.lit(True)),
        prcstd=pl.when(by_status).then(4).when(by_validity).then(5).otherwise(10),
        exchg=pl.when(by_exchange).then(15).otherwise(194),
        cshtrd=pl.col("cshtrd") * 2,
    )
    return na, g.with_columns(prcstd=pl.when(by_validity).then(3).otherwise(10))


def _north_america() -> pl.DataFrame:
    feb = _datadate >= date(2002, 2, 1)
    price_status = _daily(PRICE_STATUS).with_columns(
        prcstd=pl.when(_datadate >= date(2002, 5, 29))
        .then(5)
        .when(_datadate.dt.day() == 10)
        .then(3)
        .when(_datadate.dt.day() == 11)
        .then(4)
        .otherwise(10),
        prccd=pl.when(_datadate != date(2002, 3, 29)).then("prccd"),
        prcod=pl.when(_datadate.dt.day() == 15).then(0.0).otherwise("prcod"),
    )
    return pl.concat(
        [
            _daily(DIVIDENDS, dividends=True),
            _daily(NASDAQ, exchg=14, start=date(2000, 12, 1), end=date(2004, 2, 27), every=5),
            _daily(PAYER_WITHOUT_TRFD, dividends=True).with_columns(trfd=pl.lit(None)),
            _daily(CURRENCY_SWITCH, iid="01C", exchg=7, dividends=True).with_columns(
                *_scale(_PRICES, 1.6, ~feb),
                curcdd=pl.when(feb).then(pl.lit("USD")).otherwise(pl.lit("CAD")),
            ),
            _daily(SHARES_FROM_REPORTS).with_columns(cshoc=pl.lit(None)),
            _daily(SHARES_EXPIRED).with_columns(cshoc=pl.lit(None)),
            _stale_after(_daily(DELISTED_BAD), date(2002, 3, 13)),
            _stale_after(_daily(DELISTED_MERGER), date(2002, 3, 13)),
            price_status,
            _daily(DECIMAL_ERROR).with_columns(
                pl.when(_datadate == date(2001, 12, 12))
                .then(pl.col("prccd") * 10)
                .when(_datadate.is_between(date(2002, 2, 12), date(2002, 2, 14)))
                .then(pl.col("prccd") * 100)
                .otherwise("prccd")
                .alias("prccd")
            ),
            _daily(SPLIT).with_columns(
                *_scale(_PRICES, 0.5, feb),
                *_scale(["cshoc"], 2, feb),
                ajexdi=pl.when(feb).then(1.0).otherwise(2.0),
            ),
            _daily(LOW_VOLUME).with_columns(cshtrd=pl.lit(1)),
            _daily(HUGE_RETURN).with_columns(_scale(_PRICES, 15, _datadate >= date(2002, 2, 13))),
            _both_files()[0],
        ],
        how="vertical_relaxed",
    )


def _global() -> pl.DataFrame:
    return pl.concat(
        [
            _daily(QUOTED_IN_PENCE, iid="01W", exchg=194, curcdd="GBP", dividends=True)
            .with_columns(_scale(_PRICES, 100, pl.lit(True)))
            .with_columns(qunit=pl.lit(100.0)),
            _daily(MISSING_MONTH, iid="01W", exchg=264, curcdd="JPY", prc=2000.0).filter(
                _datadate.dt.month() != 1
            ),
            _daily(TWO_ISSUES, iid="01W", exchg=194, curcdd="GBP"),
            _daily(TWO_ISSUES, iid="02W", exchg=194, curcdd="GBP"),
            _daily(SEVERAL_COUNTRIES, iid="01W", exchg=999, curcdd="GBP"),
            _daily(LOW_MARKET_VALUE, iid="01W", exchg=194, curcdd="GBP", prc=1.0).with_columns(
                *_scale(_PRICES, 0.1, _datadate >= date(2002, 1, 15)), cshoc=pl.lit(5_000_000)
            ),
            _daily(SHARES_JUMP, iid="01W", exchg=194, curcdd="GBP").with_columns(
                _scale(["cshoc"], 10, _datadate >= date(2002, 2, 13))
            ),
            _daily(NO_FX, iid="01W", exchg=194, curcdd="ZZZ"),
            _both_files()[1],
        ],
        how="vertical_relaxed",
    )


def _monthly_na() -> pl.DataFrame:
    """comp_secm rows of DIVIDENDS and SECM_ONLY."""

    def months(gvkey: str, exchg: int, first: date, last: date) -> pl.DataFrame:
        dates = pl.date_range(first, last, "1mo", eager=True).dt.month_end().alias("datadate")
        n = len(dates)
        close = np.round(20 + np.arange(n) * 0.37, 4)
        return dates.to_frame().with_columns(
            gvkey=pl.lit(gvkey),
            iid=pl.lit("01"),
            tpci=pl.lit("0"),
            exchg=pl.lit(exchg),
            curcdm=pl.lit("USD"),
            prccm=pl.Series(close),
            prchm=pl.Series(close + 1),
            prclm=pl.Series(close - 1),
            ajexm=pl.lit(1.0),
            cshom=pl.lit(50_000_000),
            csfsm=pl.lit(None),
            cshoq=pl.lit(None),
            cshtrm=pl.Series(np.arange(n) * 1_000 + 700_000),
            trfm=pl.lit(1.0),
            curcddvm=pl.lit("CAD"),
            dvpsxm=pl.lit(0.1),
        )

    row = pl.int_range(pl.len())
    secm_only = months(SECM_ONLY, 14, START, END).with_columns(
        cshom=pl.when(row < 2).then("cshom"),
        csfsm=pl.when(row.is_between(2, 3)).then(51_000.0),
        cshoq=pl.when(row.is_between(4, 5)).then(52.0),
    )
    return pl.concat(
        [months(DIVIDENDS, 11, date(2001, 6, 1), date(2001, 12, 1)), secm_only],
        how="vertical_relaxed",
    )


def build_inputs() -> dict[str, pl.DataFrame]:
    """Every file ``prepare_comp_sf`` reads, keyed by its path below the data directory."""
    secd = _north_america().select(pl.col(c).cast(t) for c, t in SCHEMA_SECD.items())
    g_secd = _global().select(pl.col(c).cast(t) for c, t in SCHEMA_G_SECD.items())
    secm = _monthly_na().select(pl.col(c).cast(t) for c, t in SCHEMA_SECM.items())

    month_ends = pl.date_range(date(2000, 11, 1), date(2004, 3, 1), "1mo", eager=True)
    month_ends = month_ends.dt.month_end()
    k = np.arange(len(month_ends))
    # USD needs rows too: compustat_fx carries a rate forward only up to a later one
    fx = pl.concat(
        pl.DataFrame({"datadate": month_ends, "fx": level * (1 + wave * np.sin(k))}).select(
            curcdd=pl.lit(currency), datadate="datadate", fx="fx"
        )
        for currency, level, wave in [
            ("USD", 1.0, 0.0),
            ("CAD", 0.625, 0.01),
            ("GBP", 1.45, 0.01),
            ("JPY", 0.008, 0.01),
        ]
    )
    # The T-bill return is missing from March 2002 on: March and April use the
    # Fama-French rate, and May has neither
    rates = pl.DataFrame({"date": month_ends, "k": k})
    t30 = rates.filter(~pl.col("date").is_between(date(2002, 3, 1), END))
    rf = rates.filter(~pl.col("date").is_between(date(2002, 5, 1), END))

    securities = (
        pl.concat([secd.select("gvkey", "iid"), g_secd.select("gvkey", "iid")])
        .vstack(secm.select("gvkey", "iid"))
        .unique()
        .sort("gvkey", "iid")
    )
    delisting_reason = {DELISTED_BAD: "02", DELISTED_MERGER: "01"}

    def history(region: str, rows: list[tuple]) -> pl.DataFrame:
        schema = {
            "gvkey": pl.String,
            region: pl.String,
            "effdate": pl.Date,
            "thrudate": pl.Date,
        }
        return pl.DataFrame(rows, schema=schema, orient="row")

    raw, dfs = "raw/raw_tables", "interim/raw_data_dfs"
    return {
        f"{raw}/comp_secd": secd,
        f"{raw}/comp_g_secd": g_secd,
        f"{raw}/comp_secm": secm,
        f"{dfs}/__fx1": fx,
        f"{dfs}/__firm_shares1": pl.DataFrame(
            [
                (SHARES_FROM_REPORTS, date(2001, 9, 30), 20.0, 2.0),
                (SHARES_FROM_REPORTS, date(2001, 12, 31), 41.0, 1.0),
                (SHARES_FROM_REPORTS, date(2002, 3, 31), 42.0, 1.0),
                (SHARES_EXPIRED, date(2000, 12, 31), 40.0, 1.0),
                (SECM_ONLY, date(2002, 3, 31), 53.0, 1.0),
            ],
            schema={
                "gvkey": pl.String,
                "datadate": pl.Date,
                "csho_fund": pl.Decimal(18, 4),
                "ajex_fund": pl.Decimal(24, 12),
            },
            orient="row",
        ),
        f"{dfs}/crsp_mcti_t30ret": t30.select(
            caldt="date", t30ret=(0.002 + 0.00001 * pl.col("k")).cast(pl.Decimal(10, 6))
        ),
        f"{dfs}/ff_factors_monthly": rf.select(
            date="date", rf=(0.003 + 0.00001 * pl.col("k")).cast(pl.Decimal(7, 5))
        ),
        f"{dfs}/__sec_info": securities.with_columns(
            dlrsni=pl.col("gvkey").replace_strict(
                delisting_reason, default=None, return_dtype=pl.String
            )
        ).select(
            "gvkey",
            "iid",
            secstat=pl.when(pl.col("dlrsni").is_null()).then(pl.lit("A")).otherwise(pl.lit("I")),
            dlrsni="dlrsni",
        ),
        f"{dfs}/__header": securities.select("gvkey")
        .unique()
        .sort("gvkey")
        .with_columns(prirow=pl.lit("01W"), priusa=pl.lit("01"), prican=pl.lit("01C")),
        f"{dfs}/__prihistrow": history(
            "prihistrow",
            [
                (TWO_ISSUES, "01W", date(2001, 1, 1), date(2002, 1, 31)),
                (TWO_ISSUES, "02W", date(2002, 1, 15), None),
            ],
        ),
        f"{dfs}/__prihistusa": history(
            "prihistusa", [(DIVIDENDS, "02", date(2002, 4, 1), date(2002, 4, 30))]
        ),
        f"{dfs}/__prihistcan": history("prihistcan", []),
        f"{dfs}/__ex_country1": pl.DataFrame(
            [
                (7, "CAN"),
                (11, "USA"),
                (14, "USA"),
                (15, "USA"),
                (194, "GBR"),
                (264, "JPN"),
                (999, "DEU"),
                (999, "FRA"),
            ],
            schema={"exchg": pl.Int32, "excntry": pl.String},
            orient="row",
        ),
        f"{dfs}/comp_r_ex_codes": pl.DataFrame(
            [(f"Exchange {c}", c) for c in (7, 11, 14, 15, 194, 264, 999)],
            schema={"exchgdesc": pl.String, "exchgcd": pl.Int32},
            orient="row",
        ),
    }


def write_all_inputs(paths: DataPaths, *, shuffle_seed: int | None = None) -> None:
    """Write every input file, with its rows in random order when shuffle_seed is given."""
    for name, df in build_inputs().items():
        out = paths.base_dir / f"{name}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        if shuffle_seed is not None:
            df = df.sample(fraction=1.0, shuffle=True, seed=shuffle_seed)
        df.write_parquet(out)
