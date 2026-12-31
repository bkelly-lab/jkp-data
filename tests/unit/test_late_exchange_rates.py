"""
Prices that arrive before their exchange rates (#409).

Runs gen_comp_dsf and gen_secd_data on raw Compustat-style tables in which the newest
price day has no exchange rate yet, and checks the other two readers of the rates that see
dates after the newest one: the monthly SECM prices and the accounting characteristics.
"""

import warnings
from datetime import date

import polars as pl
import pytest

from jkp.data import aux_functions as af
from jkp.data.aux_functions import (
    convert_raw_vars_to_usd,
    gen_comp_dsf,
    gen_fx1,
    gen_secd_data,
    gen_secm_data,
    warn_about_prices_without_fx,
)

PRICE_DAYS = [date(2027, 1, 6), date(2027, 1, 7), date(2027, 1, 8)]
DECIMAL = pl.Decimal(28, 8)


def _global_prices(currency: str | None, days: list[date], prcstd: int = 10) -> pl.DataFrame:
    """One share class of a foreign firm: 10 million shares at 100, 101, 102, ..."""
    n = len(days)
    prices = [100.0 + i for i in range(n)]
    return pl.DataFrame(
        {
            "gvkey": ["200001"] * n,
            "iid": ["01W"] * n,
            "datadate": days,
            "tpci": ["0"] * n,
            "exchg": [171] * n,
            "prcstd": [prcstd] * n,
            "curcdd": pl.Series([currency] * n, dtype=pl.String),
            "prccd": prices,
            "prchd": prices,
            "prcld": prices,
            "prcod": prices,
            "qunit": [1.0] * n,
            "ajexdi": [1.0] * n,
            "cshoc": [10e6] * n,
            "cshtrd": pl.Series([1000] * n, dtype=pl.Int64).cast(DECIMAL),
            "trfd": [1.0] * n,
            "curcddv": pl.Series([None] * n, dtype=pl.String),
            "div": pl.Series([None] * n, dtype=pl.Float64),
            "divd": pl.Series([None] * n, dtype=pl.Float64),
            "divsp": pl.Series([None] * n, dtype=pl.Float64),
        }
    )


@pytest.fixture
def run(test_paths, monkeypatch):
    """Write the raw tables, run the daily and monthly steps, return both outputs."""
    exchanges = pl.DataFrame({"exchg": [171], "excntry": ["DEU"], "exch_main": [1]})
    monkeypatch.setattr(af, "comp_exchanges", lambda paths: exchanges)

    def _run(
        currency: str | None,
        last_rate: date,
        days: list[date] = PRICE_DAYS,
        prcstd: int = 10,
        apply_correction: bool = False,
    ):
        raw, interim = test_paths.raw_tables_dir, test_paths.interim_dir
        (interim / "raw_data_dfs").mkdir(parents=True, exist_ok=True)
        prices = _global_prices(currency, days, prcstd)
        if apply_correction:
            # the correction drops the least traded security: this one, not the one under test
            illiquid = prices.with_columns(gvkey=pl.lit("200002"), cshtrd=pl.lit(1, DECIMAL))
            prices = pl.concat([prices, illiquid])
        prices.write_parquet(raw / "comp_g_secd.parquet")
        prices.drop("qunit").clear().write_parquet(raw / "comp_secd.parquet")
        pl.DataFrame(
            schema={
                "gvkey": pl.String,
                "datadate": pl.Date,
                "ddate": pl.Date,
                "csho_fund": pl.Float64,
                "ajex_fund": pl.Float64,
            }
        ).write_parquet(interim / "__firm_shares2.parquet")
        # GBP 1 = USD 1.25 = EUR 1.0 (= DEM 2.0 until its last quote)
        quote_days = pl.date_range(date(2027, 1, 4), last_rate, "1d", eager=True).to_list()
        rates = [
            ("GBP", cur, day, rate)
            for day in quote_days
            for cur, rate in [("USD", 1.25), ("EUR", 1.0)]
        ]
        rates.append(("GBP", "DEM", date(1998, 12, 31), 2.0))
        rates.append(("GBP", "USD", date(1998, 12, 31), 1.25))
        pl.DataFrame(
            rates,
            schema={
                "fromcurd": pl.String,
                "tocurd": pl.String,
                "datadate": pl.Date,
                "exratd": pl.Float64,
            },
            orient="row",
        ).write_parquet(raw / "comp_exrt_dly.parquet")
        gen_fx1(test_paths)
        gen_comp_dsf(test_paths, apply_correction=apply_correction)
        gen_secd_data(test_paths)
        daily = pl.read_parquet(interim / "__comp_dsf.parquet").sort("datadate")
        monthly = pl.read_parquet(interim / "secd_data.parquet")
        return daily, monthly

    return _run


@pytest.mark.unit
@pytest.mark.parametrize("apply_correction", [False, True])
@pytest.mark.parametrize(("currency", "fx"), [("EUR", 1.25), ("USD", 1.0)])
def test_newest_price_uses_the_last_known_rate(run, currency, fx, apply_correction):
    """
    Prices run to Friday, rates only to Thursday: Friday is converted at Thursday's rate.
    USD prices read the same table.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        daily, monthly = run(currency, PRICE_DAYS[-2], apply_correction=apply_correction)
    assert daily["prc"].to_list() == [100 * fx, 101 * fx, 102 * fx]
    assert daily["ri"].to_list() == [100 * fx, 101 * fx, 102 * fx]
    assert daily["me"].to_list() == [1000 * fx, 1010 * fx, 1020 * fx]
    # the month's row is the newest day, with a USD price, market equity and return index
    assert monthly.select("datadate", "prc", "me", "ri").rows() == [
        (PRICE_DAYS[-1], 102 * fx, 1020 * fx, 102 * fx)
    ]


@pytest.mark.unit
@pytest.mark.parametrize("apply_correction", [False, True])
def test_rate_older_than_the_limit_is_not_used_and_is_reported(run, apply_correction):
    """Rates stop on January 5: January 12 is the last day they cover."""
    days = [date(2027, 1, 12), date(2027, 1, 13)]
    message = r"in the 7 days to 2027-01-13: EUR: 1 rows, last rate 2027-01-05$"
    with pytest.warns(UserWarning, match=message):
        daily, _ = run("EUR", date(2027, 1, 5), days, apply_correction=apply_correction)
    assert daily["prc"].to_list() == [125.0, None]


@pytest.mark.unit
def test_usd_prices_do_not_depend_on_the_age_of_the_rates(run, monkeypatch):
    """The last rate is 26 days old. The dollar needs none, through the end of END_DATE's month."""
    monkeypatch.setattr(af, "END_DATE", date(2027, 1, 20))
    days = [date(2027, 1, 13), date(2027, 1, 31)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        daily, monthly = run("USD", date(2027, 1, 5), days)
    assert daily["prc"].to_list() == [100.0, 101.0]
    assert monthly["prc"].to_list() == [101.0]


@pytest.mark.unit
def test_replaced_currency_gets_no_rate(run):
    """The mark's last rate is from 1998, so 2027 prices in DEM stay unconverted."""
    with pytest.warns(UserWarning, match="DEM: 3 rows, last rate 1998-12-31$"):
        daily, _ = run("DEM", last_rate=PRICE_DAYS[-1])
    assert daily["prc"].to_list() == [None] * 3


@pytest.mark.unit
def test_currency_that_never_had_a_rate_is_reported_as_such(run):
    with pytest.warns(UserWarning, match="XXX: 3 rows, last rate none$"):
        run("XXX", last_rate=PRICE_DAYS[-1])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("currency", "prcstd"),
    [
        (None, 10),  # no currency code: no rate can apply, and the monthly file skips the row
        ("DEM", 5),  # price status the returns don't use
    ],
)
def test_prices_the_returns_never_use_are_not_reported(run, currency, prcstd):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        daily, monthly = run(currency, last_rate=PRICE_DAYS[-1], prcstd=prcstd)
    assert daily["prc"].to_list() == [None] * 3
    assert monthly.is_empty()


@pytest.mark.unit
def test_old_prices_without_a_rate_are_not_reported(run):
    """Only the newest 7 days are checked: January 1 is outside, January 2 inside."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        run("EUR", last_rate=date(2027, 1, 8), days=[date(2027, 1, 1), date(2027, 1, 8)])
    with pytest.warns(UserWarning, match="EUR: 1 rows"):
        run("EUR", last_rate=date(2027, 1, 8), days=[date(2027, 1, 2), date(2027, 1, 8)])


def _write_rates(test_paths, last_rate: date) -> None:
    (test_paths.interim_dir / "raw_data_dfs").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"curcdd": ["CAD", "USD"], "datadate": [last_rate] * 2, "fx": [0.75, 1.0]}
    ).write_parquet(test_paths.interim_dir / "raw_data_dfs" / "__fx1.parquet")


def _write_daily_file(test_paths, rows: list[tuple]) -> None:
    pl.DataFrame(
        rows,
        schema={
            "curcdd": pl.String,
            "datadate": pl.Date,
            "prcstd": pl.Int64,
            "prc_local": pl.Float64,
            "fx": pl.Float64,
        },
        orient="row",
    ).write_parquet(test_paths.interim_dir / "__comp_dsf.parquet")


@pytest.mark.unit
def test_warning_counts_the_rows_of_each_currency(test_paths):
    """Every price status the returns use counts; rows without a price don't, nor set the window."""
    _write_rates(test_paths, date(2027, 1, 5))
    day = date(2027, 1, 13)
    _write_daily_file(
        test_paths,
        [
            ("USD", day, 3, 10.0, None),
            ("USD", day, 4, 10.0, None),
            ("CAD", day, 10, 10.0, None),
            ("CAD", day, 10, None, None),
            ("CAD", day, 10, 10.0, 0.75),
            ("CAD", date(2027, 2, 13), 10, None, None),
        ],
    )
    message = "2027-01-13: CAD: 1 rows, last rate 2027-01-05; USD: 2 rows, last rate 2027-01-05$"
    with pytest.warns(UserWarning, match=message):
        warn_about_prices_without_fx(test_paths)


@pytest.mark.unit
def test_no_warning_without_prices(test_paths):
    _write_rates(test_paths, date(2027, 1, 5))
    _write_daily_file(test_paths, [])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warn_about_prices_without_fx(test_paths)


@pytest.mark.unit
def test_monthly_secm_price_uses_the_last_known_rate(test_paths):
    """A CAD month-end price and dividend are converted when the last rate is a day older."""
    _write_rates(test_paths, date(2027, 1, 30))
    text = {"gvkey": "001000", "iid": "01C", "tpci": "0", "curcdm": "CAD", "curcddvm": "CAD"}
    numbers = dict.fromkeys(["prccm", "prchm", "prclm"], 100.0) | {
        "ajexm": 1.0,
        "trfm": 1.0,
        "dvpsxm": 2.0,
        "cshom": 10e6,
        "csfsm": None,
        "cshoq": None,
        "cshtrm": 1000.0,
    }
    pl.DataFrame(
        [text | numbers | {"exchg": 7, "datadate": date(2027, 1, 31)}],
        schema_overrides=dict.fromkeys(numbers, pl.Float64),
    ).write_parquet(test_paths.raw_tables_dir / "comp_secm.parquet")
    pl.DataFrame(
        schema={
            "gvkey": pl.String,
            "ddate": pl.Date,
            "csho_fund": pl.Float64,
            "ajex_fund": pl.Float64,
        }
    ).write_parquet(test_paths.interim_dir / "__firm_shares2.parquet")
    gen_secm_data(test_paths)
    out = pl.read_parquet(test_paths.interim_dir / "secm_data.parquet")
    assert out.select("prc", "me", "ri", "div_tot").rows() == [(75.0, 750.0, 75.0, 1.5)]


@pytest.mark.unit
def test_accounting_values_at_month_end_do_not_depend_on_the_age_of_the_rates(
    test_paths, monkeypatch
):
    """
    The accounting characteristics are in USD by now but still read the USD rate at the
    month-end they apply to, here 29 days after the last rate, in a month that is not over.
    """
    monkeypatch.setattr(af, "END_DATE", date(2027, 2, 10))
    _write_rates(test_paths, date(2027, 1, 30))
    df = pl.LazyFrame(
        {"curcd": ["USD"] * 2, "public_date": [date(2027, 1, 31), date(2027, 2, 28)]}
    ).with_columns(pl.lit(5.0).alias(c) for c in ["assets", "sales", "book_equity", "net_income"])
    out = convert_raw_vars_to_usd(test_paths, df).sort("public_date").collect()
    assert out["fx"].to_list() == [1.0, 1.0]
    assert out["assets"].to_list() == [5.0, 5.0]
