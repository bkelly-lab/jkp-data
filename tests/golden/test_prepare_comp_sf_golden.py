"""Golden and behavior tests for prepare_comp_sf().

Runs the whole Compustat security stage on the synthetic securities of
``prepare_comp_sf_inputs``. The golden tests compare comp_dsf and comp_msf with the committed
fixtures (pass ``--regen-golden`` to overwrite them), for sorted and for shuffled inputs. The
other tests state what each planted case must produce, so a regenerated golden cannot hide a
broken rule.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import pytest

from jkp.data.aux_functions import add_comp_returns, prepare_comp_sf
from jkp.data.paths import DataPaths
from tests.conftest import assert_series_equal
from tests.golden import prepare_comp_sf_inputs as inputs

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "prepare_comp_sf"
KEYS = ["gvkey", "iid", "datadate"]
# atol: a return of exactly zero may come out as 1e-17 when the arithmetic is reordered
TOLERANCE = {"rtol": 1e-9, "atol": 1e-12}

pytestmark = pytest.mark.regression

Outputs = dict[str, pl.DataFrame]


def _run(base_dir: Path, shuffle_seed: int | None = None, apply_correction: bool = True) -> Outputs:
    paths = DataPaths(base_dir=base_dir)
    inputs.write_all_inputs(paths, shuffle_seed=shuffle_seed)
    prepare_comp_sf(paths, "both", apply_correction=apply_correction)
    return {
        name: pl.read_parquet(paths.interim_dir / f"{name}.parquet").sort(KEYS)
        for name in ("comp_dsf", "comp_msf")
    }


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> Outputs:
    return _run(tmp_path_factory.mktemp("comp_sf"))


@pytest.fixture(scope="module")
def uncorrected(tmp_path_factory: pytest.TempPathFactory) -> Outputs:
    return _run(tmp_path_factory.mktemp("comp_sf_uncorrected"), apply_correction=False)


@pytest.fixture(scope="module")
def daily(outputs: Outputs) -> pl.DataFrame:
    return outputs["comp_dsf"]


@pytest.fixture(scope="module")
def monthly(outputs: Outputs) -> pl.DataFrame:
    return outputs["comp_msf"]


def _assert_frames_equal(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert actual.schema == expected.schema
    assert actual.select(KEYS).equals(expected.select(KEYS))
    for name in expected.columns:
        a, e = actual[name], expected[name]
        if a.dtype.is_numeric():
            assert_series_equal(a.cast(pl.Float64), e.cast(pl.Float64), **TOLERANCE)
        else:
            assert a.to_list() == e.to_list(), f"Column {name} differs"


def _of(df: pl.DataFrame, gvkey: str) -> pl.DataFrame:
    return df.filter(pl.col("gvkey") == gvkey)


def _on(df: pl.DataFrame, gvkey: str, day: date) -> dict[str, object]:
    return _of(df, gvkey).row(by_predicate=pl.col("datadate") == day, named=True)


@pytest.mark.parametrize("name", ["comp_dsf", "comp_msf"])
def test_matches_golden(name: str, outputs: Outputs, request: pytest.FixtureRequest) -> None:
    fixture_path = GOLDEN_DIR / f"{name}.parquet"
    if request.config.getoption("--regen-golden"):
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        outputs[name].write_parquet(fixture_path)
        pytest.skip(f"Regenerated {fixture_path}")
    _assert_frames_equal(outputs[name], pl.read_parquet(fixture_path).sort(KEYS))


@pytest.mark.parametrize("name", ["comp_dsf", "comp_msf"])
def test_matches_golden_without_correction(
    name: str, uncorrected: Outputs, request: pytest.FixtureRequest
) -> None:
    fixture_path = GOLDEN_DIR / f"{name}_uncorrected.parquet"
    if request.config.getoption("--regen-golden"):
        uncorrected[name].write_parquet(fixture_path)
        pytest.skip(f"Regenerated {fixture_path}")
    _assert_frames_equal(uncorrected[name], pl.read_parquet(fixture_path).sort(KEYS))


def test_correction_changes_the_output(outputs: Outputs, uncorrected: Outputs) -> None:
    assert inputs.LOW_VOLUME in set(uncorrected["comp_dsf"]["gvkey"])
    assert inputs.LOW_VOLUME not in set(outputs["comp_dsf"]["gvkey"])


def test_output_is_sorted_and_repeated_lookup_key_stops_the_build(tmp_path: Path) -> None:
    paths = DataPaths(base_dir=tmp_path)
    inputs.write_all_inputs(paths, shuffle_seed=7)
    prepare_comp_sf(paths, "both")
    for name in ("comp_dsf", "comp_msf"):
        df = pl.read_parquet(paths.interim_dir / f"{name}.parquet")
        assert df.select(KEYS).equals(df.select(KEYS).sort(KEYS))

    sec_info = paths.interim_dir / "raw_data_dfs" / "__sec_info.parquet"
    df = pl.read_parquet(sec_info)
    pl.concat([df, df]).write_parquet(sec_info)
    with pytest.raises(duckdb.ConstraintException):
        add_comp_returns(paths, "m")


def test_input_row_order_does_not_matter(outputs: Outputs, tmp_path: Path) -> None:
    shuffled = _run(tmp_path, shuffle_seed=7)
    for name, expected in outputs.items():
        _assert_frames_equal(shuffled[name], expected)


def test_one_row_per_security_date(outputs: Outputs) -> None:
    for df in outputs.values():
        assert not df.select(KEYS).is_duplicated().any()


def test_removed_securities(daily: pl.DataFrame, monthly: pl.DataFrame) -> None:
    planted = {
        v for k, v in vars(inputs).items() if k.isupper() and str(v)[:2] in {"91", "92", "93"}
    }
    assert planted - set(daily["gvkey"]) == {inputs.LOW_VOLUME, inputs.SECM_ONLY}
    assert planted - set(monthly["gvkey"]) == {inputs.LOW_VOLUME}


def test_nasdaq_volume_divisors(daily: pl.DataFrame) -> None:
    raw = _of(inputs.build_inputs()["raw/raw_tables/comp_secd"], inputs.NASDAQ)
    ratio = (
        raw.select("datadate", raw=pl.col("cshtrd").cast(pl.Float64))
        .join(_of(daily, inputs.NASDAQ), on="datadate")
        .select("datadate", ratio=pl.col("raw") / pl.col("cshtrd").cast(pl.Float64))
        .with_columns(
            expected=pl.when(pl.col("datadate") < date(2001, 2, 1))
            .then(2.0)
            .when(pl.col("datadate") <= date(2001, 12, 31))
            .then(1.8)
            .when(pl.col("datadate") <= date(2003, 12, 31))
            .then(1.6)
            .otherwise(1.0)
        )
    )
    assert ratio["expected"].n_unique() == 4
    assert ((ratio["ratio"] - ratio["expected"]).abs() < 1e-6).all()


def test_missing_trfd(daily: pl.DataFrame) -> None:
    """Without trfd, a security that never pays a dividend has returns and a payer has none."""
    assert _of(daily, inputs.SPLIT)["ret"].null_count() == 1
    assert _of(daily, inputs.PAYER_WITHOUT_TRFD)["ret"].null_count() == (
        _of(daily, inputs.PAYER_WITHOUT_TRFD).height
    )


def test_currency_switch_uses_usd_return(daily: pl.DataFrame) -> None:
    switch = _on(daily, inputs.CURRENCY_SWITCH, date(2002, 2, 1))
    assert switch["ret_local"] == pytest.approx(switch["ret"])
    before = _on(daily, inputs.CURRENCY_SWITCH, date(2002, 1, 31))
    assert before["ret_local"] != pytest.approx(before["ret"])


def test_shares_from_reports(daily: pl.DataFrame) -> None:
    def shares(gvkey: str, day: date) -> object:
        return _on(daily, gvkey, day)["cshoc"]

    # 20 million shares at a report adjustment factor of 2 are 40 million today
    assert shares(inputs.SHARES_FROM_REPORTS, date(2001, 12, 28)) == pytest.approx(40.0)
    assert shares(inputs.SHARES_FROM_REPORTS, date(2001, 12, 31)) == pytest.approx(41.0)
    assert shares(inputs.SHARES_EXPIRED, date(2001, 12, 28)) == pytest.approx(40.0)
    assert shares(inputs.SHARES_EXPIRED, date(2001, 12, 31)) is None


@pytest.mark.parametrize(
    ("gvkey", "delisting_return"),
    [(inputs.DELISTED_BAD, -0.3), (inputs.DELISTED_MERGER, 0.0)],
)
def test_delisting(gvkey: str, delisting_return: float, daily: pl.DataFrame) -> None:
    """The delisting return is compounded on the last day with a price change; the stale
    prices after it are dropped."""
    last_two = _of(daily, gvkey).tail(2)
    assert last_two["datadate"][1] == date(2002, 3, 13)
    price_return = last_two["prc"][1] / last_two["prc"][0] - 1
    assert last_two["ret"][1] == pytest.approx((1 + price_return) * (1 + delisting_return) - 1)


def test_monthly_row_is_last_valid_price(monthly: pl.DataFrame) -> None:
    dates = _of(monthly, inputs.PRICE_STATUS)["datadate"].to_list()
    assert dates[-3:] == [date(2002, 3, 28), date(2002, 4, 30), date(2002, 5, 28)]


def test_decimal_errors_and_huge_returns(daily: pl.DataFrame) -> None:
    assert _of(daily, inputs.DECIMAL_ERROR)["ret"].abs().max() < 0.05
    assert _of(daily, inputs.SPLIT)["ret"].abs().max() < 0.05
    assert _on(daily, inputs.HUGE_RETURN, date(2002, 2, 13))["ret"] is None
    assert _of(daily, inputs.HUGE_RETURN)["prc"].max() > 200


def test_missing_month_shows_in_return_lag(monthly: pl.DataFrame) -> None:
    lags = _of(monthly, inputs.MISSING_MONTH)["ret_lag_dif"].to_list()
    assert lags == [None, 1, 1, 2, 1, 1, 1]


def test_primary_issue(daily: pl.DataFrame) -> None:
    issues = _of(daily, inputs.TWO_ISSUES)

    def primary(day: date) -> list[int]:
        return issues.filter(pl.col("datadate") == day).sort("iid")["primary_sec"].to_list()

    assert primary(date(2002, 1, 14)) == [1, 0]
    assert primary(date(2002, 1, 15)) == [1, 1]  # both history records apply
    assert primary(date(2002, 2, 1)) == [0, 1]
    # a history record overrides the header
    assert _on(daily, inputs.DIVIDENDS, date(2002, 3, 28))["primary_sec"] == 1
    assert _on(daily, inputs.DIVIDENDS, date(2002, 4, 1))["primary_sec"] == 0


def test_exchange_in_several_countries_is_not_main(daily: pl.DataFrame) -> None:
    row = _on(daily, inputs.SEVERAL_COUNTRIES, date(2002, 1, 15))
    assert (row["excntry"], row["exch_main"]) == ("multi national", 0)


def test_low_market_value_cuts_later_months(daily: pl.DataFrame, monthly: pl.DataFrame) -> None:
    for df in (daily, monthly):
        assert _of(df, inputs.LOW_MARKET_VALUE)["datadate"].max() == date(2002, 1, 31)


def test_shares_jump_is_scaled_down(daily: pl.DataFrame) -> None:
    shares = _of(daily, inputs.SHARES_JUMP)["cshoc"]
    assert shares.min() == pytest.approx(50.0)
    assert shares.max() == pytest.approx(50.0)


def test_security_in_both_files(daily: pl.DataFrame) -> None:
    """Which file's row is kept, read from the price: the North America price is 2% higher."""
    g = _of(inputs.build_inputs()["raw/raw_tables/comp_g_secd"], inputs.BOTH_FILES)
    kept = (
        _of(daily, inputs.BOTH_FILES)
        .join(g.select("datadate", pl.col("prccd").cast(pl.Float64)), on="datadate")
        .select(
            month=pl.col("datadate").dt.strftime("%Y-%m"),
            source=pl.when(pl.col("prc") / pl.col("prccd") > 1.01)
            .then(pl.lit("NA"))
            .otherwise(pl.lit("Global")),
        )
        .unique()
        .sort("month")
    )
    assert kept.rows() == [
        ("2001-10", "Global"),  # higher prcstd
        ("2001-11", "Global"),
        ("2001-12", "Global"),  # main exchange
        ("2002-01", "Global"),
        ("2002-02", "NA"),  # higher dollar volume
        ("2002-03", "NA"),
        ("2002-04", "Global"),  # valid price
        ("2002-05", "Global"),
    ]


def test_same_row_in_both_files_is_kept_once(tmp_path: Path) -> None:
    """A row that is identical in both files comes out once, with the Global quotation unit."""
    paths = DataPaths(base_dir=tmp_path)
    inputs.write_all_inputs(paths)
    na, g = (paths.raw_tables_dir / f"comp_{name}.parquet" for name in ("secd", "g_secd"))
    copied = _of(pl.read_parquet(na), inputs.SPLIT)
    pl.concat(
        [pl.read_parquet(g), copied.drop("adrrc").with_columns(qunit=pl.lit(1))],
        how="diagonal_relaxed",
    ).write_parquet(g)
    prepare_comp_sf(paths, "d", apply_correction=False)
    merged = _of(pl.read_parquet(paths.interim_dir / "__comp_dsf.parquet"), inputs.SPLIT)
    assert sorted(merged["datadate"]) == sorted(copied["datadate"])
    assert (merged["qunit"] == 1).all()


def test_monthly_sources(daily: pl.DataFrame, monthly: pl.DataFrame) -> None:
    """comp_secm fills only the months without daily data; its share fallbacks apply in order."""
    prices = dict(_of(monthly, inputs.DIVIDENDS).select("eom", "prc_local").iter_rows())
    from_secm = [prices[date(2001, m, d)] for m, d in [(6, 30), (7, 31), (8, 31), (9, 30)]]
    assert from_secm == pytest.approx([20.0, 20.37, 20.74, 21.11])
    october = date(2001, 10, 31)
    assert prices[october] == pytest.approx(_on(daily, inputs.DIVIDENDS, october)["prc_local"])
    assert prices[october] != pytest.approx(21.48)  # the comp_secm price of that month
    shares = _of(monthly, inputs.SECM_ONLY)["cshoc"].to_list()
    assert shares == pytest.approx([50.0, 50.0, 51.0, 51.0, 52.0, 52.0, 53.0, 53.0])


def test_excess_return_rates(monthly: pl.DataFrame) -> None:
    """The T-bill return, then the Fama-French rate where it is missing, then null."""
    rate = _of(monthly, inputs.SPLIT).select("eom", rate=pl.col("ret") - pl.col("ret_exc"))
    by_month = dict(rate.iter_rows())
    assert by_month[date(2002, 2, 28)] == pytest.approx(0.00215)
    assert by_month[date(2002, 3, 31)] == pytest.approx(0.00316)
    assert by_month[date(2002, 5, 31)] is None


def test_overnight_and_intraday_compound_to_the_return(daily: pl.DataFrame) -> None:
    for suffix in ("", "_local"):
        overnight, intraday = f"ret_overnight{suffix}", f"ret_intraday{suffix}"
        rows = daily.drop_nulls([overnight, f"ret{suffix}"])
        gap = (1 + rows[overnight]) * (1 + rows[intraday]) - (1 + rows[f"ret{suffix}"])
        assert gap.abs().max() < 1e-12
    # an opening price of zero counts as missing
    assert _on(daily, inputs.PRICE_STATUS, date(2002, 1, 15))["ret_intraday"] is None


def test_currency_without_fx_rate(daily: pl.DataFrame) -> None:
    rows = _of(daily, inputs.NO_FX)
    assert rows.height > 0
    assert rows["prc"].is_null().all()
    assert rows["ret"].is_null().all()
