"""
Unit tests for _jkp_annual_roe, the ex-US HXZ annual Roe: ni_x over the be_x reported
12 months earlier on acc_std_ann's monthly grid.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import _jkp_annual_roe


def _write_acc(path, rows):
    """acc_std_ann from report rows (gvkey, datadate, be_x, ni_x[, at_x]), on its monthly grid:
    one row per gvkey-month from the first to the last report, with source and the
    values on report months only, as in production."""
    reports = pl.DataFrame(
        {
            "gvkey": [r[0] for r in rows],
            "datadate": [r[1] for r in rows],
            "be_x": [r[2] for r in rows],
            "ni_x": [r[3] for r in rows],
            "at_x": [r[4] if len(r) > 4 else 100.0 for r in rows],
        },
        schema={
            "gvkey": pl.Utf8,
            "datadate": pl.Date,
            "be_x": pl.Float64,
            "ni_x": pl.Float64,
            "at_x": pl.Float64,
        },
    ).with_columns(
        source=pl.lit("GLOBAL"),
        **{c: pl.lit(0.0) for c in ("ebitda_x", "xint", "mib", "mibt", "mibn")},
    )
    (
        reports.group_by("gvkey")
        .agg(
            datadate=pl.date_ranges(
                pl.col("datadate").min().dt.month_start(),
                pl.col("datadate").max().dt.month_start(),
                "1mo",
            )
        )
        .explode("datadate")
        .with_columns(pl.col("datadate").dt.month_end(), curcd=pl.lit("USD"))
        .join(reports, on=["gvkey", "datadate"], how="left")
        .write_parquet(path)
    )


def test_jkp_annual_roe_uses_previous_be(test_paths):
    dates = [date(y, 12, 31) for y in range(2018, 2025)]
    be = [50.0, 100.0, None, 80.0, 40.0, -10.0, 60.0]
    ni = [5.0, 20.0, 30.0, 8.0, 4.0, 1.0, 6.0]
    _write_acc(
        test_paths.interim_dir / "acc_std_ann.parquet",
        [("002", d, b, n) for d, b, n in zip(dates, be, ni, strict=True)],
    )

    got = _jkp_annual_roe(test_paths).sort("datadate")["roe_a"].to_list()

    # Null for the first record, a missing lagged be_x (2021) and a previous be_x <= 0 (2024).
    assert [g is None for g in got] == [True, False, False, True, False, False, True]
    assert got[1] == pytest.approx(20.0 / 50.0)
    assert got[2] == pytest.approx(30.0 / 100.0)
    assert got[4] == pytest.approx(4.0 / 80.0)
    assert got[5] == pytest.approx(1.0 / 40.0)


def test_jkp_annual_roe_needs_report_12_months_earlier(test_paths):
    # 003: no 2020 report (gap). 004: fiscal year-end moves Dec -> Mar with a 15-month
    # year, then Mar 2021 -> Mar 2022. 005: a 3-month stub (Dec 2019 -> Mar 2020), then
    # Mar 2020 -> Mar 2021.
    keys = [
        ("003", date(2018, 12, 31)),
        ("003", date(2019, 12, 31)),
        ("003", date(2021, 12, 31)),
        ("004", date(2019, 12, 31)),
        ("004", date(2021, 3, 31)),
        ("004", date(2022, 3, 31)),
        ("005", date(2019, 12, 31)),
        ("005", date(2020, 3, 31)),
        ("005", date(2021, 3, 31)),
    ]
    _write_acc(
        test_paths.interim_dir / "acc_std_ann.parquet", [(g, d, 100.0, 10.0) for g, d in keys]
    )

    out = _jkp_annual_roe(test_paths).sort("gvkey", "datadate")

    # A gap year, a 15-month year and a 3-month stub all leave it null.
    assert out["roe_a"].to_list() == [
        None,
        pytest.approx(0.1),
        None,
        None,
        None,
        pytest.approx(0.1),
        None,
        None,
        pytest.approx(0.1),
    ]
