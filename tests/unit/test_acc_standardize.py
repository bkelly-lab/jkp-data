"""Tests for the within-source share growth step of ``standardized_accounting_data``."""

from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import add_csho_gr1


def _shares(rows: list[tuple], source: str) -> pl.LazyFrame:
    """Annual report rows (gvkey, datadate, fyear, csho_adj) of one source; csho_c_adj equals
    csho_adj."""
    return pl.LazyFrame(
        rows,
        schema={
            "gvkey": pl.String,
            "datadate": pl.Date,
            "fyear": pl.Int32,
            "csho_adj": pl.Float64,
        },
        orient="row",
    ).with_columns(source=pl.lit(source), csho_c_adj=pl.col("csho_adj"))


@pytest.mark.unit
class TestAddCshoGr1:
    def test_consecutive_years(self) -> None:
        df = _shares(
            [("001", date(2001, 12, 31), 2001, 110.0), ("001", date(2000, 12, 31), 2000, 100.0)],
            "NA",
        )
        out = add_csho_gr1(df).sort("datadate").collect()
        assert out.columns == ["gvkey", "datadate", "source", "csho_gr1", "csho_c_gr1"]
        assert out["csho_gr1"][0] is None
        assert out["csho_gr1"][1] == pytest.approx(0.1)

    def test_csho_c_gr1_uses_its_own_adjustment(self) -> None:
        """ajex records a 2-for-1 split that adjex_c does not: csho_gr1 sees no change,
        csho_c_gr1 a doubling."""
        df = _shares(
            [("001", date(2000, 12, 31), 2000, 100.0), ("001", date(2001, 12, 31), 2001, 100.0)],
            "NA",
        ).with_columns(csho_c_adj=pl.Series([100.0, 200.0]))
        out = add_csho_gr1(df).sort("datadate").collect()
        assert out["csho_gr1"].to_list() == [None, pytest.approx(0.0)]
        assert out["csho_c_gr1"].to_list() == [None, pytest.approx(1.0)]

    def test_gap_year_and_repeated_fyear_are_null(self) -> None:
        df = _shares(
            [
                ("001", date(2000, 12, 31), 2000, 100.0),
                ("001", date(2002, 12, 31), 2002, 120.0),
                ("001", date(2003, 6, 30), 2002, 130.0),
            ],
            "NA",
        )
        assert add_csho_gr1(df).collect()["csho_gr1"].to_list() == [None, None, None]

    def test_nonpositive_or_missing_shares_are_null(self) -> None:
        df = _shares(
            [
                ("001", date(2000, 12, 31), 2000, 0.0),
                ("001", date(2001, 12, 31), 2001, 100.0),
                ("001", date(2002, 12, 31), 2002, None),
                ("001", date(2003, 12, 31), 2003, 100.0),
                ("001", date(2004, 12, 31), 2004, -5.0),
            ],
            "NA",
        )
        assert add_csho_gr1(df).collect()["csho_gr1"].to_list() == [None] * 5

    def test_lag_stays_within_firm(self) -> None:
        df = _shares(
            [("001", date(2000, 12, 31), 2000, 100.0), ("002", date(2001, 12, 31), 2001, 50.0)],
            "NA",
        )
        assert add_csho_gr1(df).collect()["csho_gr1"].to_list() == [None, None]
