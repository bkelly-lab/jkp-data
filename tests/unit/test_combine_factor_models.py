"""Tests for combine_factor_models, the one factor file of every model."""

from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import combine_factor_models

_JAN, _FEB = date(2000, 1, 31), date(2000, 2, 29)


@pytest.mark.unit
class TestCombineFactorModels:
    def test_market_rows_and_left_joined_models(self, test_paths):
        """The market file sets the rows; a model without a row is null there, and a
        model row without a market row is dropped."""
        interim = test_paths.interim_dir
        pl.DataFrame(
            {
                "excntry": ["USA", "USA", "GBR"],
                "eom": [_JAN, _FEB, _JAN],
                "mkt_vw_exc": [0.01, 0.02, 0.03],
            }
        ).write_parquet(interim / "market.parquet")
        pl.DataFrame(
            {"excntry": ["USA", "GBR", "FRA"], "eom": [_JAN, _JAN, _JAN], "hml_ff": [0.1, 0.2, 0.3]}
        ).write_parquet(interim / "ff.parquet")
        pl.DataFrame({"excntry": ["USA"], "eom": [_FEB], "mgmt_sy": [0.5]}).write_parquet(
            interim / "sy.parquet"
        )

        combine_factor_models(
            test_paths,
            interim / "out.parquet",
            interim / "market.parquet",
            [interim / "ff.parquet", interim / "sy.parquet"],
            "eom",
        )
        out = pl.read_parquet(interim / "out.parquet")

        assert out.columns == ["excntry", "eom", "mktrf", "hml_ff", "mgmt_sy"]
        assert out.rows() == [
            ("GBR", _JAN, 0.03, 0.2, None),
            ("USA", _JAN, 0.01, 0.1, None),
            ("USA", _FEB, 0.02, None, 0.5),
        ]
