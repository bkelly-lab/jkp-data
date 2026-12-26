"""Old against new code for compound_overnight_intraday, which moved from Polars to DuckDB."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jkp.data.aux_functions import compound_overnight_intraday
from jkp.data.paths import DataPaths

RETURN_COLS = ["ret_intraday", "ret_overnight", "ret_intraday_local", "ret_overnight_local"]


def _legacy_compound(interim_dir: Path) -> pl.DataFrame:
    """The Polars version, returning the table instead of overwriting __msf_world.parquet."""
    monthly_oi = (
        pl.scan_parquet(interim_dir / "world_dsf.parquet")
        .group_by(["id", "eom"])
        .agg(
            pl.when(pl.col(c).is_null().any())
            .then(None)
            .otherwise((pl.col(c) + 1).product() - 1)
            .alias(c)
            for c in RETURN_COLS
        )
    )
    return (
        pl.scan_parquet(interim_dir / "__msf_world.parquet")
        .join(monthly_oi, on=["id", "eom"], how="left")
        .sort(["id", "eom"])
        .with_columns(
            pl.when(pl.col("ret_lag_dif").shift(-1).over("id") == 1)
            .then(pl.col(c).shift(-1).over("id"))
            .otherwise(None)
            .alias(f"{c}_lead1m")
            for c in RETURN_COLS
        )
        .collect()
    )


def _write_inputs(interim_dir: Path) -> None:
    """30 stocks over 24 months: some missing returns, and stock-months missing from either file."""
    rng = np.random.default_rng(0)
    months = pl.date_range(date(2019, 1, 1), date(2020, 12, 1), "1mo", eager=True).dt.month_end()
    msf = pl.DataFrame({"id": range(30)}).join(pl.DataFrame({"eom": months}), how="cross")
    dsf = msf.join(pl.DataFrame({"day": range(20)}), how="cross").drop("day")
    dsf = dsf.with_columns(
        pl.Series(c, rng.normal(0, 0.02, dsf.height)).set(
            pl.Series(rng.random(dsf.height) < 0.001), None
        )
        for c in RETURN_COLS
    )
    keep = pl.Series(rng.random(msf.height) < 0.9)
    msf.with_columns(ret_lag_dif=pl.Series(rng.choice([1, 1, 1, 2], msf.height))).filter(
        keep
    ).sample(fraction=1, shuffle=True, seed=1).write_parquet(interim_dir / "__msf_world.parquet")
    dsf.join(msf.sample(fraction=0.9, seed=2), on=["id", "eom"], how="semi").write_parquet(
        interim_dir / "world_dsf.parquet"
    )


@pytest.mark.unit
def test_matches_legacy(test_paths: DataPaths) -> None:
    _write_inputs(test_paths.interim_dir)
    expected = _legacy_compound(test_paths.interim_dir)
    compound_overnight_intraday(test_paths)
    result = pl.read_parquet(test_paths.interim_dir / "__msf_world.parquet")
    assert 0 < expected["ret_intraday_lead1m"].null_count() < expected.height
    assert_frame_equal(result, expected, rel_tol=1e-10)
