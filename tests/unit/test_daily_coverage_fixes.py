"""Unit tests for the daily-coverage patches (zero-return gate, mktrf join, Gao–Ritter)."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from jkp.data.aux_functions import (
    adj_trd_vol_NASDAQ,
    base_data_filter_exp,
    roll_apply_daily,
    zero_obs_gate_ok,
)


class TestZeroObsGate:
    def test_crsp_passes_even_with_many_zeros(self):
        df = pl.DataFrame({"source_crsp": [1], "zero_obs": [25]})
        assert df.select(zero_obs_gate_ok().alias("ok"))["ok"][0] is True

    def test_compustat_fails_when_zero_obs_ge_10(self):
        df = pl.DataFrame({"source_crsp": [0], "zero_obs": [10]})
        assert df.select(zero_obs_gate_ok().alias("ok"))["ok"][0] is False

    def test_compustat_passes_when_zero_obs_lt_10(self):
        df = pl.DataFrame({"source_crsp": [0], "zero_obs": [9]})
        assert df.select(zero_obs_gate_ok().alias("ok"))["ok"][0] is True


class TestBaseDataFilter:
    def test_rvol_keeps_crsp_high_zero_obs(self):
        df = pl.DataFrame(
            {
                "ret_exc": [0.01],
                "mktrf": [0.001],
                "source_crsp": [1],
                "zero_obs": [20],
            }
        )
        out = df.filter(base_data_filter_exp("rvol"))
        assert out.height == 1

    def test_rvol_drops_compustat_high_zero_obs(self):
        df = pl.DataFrame(
            {
                "ret_exc": [0.01],
                "mktrf": [0.001],
                "source_crsp": [0],
                "zero_obs": [20],
            }
        )
        out = df.filter(base_data_filter_exp("rvol"))
        assert out.height == 0

    def test_return_stat_keeps_row_regardless_of_mktrf(self):
        # mktrf-null rows are dropped upstream in prepare_daily, so base_data_filter_exp
        # no longer re-checks mktrf for any stat.
        df = pl.DataFrame(
            {
                "ret_exc": [0.01, 0.02],
                "mktrf": [0.001, None],
                "source_crsp": [1, 1],
                "zero_obs": [0, 0],
            }
        )
        assert df.filter(base_data_filter_exp("capm")).height == 2
        assert df.filter(base_data_filter_exp("rvol")).height == 2

    @pytest.mark.parametrize(
        ("stat", "factors"), [("ff3", ["smb_ff", "hml"]), ("hxz4", ["smb_hxz", "roe", "inv"])]
    )
    def test_factor_stat_drops_days_missing_any_factor(self, stat, factors):
        n = len(factors)
        df = pl.DataFrame(
            {
                "ret_exc": [0.01] * (n + 1),
                "source_crsp": [1] * (n + 1),
                "zero_obs": [0] * (n + 1),
                **{
                    f: [None if i == k else 0.1 for i in range(n + 1)]
                    for k, f in enumerate(factors)
                },
            }
        )
        assert df.filter(base_data_filter_exp(stat)).height == 1
        assert df.filter(base_data_filter_exp("rvol")).height == n + 1


class TestMinimumCountsUsableDays:
    """The 15-day minimum counts days with a return and every regressor, not days with a return.

    The Dimson beta may lose one day, because the last day of a month has no next-day return.
    """

    @pytest.mark.parametrize(
        ("stat", "regressors", "column", "missing_days", "kept"),
        [
            ("ff3", ["mktrf", "smb_ff", "hml"], "ivol_ff3_21d", 1, [2]),
            ("hxz4", ["mktrf", "smb_hxz", "roe", "inv"], "ivol_hxz4_21d", 1, [2]),
            ("dimsonbeta", ["mktrf_lg1", "mktrf", "mktrf_ld1"], "beta_dimson_21d", 1, [1, 2]),
            ("dimsonbeta", ["mktrf_lg1", "mktrf", "mktrf_ld1"], "beta_dimson_21d", 2, [2]),
        ],
    )
    def test_day_without_regressor_does_not_count(
        self, test_paths, stat, regressors, column, missing_days, kept
    ):
        # Both stocks have 15 return days. Country AAA misses the last regressor on the last days.
        rng = np.random.default_rng(0)
        names = ["mktrf", "smb_ff", "hml", "smb_hxz", "roe", "inv", "mktrf_lg1", "mktrf_ld1"]
        panel = pl.DataFrame(
            {
                "excntry": ["AAA"] * 15 + ["BBB"] * 15,
                "id_int": [1] * 15 + [2] * 15,
                "date": [date(2020, 1, d) for d in range(1, 16)] * 2,
                "eom": [date(2020, 1, 31)] * 30,
                "source_crsp": [1] * 30,
                "zero_obs": [0] * 30,
                "ret_exc": rng.normal(0, 0.02, 30),
                **{name: rng.normal(0, 0.01, 30) for name in names},
            }
        ).with_columns(
            pl.col("ret_exc").alias("ret"),
            pl.when((pl.col("id_int") == 1) & (pl.col("date") > date(2020, 1, 15 - missing_days)))
            .then(None)
            .otherwise(pl.col(regressors[-1]))
            .alias(regressors[-1]),
        )
        lead_lag = ["mktrf_lg1", "mktrf_ld1"]
        panel.drop(lead_lag).write_parquet(test_paths.interim_dir / "dsf1.parquet")
        panel.select("excntry", "date", "eom", "mktrf", *lead_lag).write_parquet(
            test_paths.interim_dir / "mkt_lead_lag.parquet"
        )

        roll_apply_daily(test_paths, stat, "_21d", 15)

        result = pl.read_parquet(test_paths.interim_dir / f"__roll_21d_{stat}.parquet").sort(
            "id_int"
        )
        full = panel.filter(pl.col("id_int") == 2)
        x = np.column_stack([np.ones(15), full.select(regressors).to_numpy()])
        y = full["ret_exc"].to_numpy()
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        ddof = len(regressors)
        expected = coef[1:].sum() if stat == "dimsonbeta" else (y - x @ coef).std(ddof=ddof)
        assert result["id_int"].to_list() == kept
        assert result[column][-1] == pytest.approx(expected, abs=1e-10)


class TestGaoRitterBoundary:
    def test_2003_12_31_is_adjusted(self):
        df = pl.DataFrame(
            {
                "date": [date(2003, 12, 31)],
                "vol": [1600.0],
                "is_nasdaq": [True],
            }
        ).with_columns(
            adj_trd_vol_NASDAQ("date", "vol", pl.col("is_nasdaq")),
        )
        assert df["vol"][0] == pytest.approx(1000.0)

    def test_2004_01_01_unchanged(self):
        df = pl.DataFrame(
            {
                "date": [date(2004, 1, 1)],
                "vol": [1600.0],
                "is_nasdaq": [True],
            }
        ).with_columns(
            adj_trd_vol_NASDAQ("date", "vol", pl.col("is_nasdaq")),
        )
        assert df["vol"][0] == pytest.approx(1600.0)
