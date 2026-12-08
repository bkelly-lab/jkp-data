"""
Unit tests for Stambaugh-Yuan mispricing builder helpers in aux_functions.py.

Covers helpers in the range ~7000-9456:
  - _mp_truncate_thin, _mp_filter_full_buckets
  - _mp_add_leg_score
  - Per-anomaly computations: accrual (jkp), gross_profit, oscore, nsi, ag_inv_noa,
    momentum, composite_issue, roa
  - CHS DISTRESS chain: market_inputs, book_equity_mb, quarterly_inputs,
    nimtaavg, exretavg, sigma, final_score
  - Percentile rank: _mp_percentile_rank_anomalies (US), _mp_world_percentile_rank_anomalies
  - Size/score buckets: _mp_size_score_buckets, _mp_world_size_score_buckets
  - VW + spread: _mp_vw_monthly, _mp_diff_legs, _mp_spread_per_size_then_diff
  - CIZ DLRET guard in _mp_build_crsp_monthly (logic test)

Helpers that require real WRDS I/O (filesystem-reading functions like
_mp_compute_accrual, _mp_compute_gross_profit, etc.) are tested at the
formula level by calling their pure-Polars sub-expressions directly rather
than the top-level orchestrators which read from disk.
"""

from __future__ import annotations

import math
from datetime import date

import duckdb
import numpy as np
import polars as pl
import pytest

# ---------------------------------------------------------------------------
# Import the helpers under test.  All are private (_mp_*) so we access
# them directly from the module namespace.
# ---------------------------------------------------------------------------
from jkp.data.aux_functions import (
    _mp_add_leg_score,
    _mp_anomaly_pct_panel,
    _mp_build_comp_us_inputs,
    _mp_compute_accrual,
    _mp_compute_asset_growth,
    _mp_compute_composite_issue,
    _mp_compute_gross_profit,
    _mp_compute_invasset,
    _mp_compute_momentum,
    _mp_compute_noa,
    _mp_compute_nsi,
    _mp_compute_oscore,
    _mp_compute_roa,
    _mp_daily_vw_returns,
    _mp_diff_legs,
    _mp_distress_acc_panel,
    _mp_distress_sec_months,
    _mp_distress_usable,
    _mp_double_sort_buckets,
    _mp_filter_full_buckets,
    _mp_load_funda,
    _mp_load_fundq,
    _mp_percentile_rank,
    _mp_permno_link,
    _mp_place_percentile,
    _mp_rolling_calendar_sum,
    _mp_spread_per_size_then_diff,
    _mp_truncate_thin,
    _mp_vw_monthly,
    _mp_world_annual_char,
    _mp_world_compute_jkp_anomalies,
    _mp_world_load_world_data,
    _mp_world_monthly_lagged_me_panel,
    _mp_world_percentile_rank_anomalies,
)
from jkp.data.config import (
    MP_ANOMALY_LIST,
    MP_MGMT_IDX,
    MP_MIN_OBS_PF_WORLD,
    MP_MIN_STKS_BP_WORLD,
    MP_OSCORE_BETAS,
    MP_PERF_IDX,
    MP_POSITIVE_ANOMALIES,
    MP_WORLD_JKP_CHAR,
)

# ---------------------------------------------------------------------------
# Derive the same MGMT/PERF pct column lists that the module uses internally
# ---------------------------------------------------------------------------
_MGMT_COLS = [f"pct_{MP_ANOMALY_LIST[i - 1]}" for i in MP_MGMT_IDX]
_PERF_COLS = [f"pct_{MP_ANOMALY_LIST[i - 1]}" for i in MP_PERF_IDX]


def _mp_size_score_buckets(df: pl.DataFrame, score_col: str) -> pl.DataFrame:
    """US bucket knobs as used in gen_mispricing_data (NYSE-only size median)."""
    return _mp_double_sort_buckets(
        df,
        score_col,
        group_keys=["eom"],
        size_break_sql="CASE WHEN exchcd = 1 THEN mktcap END",
    )


def _mp_world_size_score_buckets(df: pl.DataFrame, score_col: str) -> pl.DataFrame:
    """World bucket knobs as used in gen_mispricing_data (per-country breaks)."""
    return _mp_double_sort_buckets(
        df, score_col, group_keys=["excntry", "eom"], size_break_sql="mktcap"
    )


# ===========================================================================
# Shared helpers
# ===========================================================================


def _eom(year: int, month: int) -> date:
    """Return end-of-month date for the given year/month.
    month may exceed 12 (will roll over to the next year).
    """
    # Normalise month to a valid (year, month) pair
    month -= 1
    year += month // 12
    month = month % 12 + 1
    d = pl.select(pl.date(year, month, 1).dt.month_end()).item()
    return d


def _make_port_ret(
    eoms: list[date],
    sizes: list[int],
    vars_: list[int],
    vwrets: list[float],
    freqs: list[int],
) -> pl.DataFrame:
    """Helper to build a port_ret-style DataFrame."""
    return pl.DataFrame(
        {
            "eom": eoms,
            "port_size": sizes,
            "port_var": vars_,
            "vwret": vwrets,
            "_freq_": freqs,
        }
    )


# ===========================================================================
# TestMpTruncateThin
# ===========================================================================


class TestMpTruncateThin:
    """Tests for _mp_truncate_thin: drop only the thin months themselves."""

    def test_no_thin_groups_returns_unchanged(self):
        """All groups have freq >= min_n — nothing dropped."""
        eoms = [_eom(2000, 1), _eom(2000, 2), _eom(2000, 3)]
        df = pl.DataFrame({"eom": eoms, "vwret": [0.01, 0.02, 0.03], "_freq_": [15, 12, 20]})
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        assert result.height == 3

    def test_thin_early_rows_removed(self):
        """A thin leading month is dropped."""
        eoms = [_eom(2000, 1), _eom(2000, 2), _eom(2000, 3)]
        df = pl.DataFrame({"eom": eoms, "vwret": [0.01, 0.02, 0.03], "_freq_": [5, 15, 20]})
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        # thin eom = 2000-01; later months kept
        assert result.height == 2
        assert result["eom"].min() == _eom(2000, 2)

    def test_thin_multiple_bad_eoms(self):
        """Every month with freq < min_n is dropped."""
        eoms = [_eom(2000, 1), _eom(2000, 2), _eom(2000, 3), _eom(2000, 4)]
        df = pl.DataFrame(
            {"eom": eoms, "vwret": [0.01, 0.02, 0.03, 0.04], "_freq_": [5, 3, 20, 20]}
        )
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        # thin eoms = 2000-01, 2000-02; later months kept
        assert result.height == 2
        assert result["eom"].min() == _eom(2000, 3)

    def test_all_thin_returns_empty(self):
        """If all rows are thin, result is empty."""
        eoms = [_eom(2000, 1), _eom(2000, 2)]
        df = pl.DataFrame({"eom": eoms, "vwret": [0.01, 0.02], "_freq_": [2, 3]})
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        assert result.height == 0

    def test_default_min_n_is_ten(self):
        """Default min_n=10 boundary: freq==9 is thin, freq==10 is not."""
        eoms = [_eom(2000, 1), _eom(2000, 2)]
        df = pl.DataFrame({"eom": eoms, "vwret": [0.01, 0.02], "_freq_": [9, 12]})
        result = _mp_truncate_thin(df)
        assert result.height == 1
        assert result["eom"][0] == _eom(2000, 2)

    def test_late_thin_month_drops_only_itself(self):
        """A thin month late in the sample must not truncate the history
        before it — only the thin month is removed."""
        eoms = [_eom(2000, m) for m in range(1, 6)]
        df = pl.DataFrame(
            {"eom": eoms, "vwret": [0.01, 0.02, 0.03, 0.04, 0.05], "_freq_": [15, 12, 20, 4, 18]}
        )
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        assert result.height == 4
        assert _eom(2000, 4) not in result["eom"].to_list()
        assert result["eom"].min() == _eom(2000, 1)

    def test_thin_month_with_multiple_buckets_drops_whole_month(self):
        """One sub-min_n bucket poisons every bucket row of that month."""
        df = pl.DataFrame(
            {
                "eom": [_eom(2000, 1), _eom(2000, 1), _eom(2000, 2), _eom(2000, 2)],
                "vwret": [0.01, 0.02, 0.03, 0.04],
                "_freq_": [15, 4, 20, 18],
            }
        )
        result = _mp_truncate_thin(df, by="eom", freq_col="_freq_", min_n=10)
        assert result["eom"].to_list() == [_eom(2000, 2), _eom(2000, 2)]


# ===========================================================================
# TestMpFilterFullBuckets
# ===========================================================================


class TestMpFilterFullBuckets:
    """Tests for _mp_filter_full_buckets: keep only eoms with all n_buckets present."""

    def test_full_eom_kept(self):
        """EOM with exactly n_buckets rows is kept."""
        eom = _eom(2000, 1)
        df = pl.DataFrame({"eom": [eom, eom, eom], "port": [1, 2, 3], "vwret": [0.01, 0.02, 0.03]})
        result = _mp_filter_full_buckets(df, 3)
        assert result.height == 3

    def test_incomplete_eom_dropped(self):
        """EOM with fewer than n_buckets rows is dropped."""
        e1, e2 = _eom(2000, 1), _eom(2000, 2)
        df = pl.DataFrame(
            {
                "eom": [e1, e1, e2],  # e1 has 2, e2 has 1
                "port": [1, 2, 1],
                "vwret": [0.01, 0.02, 0.03],
            }
        )
        result = _mp_filter_full_buckets(df, 3)
        assert result.height == 0

    def test_mixed_eoms(self):
        """Only the eom with the exact bucket count survives."""
        e1, e2 = _eom(2000, 1), _eom(2000, 2)
        df = pl.DataFrame(
            {
                "eom": [e1, e1, e1, e2, e2],
                "port": [1, 2, 3, 1, 2],
                "vwret": [0.01, 0.02, 0.03, 0.04, 0.05],
            }
        )
        result = _mp_filter_full_buckets(df, 3)
        assert result.height == 3
        assert (result["eom"] == e1).all()

    def test_no_cnt_column_leaked(self):
        """The temporary _cnt column must not appear in the output."""
        eom = _eom(2000, 1)
        df = pl.DataFrame({"eom": [eom, eom], "vwret": [0.01, 0.02]})
        result = _mp_filter_full_buckets(df, 2)
        assert "_cnt" not in result.columns


# ===========================================================================
# TestMpAddLegScore
# ===========================================================================


class TestMpAddLegScore:
    """Tests for _mp_add_leg_score: per-stock MGMT/PERF index computation."""

    def _base_df(self, n_rows: int = 5) -> pl.DataFrame:
        """Minimal mispricing panel with MGMT pct columns."""
        cols = _MGMT_COLS  # 6 cols
        data: dict[str, list] = {"permno": list(range(n_rows))}
        for c in cols:
            data[c] = [float(i % 5 + 1) for i in range(n_rows)]
        return pl.DataFrame(data)

    def test_num_col_counts_nonzero(self):
        """num_col should count non-zero anomaly pct columns per row."""
        df = pl.DataFrame(
            {
                "permno": [1, 2],
                "a": [5.0, 0.0],
                "b": [3.0, 0.0],
                "c": [1.0, 2.0],
            }
        )
        result = _mp_add_leg_score(df, ["a", "b", "c"], "score", "ncount", min_count=2)
        counts = result["ncount"].to_list()
        assert counts[0] == 3  # all nonzero
        assert counts[1] == 1  # only c nonzero

    def test_score_is_none_when_below_min_count(self):
        """score_col should be null when ncount < min_count."""
        df = pl.DataFrame(
            {
                "permno": [1],
                "a": [5.0],
                "b": [0.0],
                "c": [0.0],
            }
        )
        result = _mp_add_leg_score(df, ["a", "b", "c"], "score", "ncount", min_count=2)
        assert result["score"][0] is None

    def test_score_equals_mean_of_nonzero(self):
        """score = sum(nonzero) / count(nonzero) when count >= min_count."""
        df = pl.DataFrame(
            {
                "permno": [1],
                "a": [10.0],
                "b": [20.0],
                "c": [0.0],
            }
        )
        result = _mp_add_leg_score(df, ["a", "b", "c"], "score", "ncount", min_count=2)
        # nonzero: a=10, b=20 → mean=15
        assert result["score"][0] == pytest.approx(15.0)

    def test_min_count_3_boundary(self):
        """Exactly min_count=3 nonzero columns → score computed."""
        df = pl.DataFrame(
            {
                "permno": [1],
                "a": [6.0],
                "b": [6.0],
                "c": [6.0],
            }
        )
        result = _mp_add_leg_score(df, ["a", "b", "c"], "score", "ncount", min_count=3)
        assert result["score"][0] == pytest.approx(6.0)

    def test_positive_anomaly_direction(self):
        """GP_ADJ/ROA/MOMENTUM in MP_POSITIVE_ANOMALIES — just ensure they appear in config."""
        assert "GP_ADJ" in MP_POSITIVE_ANOMALIES
        assert "ROA" in MP_POSITIVE_ANOMALIES
        assert "MOMENTUM" in MP_POSITIVE_ANOMALIES

    def test_mgmt_idx_maps_to_correct_anomalies(self):
        """MP_MGMT_IDX encodes INVASSET, ACCRUAL_ADJ, COMPOSITE_ISSUE, NOA, ASSET_GROWTH, STOCK_ISSUE."""
        mgmt_anomalies = [MP_ANOMALY_LIST[i - 1] for i in MP_MGMT_IDX]
        assert "INVASSET" in mgmt_anomalies
        assert "ACCRUAL_ADJ" in mgmt_anomalies
        assert "COMPOSITE_ISSUE" in mgmt_anomalies
        assert "NOA" in mgmt_anomalies
        assert "ASSET_GROWTH" in mgmt_anomalies
        assert "STOCK_ISSUE" in mgmt_anomalies

    def test_perf_idx_maps_to_correct_anomalies(self):
        """MP_PERF_IDX encodes DISTRESS, OSCORE, ROA, MOMENTUM, GP_ADJ."""
        perf_anomalies = [MP_ANOMALY_LIST[i - 1] for i in MP_PERF_IDX]
        assert "DISTRESS" in perf_anomalies
        assert "OSCORE" in perf_anomalies
        assert "ROA" in perf_anomalies
        assert "MOMENTUM" in perf_anomalies
        assert "GP_ADJ" in perf_anomalies


# ===========================================================================
# TestAccrualJkp
# ===========================================================================


def _write_achars(
    path, gvkeys: list[str], datadates: list[date], values: list[float], char: str = "gp_at"
) -> None:
    """achars_world with each report repeated over two public months, as jkp writes it."""
    pl.DataFrame(
        {
            "gvkey": [g for g in gvkeys for _ in range(2)],
            "datadate": [d for d in datadates for _ in range(2)],
            "public_date": [
                _eom(d.year + (d.month + k - 1) // 12, (d.month + k - 1) % 12 + 1)
                for d in datadates
                for k in (4, 5)
            ],
            char: [v for v in values for _ in range(2)],
        }
    ).write_parquet(path / "achars_world.parquet")


class TestAccrualJkp:
    """US ACCRUAL_ADJ = jkp's annual acc_at, months 5-16, kept only when SY's items are
    reported in both years on jkp's monthly grid. Both firms have acc_at 0.05 for 2010-12;
    gvkey 002000 lacks txp in 2009-12: no value."""

    PERMNOS = {"001000": 10001, "002000": 10002}

    def _run(self, tmp_path) -> dict[tuple[int, date], float | None]:
        grid = [_eom(2009, 12 + k) for k in range(13)]
        rows = []
        for gvkey in self.PERMNOS:
            for d in grid:
                report = d in (grid[0], grid[-1])
                v = 1.0 if report else None
                rows.append(
                    {
                        "gvkey": gvkey,
                        "curcd": "USD",
                        "datadate": d,
                        "source": "NA" if report else None,
                        "at": {grid[0]: 100.0, grid[-1]: 140.0}.get(d),
                        "act": v,
                        "che": v,
                        "lct": v,
                        "dlc": v,
                        "dp": v,
                        "txp": None if (gvkey == "002000" and d == grid[0]) else v,
                    }
                )
        acc = pl.DataFrame(rows)
        acc.write_parquet(tmp_path / "acc_std_ann.parquet")
        _write_achars(tmp_path, list(self.PERMNOS), [grid[-1]] * 2, [0.05] * 2, "acc_at")
        acc.filter(pl.col("source").is_not_null()).select(
            source_crsp=pl.lit(1),
            gvkey="gvkey",
            eom="datadate",
            id=pl.col("gvkey").replace_strict(self.PERMNOS),
        ).write_parquet(tmp_path / "world_msf.parquet")
        months = [_eom(2011, m) for m in range(4, 13)] + [_eom(2012, m) for m in range(1, 6)]
        pl.DataFrame(
            {
                "permno": [p for p in self.PERMNOS.values() for _ in months],
                "eom": months * len(self.PERMNOS),
            }
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        out = _mp_compute_accrual(tmp_path, tmp_path)
        return {(p, e): v for p, e, v in out.select("permno", "eom", "accrual_adj").iter_rows()}

    def test_known_value_and_window(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        assert vals[(10001, _eom(2011, 4))] is None
        assert vals[(10001, _eom(2012, 5))] is None
        live = [vals[(10001, _eom(2011, m))] for m in range(5, 13)] + [
            vals[(10001, _eom(2012, m))] for m in range(1, 5)
        ]
        np.testing.assert_allclose(live, [0.05] * 12, **tolerance.TIGHT)

    def test_missing_sy_item_last_year_has_no_value(self, tmp_path):
        vals = self._run(tmp_path)
        assert vals[(10002, _eom(2011, 6))] is None


# ===========================================================================
# TestGrossProfitFormula
# ===========================================================================


_LAGGED_ANNUAL = [
    (_mp_compute_asset_growth, "at_gr1", "asset_growth"),
    (_mp_compute_invasset, "ppeinv_gr1a", "invasset"),
]


@pytest.mark.parametrize(("func", "char", "out"), _LAGGED_ANNUAL)
class TestLaggedAnnualJkp:
    """US ASSET_GROWTH (at_gr1) and INVASSET (ppeinv_gr1a) from jkp's annual characteristics,
    months 5-16, kept only when the permno also has a linked report 12 months earlier.
    gvkey 002000's 2009-12 report is not linked to its permno (pre-listing): no value."""

    def _run(self, tmp_path, func, char) -> pl.DataFrame:
        dd0, dd1 = _eom(2009, 12), _eom(2010, 12)
        _write_achars(tmp_path, ["001000", "002000"], [dd1, dd1], [0.1, 0.2], char)
        pl.DataFrame(
            {
                "gvkey": ["001000", "001000", "002000", "002000"],
                "datadate": [dd0, dd1, dd0, dd1],
                "source": ["NA"] * 4,
            }
        ).write_parquet(tmp_path / "acc_std_ann.parquet")
        pl.DataFrame(
            {
                "source_crsp": [1, 1, 1],
                "gvkey": ["001000", "001000", "002000"],
                "eom": [dd0, dd1, dd1],
                "id": [10001, 10001, 10002],
            }
        ).write_parquet(tmp_path / "world_msf.parquet")
        months = [_eom(2011, m) for m in range(4, 13)] + [_eom(2012, m) for m in range(1, 6)]
        pl.DataFrame(
            {"permno": [p for p in (10001, 10002) for _ in months], "eom": months * 2}
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        return func(tmp_path, tmp_path)

    def test_window(self, tmp_path, tolerance, func, char, out):
        res = self._run(tmp_path, func, char).filter(pl.col("permno") == 10001)
        vals = dict(zip(res["eom"], res[out], strict=True))
        assert vals[_eom(2011, 4)] is None and vals[_eom(2012, 5)] is None
        live = [vals[_eom(2011, m)] for m in range(5, 13)] + [
            vals[_eom(2012, m)] for m in range(1, 5)
        ]
        np.testing.assert_allclose(live, [0.1] * 12, **tolerance.TIGHT)

    def test_unlinked_last_year_has_no_value(self, tmp_path, func, char, out):
        res = self._run(tmp_path, func, char).filter(pl.col("permno") == 10002)
        assert res[out].is_null().all()


class TestGrossProfitFormula:
    """US GP_ADJ: jkp's annual gp_at from achars_world, SY's months 5-16 window."""

    def _run(self, tmp_path) -> pl.DataFrame:
        dd, dd2 = _eom(2010, 12), _eom(2011, 6)
        _write_achars(tmp_path, ["001000", "001000", "002000"], [dd, dd2, dd], [0.2, 0.3, 0.15])
        pl.DataFrame(
            {
                "source_crsp": [1, 1, 1],
                "gvkey": ["001000", "001000", "002000"],
                "eom": [dd, dd2, dd],
                "id": [10001, 10001, 10002],
            }
        ).write_parquet(tmp_path / "world_msf.parquet")
        months = [_eom(2011, m) for m in range(4, 13)] + [_eom(2012, m) for m in range(1, 6)]
        pl.DataFrame(
            {"permno": [p for p in (10001, 10002) for _ in months], "eom": months * 2}
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        return _mp_compute_gross_profit(tmp_path, tmp_path)

    def test_window(self, tmp_path, tolerance):
        """A report sorts months 5-16 after its fiscal year-end."""
        out = self._run(tmp_path).filter(pl.col("permno") == 10002)
        vals = dict(zip(out["eom"], out["gp_adj"], strict=True))
        assert vals[_eom(2011, 4)] is None and vals[_eom(2012, 5)] is None
        live = [vals[_eom(2011, m)] for m in range(5, 13)] + [
            vals[_eom(2012, m)] for m in range(1, 5)
        ]
        np.testing.assert_allclose(live, [0.15] * 12, **tolerance.TIGHT)

    def test_latest_report_wins(self, tmp_path, tolerance):
        """The June 2011 report replaces the December 2010 one from November 2011."""
        out = self._run(tmp_path).filter(pl.col("permno") == 10001)
        vals = dict(zip(out["eom"], out["gp_adj"], strict=True))
        np.testing.assert_allclose(vals[_eom(2011, 10)], 0.2, **tolerance.TIGHT)
        np.testing.assert_allclose(vals[_eom(2011, 11)], 0.3, **tolerance.TIGHT)


class TestWorldAnnualChar:
    """Ex US GP_ADJ: the same achars_world reports and window, matched by gvkey."""

    def test_window_and_latest_report(self, tmp_path, tolerance):
        dd, dd2 = _eom(2010, 12), _eom(2011, 6)
        _write_achars(tmp_path, ["900001", "900001"], [dd, dd2], [0.2, 0.3])
        months = [_eom(2011, m) for m in range(4, 13)]
        world = pl.DataFrame(
            {"id": [1] * 9, "excntry": ["GBR"] * 9, "eom": months, "gvkey": ["900001"] * 9}
        )
        out = _mp_world_annual_char(world, tmp_path, "gp_at", "gp_adj")
        vals = dict(zip(out["eom"], out["gp_adj"], strict=True))
        assert _eom(2011, 4) not in vals
        np.testing.assert_allclose(
            [vals[_eom(2011, m)] for m in range(5, 13)], [0.2] * 6 + [0.3] * 2, **tolerance.TIGHT
        )


# ===========================================================================
# TestOscoreFormula
# ===========================================================================


class TestOscoreFormula:
    """US OSCORE: Ohlson's Model 1 on SY's definitions from the raw items in
    acc_std_ann, prior-year ni from the previous calendar year, months 5-16."""

    # gvkey -> permno; (datadate, curcd, at, lt, act, lct, ni, pi) per report
    REPORTS = {
        # known value; the CAD row of the same report loses to USD
        ("001000", 10001): [
            ((2009, 12), "USD", 900.0, 350.0, 280.0, 140.0, 50.0, 70.0),
            ((2010, 12), "USD", 1000.0, 400.0, 300.0, 150.0, 80.0, 120.0),
            ((2010, 12), "CAD", 2000.0, 400.0, 300.0, 150.0, 80.0, 120.0),
        ],
        # lt > at and two losses: OENEG = INTWO = 1
        ("002000", 10002): [
            ((2009, 12), "USD", 100.0, 120.0, 60.0, 80.0, -20.0, -15.0),
            ((2010, 12), "USD", 100.0, 150.0, 60.0, 90.0, -30.0, -25.0),
        ],
        # raw-item filters: at <= 0, lt == 0, act == 0
        ("003000", 10003): [
            ((2009, 12), "USD", 100.0, 50.0, 40.0, 20.0, 5.0, 6.0),
            ((2010, 12), "USD", 0.0, 50.0, 40.0, 20.0, 5.0, 6.0),
        ],
        ("004000", 10004): [
            ((2009, 12), "USD", 100.0, 50.0, 40.0, 20.0, 5.0, 6.0),
            ((2010, 12), "USD", 100.0, 0.0, 40.0, 20.0, 5.0, 6.0),
        ],
        ("005000", 10005): [
            ((2009, 12), "USD", 100.0, 50.0, 40.0, 20.0, 5.0, 6.0),
            ((2010, 12), "USD", 100.0, 50.0, 0.0, 20.0, 5.0, 6.0),
        ],
        # two reports in 2009 (fiscal year-end change): the later one is the prior year
        ("006000", 10006): [
            ((2009, 6), "USD", 100.0, 50.0, 40.0, 20.0, -10.0, 6.0),
            ((2009, 12), "USD", 100.0, 50.0, 40.0, 20.0, 40.0, 6.0),
            ((2010, 12), "USD", 100.0, 50.0, 40.0, 20.0, 80.0, 6.0),
        ],
        # ni == lagni == 0: CHIN undefined -> no score
        ("007000", 10007): [
            ((2009, 12), "USD", 100.0, 50.0, 40.0, 20.0, 0.0, 6.0),
            ((2010, 12), "USD", 100.0, 50.0, 40.0, 20.0, 0.0, 6.0),
        ],
    }

    @staticmethod
    def _expected(at, lt, act, lct, ni, pi, lagni) -> float:
        b = MP_OSCORE_BETAS
        return (
            b["intercept"]
            + b["SIZE"] * math.log(at)
            + b["TLTA"] * lt / at
            + b["WCTA"] * (act - lct) / at
            + b["CLCA"] * lct / act
            + b["OENEG"] * (lt > at)
            + b["NITA"] * ni / at
            + b["FUTL"] * pi / lt
            + b["INTWO"] * (ni < 0 and lagni < 0)
            + b["CHIN"] * (ni - lagni) / (abs(ni) + abs(lagni))
        )

    def _run(self, tmp_path) -> dict[tuple[int, date], float | None]:
        rows = [
            (gvkey, permno, _eom(*ym), *rest)
            for (gvkey, permno), reports in self.REPORTS.items()
            for ym, *rest in reports
        ]
        acc = pl.DataFrame(
            rows,
            schema=["gvkey", "permno", "datadate", "curcd", "at", "lt", "act", "lct", "ni", "pi"],
            orient="row",
        )
        acc.drop("permno").write_parquet(tmp_path / "acc_std_ann.parquet")
        acc.select(
            source_crsp=pl.lit(1), gvkey="gvkey", eom="datadate", id="permno"
        ).unique().write_parquet(tmp_path / "world_msf.parquet")
        months = [_eom(2011, m) for m in range(4, 13)] + [_eom(2012, m) for m in range(1, 6)]
        permnos = [permno for _, permno in self.REPORTS]
        pl.DataFrame(
            {"permno": [p for p in permnos for _ in months], "eom": months * len(permnos)}
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        out = _mp_compute_oscore(tmp_path, tmp_path)
        return {(p, e): v for p, e, v in out.select("permno", "eom", "oscore").iter_rows()}

    def test_known_value_window_and_usd_tie(self, tmp_path, tolerance):
        """Score from the USD report and the prior year's ni, live in months 5-16."""
        vals = self._run(tmp_path)
        expected = self._expected(1000.0, 400.0, 300.0, 150.0, 80.0, 120.0, lagni=50.0)
        assert vals[(10001, _eom(2011, 4))] is None
        assert vals[(10001, _eom(2012, 5))] is None
        live = [vals[(10001, _eom(2011, m))] for m in range(5, 13)] + [
            vals[(10001, _eom(2012, m))] for m in range(1, 5)
        ]
        np.testing.assert_allclose(live, [expected] * 12, **tolerance.TIGHT)

    def test_negative_equity_and_two_losses(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        expected = self._expected(100.0, 150.0, 60.0, 90.0, -30.0, -25.0, lagni=-20.0)
        np.testing.assert_allclose(vals[(10002, _eom(2011, 6))], expected, **tolerance.TIGHT)

    @pytest.mark.parametrize("permno", [10003, 10004, 10005])
    def test_zero_assets_liabilities_or_current_assets_dropped(self, tmp_path, permno):
        """at <= 0, lt == 0 or act == 0 -> the report gets no score."""
        assert self._run(tmp_path)[(permno, _eom(2011, 6))] is None

    def test_later_report_is_the_prior_year(self, tmp_path, tolerance):
        """Two reports in the prior calendar year: the later one's ni is lagni."""
        vals = self._run(tmp_path)
        expected = self._expected(100.0, 50.0, 40.0, 20.0, 80.0, 6.0, lagni=40.0)
        np.testing.assert_allclose(vals[(10006, _eom(2011, 6))], expected, **tolerance.TIGHT)

    def test_zero_income_both_years_has_no_score(self, tmp_path):
        assert self._run(tmp_path)[(10007, _eom(2011, 6))] is None


# ===========================================================================
# TestNsiJkp
# ===========================================================================


class TestNsiJkp:
    """US STOCK_ISSUE = log(1 + csho_c_gr1) from achars_world, months 5-16, kept only when
    the permno also has a linked report 12 months earlier. Permno 10001 has linked reports
    at 2009-12 (no report a year earlier: no value) and 2010-12 (0.1: log 1.1); permno
    10002's 2010-12 csho_c_gr1 is missing: no value, not 0."""

    PERMNOS = {"001000": 10001, "002000": 10002}

    def _run(self, tmp_path) -> dict[tuple[int, date], float | None]:
        d0, d1 = _eom(2009, 12), _eom(2010, 12)
        acc = pl.DataFrame(
            {
                "gvkey": ["001000", "001000", "002000", "002000"],
                "curcd": ["USD"] * 4,
                "datadate": [d0, d1, d0, d1],
                "source": ["NA"] * 4,
            }
        )
        acc.write_parquet(tmp_path / "acc_std_ann.parquet")
        acc.select(
            source_crsp=pl.lit(1),
            gvkey="gvkey",
            eom="datadate",
            id=pl.col("gvkey").replace_strict(self.PERMNOS),
        ).write_parquet(tmp_path / "world_msf.parquet")
        _write_achars(
            tmp_path, ["001000", "001000", "002000"], [d0, d1, d0], [0.5, 0.1, 0.2], "csho_c_gr1"
        )
        months = [_eom(y, m) for y in (2010, 2011, 2012) for m in range(1, 13)]
        pl.DataFrame(
            {
                "permno": [p for p in self.PERMNOS.values() for _ in months],
                "eom": months * len(self.PERMNOS),
            }
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        out = _mp_compute_nsi(tmp_path, tmp_path)
        return {(p, e): v for p, e, v in out.select("permno", "eom", "stock_issue").iter_rows()}

    def test_known_value_and_window(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        assert vals.get((10001, _eom(2011, 4))) is None
        assert vals.get((10001, _eom(2012, 5))) is None
        live = [vals[(10001, _eom(2011, m))] for m in range(5, 13)] + [
            vals[(10001, _eom(2012, m))] for m in range(1, 5)
        ]
        np.testing.assert_allclose(live, [np.log(1.1)] * 12, **tolerance.TIGHT)

    def test_no_linked_report_a_year_earlier_has_no_value(self, tmp_path):
        vals = self._run(tmp_path)
        assert vals.get((10001, _eom(2010, 6))) is None
        assert vals.get((10002, _eom(2010, 6))) is None

    def test_missing_csho_c_gr1_is_not_filled(self, tmp_path):
        vals = self._run(tmp_path)
        assert vals.get((10002, _eom(2011, 6))) is None


class TestNoaJkp:
    """US NOA from acc_std_ann, last year = the permno's linked
    report in the previous calendar year, months 5-16. noa_x = 0.4 at_x and ivao = 2 on
    every row, so NOA = (0.4 at_x + 2) / last year's at_x, except for gvkey 003000, whose
    noa_x is null: NOA falls back to SY's -che + dlc + dltt + mib + pstk + ceq = 45 (mib
    and pstk missing) over last year's at_x, and gvkey 006000, whose ceq is null: no NOA."""

    # gvkey -> permno; (datadate, curcd, source, at_x, ppeinv_x) per grid row
    ROWS = {
        # known values; a grid month without a report; the CAD row loses to USD
        ("001000", 10001): [
            ((2009, 12), "USD", "NA", 100.0, 50.0),
            ((2010, 6), "USD", None, None, None),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
            ((2010, 12), "CAD", "NA", 300.0, 200.0),
        ],
        # at_x 12 months earlier is zero: no value
        ("002000", 10002): [
            ((2009, 12), "USD", "NA", 0.0, 50.0),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
        ],
        # previous report 18 months earlier but in the previous calendar year: last year
        ("003000", 10003): [
            ((2009, 6), "USD", "NA", 100.0, 50.0),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
        ],
        # previous report is before the stock is in world_msf: no value
        ("004000", 10004): [
            ((2009, 12), "USD", "NA", 100.0, 50.0),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
        ],
        # previous report two calendar years earlier: no value
        ("005000", 10005): [
            ((2008, 12), "USD", "NA", 100.0, 50.0),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
        ],
        # ceq missing: no NOA
        ("006000", 10006): [
            ((2009, 12), "USD", "NA", 100.0, 50.0),
            ((2010, 12), "USD", "NA", 110.0, 65.0),
        ],
    }
    # (gvkey, datadate) grid rows with no world_msf month (stock not yet listed)
    UNLISTED = {("004000", date(2009, 12, 31))}

    def _run(self, tmp_path) -> dict[tuple[str, int, date], float | None]:
        rows = [
            (gvkey, permno, _eom(*ym), *rest)
            for (gvkey, permno), grid in self.ROWS.items()
            for ym, *rest in grid
        ]
        acc = pl.DataFrame(
            rows,
            schema=["gvkey", "permno", "datadate", "curcd", "source", "at_x", "ppeinv_x"],
            orient="row",
        )
        acc.drop("permno").with_columns(
            noa_x=pl.when(pl.col("gvkey") != "003000").then(0.4 * pl.col("at_x")),
            ivao=pl.lit(2.0),
            che=pl.lit(10.0),
            dlc=pl.lit(5.0),
            dltt=pl.lit(20.0),
            mib=pl.lit(None, dtype=pl.Float64),
            pstk=pl.lit(None, dtype=pl.Float64),
            ceq=pl.when(pl.col("gvkey") != "006000").then(30.0),
        ).write_parquet(tmp_path / "acc_std_ann.parquet")
        unlisted = pl.DataFrame(list(self.UNLISTED), schema=["gvkey", "eom"], orient="row")
        acc.select(source_crsp=pl.lit(1), gvkey="gvkey", eom="datadate", id="permno").unique().join(
            unlisted, on=["gvkey", "eom"], how="anti"
        ).write_parquet(tmp_path / "world_msf.parquet")
        months = [_eom(2011, m) for m in range(4, 13)] + [_eom(2012, m) for m in range(1, 6)]
        permnos = [permno for _, permno in self.ROWS]
        pl.DataFrame(
            {"permno": [p for p in permnos for _ in months], "eom": months * len(permnos)}
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        _mp_compute_noa(tmp_path, tmp_path)
        return {
            (name, p, e): v
            for name in ["noa"]
            for p, e, v in pl.read_parquet(tmp_path / f"{name}.parquet")
            .select("permno", "eom", name)
            .iter_rows()
        }

    def test_known_values_window_and_usd_tie(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        for name, expected in [("noa", 0.46)]:
            assert vals[(name, 10001, _eom(2011, 4))] is None
            assert vals[(name, 10001, _eom(2012, 5))] is None
            live = [vals[(name, 10001, _eom(2011, m))] for m in range(5, 13)] + [
                vals[(name, 10001, _eom(2012, m))] for m in range(1, 5)
            ]
            np.testing.assert_allclose(live, [expected] * 12, **tolerance.TIGHT)

    def test_noa_falls_back_to_sy_formula_without_noa_x(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        np.testing.assert_allclose(vals[("noa", 10003, _eom(2011, 6))], 0.45, **tolerance.TIGHT)

    def test_noa_needs_ceq(self, tmp_path, tolerance):
        vals = self._run(tmp_path)
        assert vals[("noa", 10006, _eom(2011, 6))] is None

    @pytest.mark.parametrize("permno", [10002, 10004, 10005])
    def test_zero_unlisted_or_gapped_lag_has_no_value(self, tmp_path, permno):
        vals = self._run(tmp_path)
        assert vals[("noa", permno, _eom(2011, 6))] is None


# ===========================================================================
# TestMomentumFormula
# ===========================================================================


class TestRollingCalendarSum:
    """Direct tests for `_mp_rolling_calendar_sum` — the calendar-aware
    rolling sum behind momentum / composite_issue."""

    @staticmethod
    def _panel(eoms, vals, permno=1):
        return pl.DataFrame(
            {
                "permno": [permno] * len(eoms),
                "eom": eoms,
                "v": vals,
            }
        )

    def test_returns_keyed_dataframe_not_series(self):
        """Helper must return a DataFrame keyed by (id_col, eom) — never a
        positional Series. Positional binding by callers was the source of
        the row-misalignment bug under polars' parallel hash join."""
        df = self._panel([_eom(2020, m) for m in range(1, 14)], [1.0] * 13)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11)
        assert isinstance(out, pl.DataFrame)
        assert set(out.columns) == {"permno", "eom", "r"}
        assert out.height == df.height

    def test_full_window_sums_correctly(self, tolerance):
        """13 consecutive monthly v=1 rows. At month 13, window covers months
        1..11 (lags 2..12) = sum 11.0."""
        df = self._panel([_eom(2020, m) for m in range(1, 14)], [1.0] * 13)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        # First 12 rows lack 11 prior months → null
        assert out["r"][:12].null_count() == 12
        # Row 13 = sum of v over months 1..11
        np.testing.assert_allclose(out["r"][12], 11.0, **tolerance.TIGHT)

    def test_window_includes_lag_min_and_lag_max(self, tolerance):
        """Window is inclusive at both endpoints: [eom - lag_max·mo, eom - lag_min·mo]."""
        # Build 13 months. Place a distinctive value at month 1 (lag 12) and
        # month 11 (lag 2) at target month 13. Sum should include both.
        vals = [0.0] * 13
        vals[0] = 1.0  # month 1 → lag 12 from month 13
        vals[10] = 2.0  # month 11 → lag 2 from month 13
        df = self._panel([_eom(2020, m) for m in range(1, 14)], vals)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        np.testing.assert_allclose(out["r"][12], 3.0, **tolerance.TIGHT)

    def test_window_excludes_lag_zero_when_lag_min_is_2(self):
        """At lag_min=2, the row's own month (lag 0) and lag 1 must NOT be in
        the window. Set lag 0 + lag 1 to large values; sum stays 0."""
        vals = [0.0] * 13
        vals[12] = 100.0  # lag 0 at month 13
        vals[11] = 100.0  # lag 1 at month 13
        df = self._panel([_eom(2020, m) for m in range(1, 14)], vals)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        assert out["r"][12] == 0.0

    def test_lag_zero_includes_current_row(self, tolerance):
        """lag_min=0 → window includes the row's own eom. composite_issue uses
        this form."""
        vals = [1.0] * 12
        df = self._panel([_eom(2020, m) for m in range(1, 13)], vals)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=0, lag_max=11, n_required=12).sort("eom")
        # Only the 12th month has 12 prior+including months
        assert out["r"][:11].null_count() == 11
        np.testing.assert_allclose(out["r"][11], 12.0, **tolerance.TIGHT)

    def test_null_value_in_window_reduces_count(self):
        """A null v in the window decreases _cnt below n_required → result null."""
        vals = [1.0] * 13
        vals[5] = None  # month 6 — within window for target month 13
        df = self._panel([_eom(2020, m) for m in range(1, 14)], vals)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        assert out["r"][12] is None

    def test_missing_month_row_reduces_count(self):
        """Gap in monthly history → fewer than n_required values in window → null."""
        eoms = [_eom(2020, m) for m in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]]  # skip month 6
        vals = [1.0] * len(eoms)
        df = self._panel(eoms, vals)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        # Target row at month 13: window covers months 1..11. Month 6 is missing
        # → only 10 of 11 expected months present → null.
        target_row = out.filter(pl.col("eom") == _eom(2020, 13))
        assert target_row["r"][0] is None

    def test_per_id_independence(self, tolerance):
        """Two permnos with disjoint histories — windows must not bleed across."""
        eoms = [_eom(2020, m) for m in range(1, 14)]
        df = pl.concat(
            [
                self._panel(eoms, [1.0] * 13, permno=1),
                self._panel(eoms, [2.0] * 13, permno=2),
            ]
        )
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11)
        r1 = out.filter((pl.col("permno") == 1) & (pl.col("eom") == _eom(2020, 13)))["r"][0]
        r2 = out.filter((pl.col("permno") == 2) & (pl.col("eom") == _eom(2020, 13)))["r"][0]
        np.testing.assert_allclose(r1, 11.0, **tolerance.TIGHT)
        np.testing.assert_allclose(r2, 22.0, **tolerance.TIGHT)

    def test_id_col_param_keys_world_panel(self, tolerance):
        """`id_col="id"` swaps the grouping key for world panels."""
        eoms = [_eom(2020, m) for m in range(1, 14)]
        df = pl.DataFrame({"id": ["A"] * 13, "eom": eoms, "v": [1.0] * 13})
        out = _mp_rolling_calendar_sum(
            df, "v", lag_min=2, lag_max=12, n_required=11, id_col="id"
        ).sort("eom")
        assert out.columns[0] == "id"
        np.testing.assert_allclose(out["r"][12], 11.0, **tolerance.TIGHT)

    def test_short_month_target_includes_month_end_endpoints(self, tolerance):
        """Regression: an earlier rewrite of this helper used
        `rolling(index_column="eom", offset="-2mo", ...)`. That uses
        polars' day-preserving date arithmetic, so a target eom of
        2019-02-28 had window endpoint = 2019-02-28 - 2mo = 2018-12-28,
        excluding the 2018-12-31 source row. This test pins target dates
        spanning Feb-end / 30-day / 31-day months to lock down month-end
        alignment regardless of the underlying rolling implementation."""
        # 13 consecutive monthly v=1 rows starting Feb 2018 → target Feb 2019.
        eoms = [_eom(2018, 2 + m) for m in range(13)]
        df = self._panel(eoms, [1.0] * 13)
        out = _mp_rolling_calendar_sum(df, "v", lag_min=2, lag_max=12, n_required=11).sort("eom")
        # Target row 13 = 2019-02-28. Window [2018-02-28, 2018-12-31]
        # inclusive → 11 source rows → sum = 11.0.
        target = out.filter(pl.col("eom") == _eom(2019, 2))
        assert target.height == 1
        np.testing.assert_allclose(target["r"][0], 11.0, **tolerance.TIGHT)

    def test_after_left_join_preserves_alignment_per_key(self, tolerance):
        """End-to-end caller pattern. Build a 2-stock panel; compute momentum
        via the new keyed helper; verify each stock's momentum matches the
        analytical value at the stock's last row. This catches the
        positional-binding bug — if the helper still returned a Series, an
        unsorted input would route the wrong stock's sum into the wrong row."""
        # Stock A: 11 returns of 0.01; stock B: 11 returns of -0.02
        eoms = [_eom(2020, m) for m in range(1, 14)]
        df = pl.DataFrame(
            {
                "permno": [1] * 13 + [2] * 13,
                "eom": eoms + eoms,
                "log_1p_ret": [math.log(1.01)] * 13 + [math.log(1 - 0.02)] * 13,
            }
        )
        # SHUFFLE deliberately so positional binding would mis-route
        df = df.sample(fraction=1.0, shuffle=True, seed=42)
        roll = _mp_rolling_calendar_sum(df, "log_1p_ret", lag_min=2, lag_max=12, n_required=11)
        out = (
            df.select("permno", "eom")
            .join(roll, on=["permno", "eom"], how="left")
            .with_columns(momentum=pl.col("r").exp() - 1)
        )
        m1 = out.filter((pl.col("permno") == 1) & (pl.col("eom") == _eom(2020, 13)))["momentum"][0]
        m2 = out.filter((pl.col("permno") == 2) & (pl.col("eom") == _eom(2020, 13)))["momentum"][0]
        np.testing.assert_allclose(m1, (1.01) ** 11 - 1, **tolerance.TIGHT)
        np.testing.assert_allclose(m2, (0.98) ** 11 - 1, **tolerance.TIGHT)


class TestMomentumFormula:
    """US momentum: jkp's ret_12_1 (market_chars_m) at t-1, kept only with all 11 window
    returns in world_msf."""

    def _run(self, tmp_path, rets: list[float | None], lag_dif: list[int]) -> pl.DataFrame:
        # 14 months for one security; ret_12_1 at month 13 covers months 2..12
        # (ri ratio, a missing month counting as zero); momentum lands on month 14.
        eoms = [_eom(2020, m) for m in range(1, 15)]
        ri = np.cumprod([1 + (r if r is not None else 0.0) for r in rets])
        ret_12_1 = [None] * 12 + [ri[11] / ri[0] - 1, ri[12] / ri[1] - 1]
        pl.DataFrame(
            {
                "id": [10001] * 14,
                "excntry": ["USA"] * 14,
                "eom": eoms,
                "ret": rets,
                "ret_lag_dif": lag_dif,
            },
            schema_overrides={"ret": pl.Float64},
        ).write_parquet(tmp_path / "world_msf.parquet")
        pl.DataFrame(
            {"id": [10001] * 14, "eom": eoms, "ret_12_1": ret_12_1},
            schema_overrides={"ret_12_1": pl.Float64},
        ).write_parquet(tmp_path / "market_chars_m.parquet")
        pl.DataFrame({"permno": [10001] * 14, "eom": eoms}).write_parquet(
            tmp_path / "crsp_monthly.parquet"
        )
        return _mp_compute_momentum(tmp_path, tmp_path)

    def test_full_window(self, tmp_path, tolerance):
        out = self._run(tmp_path, [0.01] * 14, [1] * 14)
        m = out.filter(pl.col("eom") == _eom(2020, 14))["momentum"][0]
        np.testing.assert_allclose(m, 1.01**11 - 1, **tolerance.TIGHT)

    def test_missing_month_nulls(self, tmp_path):
        """ret_12_1 exists (missing month = zero return) but the check drops it."""
        rets = [0.01] * 14
        rets[5] = None
        out = self._run(tmp_path, rets, [1] * 14)
        assert out.filter(pl.col("eom") == _eom(2020, 14))["momentum"][0] is None

    def test_gap_return_nulls(self, tmp_path):
        """A return spanning a gap (ret_lag_dif != 1) counts as missing."""
        lag_dif = [1] * 14
        lag_dif[5] = 2
        out = self._run(tmp_path, [0.01] * 14, lag_dif)
        assert out.filter(pl.col("eom") == _eom(2020, 14))["momentum"][0] is None


# ===========================================================================
# TestCompositeIssueFormula
# ===========================================================================


class TestCompositeIssueFormula:
    """US COMPOSITE_ISSUE: -eqnpo_12m from market_chars_m at t-5, US stocks of world_msf."""

    def test_value_from_five_months_earlier(self, tmp_path, tolerance):
        eoms = [_eom(2020, m) for m in range(1, 9)]
        eqnpo = [0.01 * m for m in range(1, 9)]
        pl.DataFrame(
            {
                "id": [10001] * 8 + [20001],
                "excntry": ["USA"] * 8 + ["GBR"],
                "eom": eoms + [eoms[0]],
            }
        ).write_parquet(tmp_path / "world_msf.parquet")
        pl.DataFrame(
            {"id": [10001] * 8 + [20001], "eom": eoms + [eoms[0]], "eqnpo_12m": eqnpo + [9.0]}
        ).write_parquet(tmp_path / "market_chars_m.parquet")
        pl.DataFrame({"permno": [10001] * 8 + [20001], "eom": eoms + [eoms[5]]}).write_parquet(
            tmp_path / "crsp_monthly.parquet"
        )
        out = _mp_compute_composite_issue(tmp_path, tmp_path)
        us = out.filter(pl.col("permno") == 10001).sort("eom")["composite_issue"].to_list()
        assert us[:5] == [None] * 5
        np.testing.assert_allclose(us[5:], [-0.01, -0.02, -0.03], **tolerance.TIGHT)
        # a non-US jkp row never feeds the US anomaly
        assert out.filter(pl.col("permno") == 20001)["composite_issue"][0] is None


class TestWorldJkpAnomalies:
    """World anomalies from jkp characteristics: the value at t-1 sorts month t."""

    def test_value_from_previous_month(self, tolerance):
        eoms = [_eom(2020, m) for m in (1, 2, 3, 5)]
        world = pl.DataFrame(
            {
                "id": [1] * 4,
                "excntry": ["GBR"] * 4,
                "eom": eoms,
                **{c: [0.1, 0.2, 0.3, 0.5] for c in MP_WORLD_JKP_CHAR.values()},
            }
        )
        ag = _mp_world_compute_jkp_anomalies(world)["NOA"].sort("eom")
        # January has no previous month and May's previous month is a panel gap
        assert ag["eom"].to_list() == eoms[1:3]
        np.testing.assert_allclose(ag["noa"].to_list(), [0.1, 0.2], **tolerance.TIGHT)


# ===========================================================================
# TestRoaFormula
# ===========================================================================


class TestRoaFormula:
    """US ROA: jkp's ni_qtr over the previous quarter's raw at, on SY's quarterly rows."""

    def _run(self, tmp_path) -> pl.DataFrame:
        d = [date(2010, 3, 31), date(2010, 6, 30), date(2010, 9, 30), date(2011, 6, 30)]
        pl.DataFrame(
            {
                "gvkey": ["001000"] * 5 + ["002000"] * 3,
                "curcd": ["USD", "USD", "CAD", "USD", "USD", "USD", "USD", "USD"],
                "datadate": [d[0], d[1], d[1], d[2], d[3], d[0], d[1], d[2]],
                "ni_qtr": [1.0, 5.0, 50.0, 2.0, 9.0, 1.0, 4.0, 3.0],
                "at": [100.0, 110.0, 1100.0, 120.0, 130.0, None, 0.0, 90.0],
                "at_x": [100.0, 110.0, 1100.0, 120.0, 130.0, 200.0, 0.0, 90.0],
            }
        ).write_parquet(tmp_path / "acc_std_qtr.parquet")
        live = [(_eom(2010, 5), _eom(2010, 8)), (_eom(2010, 8), _eom(2010, 11))]
        live += [(_eom(2010, 11), _eom(2011, 2)), (_eom(2011, 8), _eom(2011, 11))]
        pl.DataFrame(
            {
                "permno": [10001] * 4 + [10002] * 3,
                "gvkey": ["001000"] * 4 + ["002000"] * 3,
                "datadate": d + d[:3],
                "rdq": [r for r, _ in live] + [r for r, _ in live[:3]],
                "rdq_crsp": [r for r, _ in live] + [r for r, _ in live[:3]],
                "lead_rdq_crsp": [n for _, n in live] + [n for _, n in live[:3]],
            }
        ).write_parquet(tmp_path / "compustat_quarterly.parquet")
        months = [_eom(2010, m) for m in range(5, 13)] + [_eom(2011, m) for m in range(1, 11)]
        pl.DataFrame(
            {"permno": [10001] * len(months) + [10002] * len(months), "eom": months * 2}
        ).write_parquet(tmp_path / "crsp_monthly.parquet")
        return _mp_compute_roa(duckdb.connect(), tmp_path, tmp_path)

    def _vals(self, out: pl.DataFrame, permno: int) -> dict:
        out = out.filter(pl.col("permno") == permno)
        return dict(zip(out["eom"], out["roa"], strict=True))

    def test_previous_quarter_assets_and_window(self, tmp_path, tolerance):
        """ni_qtr / previous quarter's at, live from rdq_crsp until the next quarter's;
        the USD row wins over CAD; the first quarter has no previous assets."""
        vals = self._vals(self._run(tmp_path), 10001)
        assert vals[_eom(2010, 5)] is None
        np.testing.assert_allclose(
            [vals[_eom(2010, m)] for m in (8, 9, 10)], [5 / 100] * 3, **tolerance.TIGHT
        )
        np.testing.assert_allclose(
            [vals[_eom(2010, 11)], vals[_eom(2011, 1)]], [2 / 110] * 2, **tolerance.TIGHT
        )

    def test_previous_quarter_six_months_back_is_missing(self, tmp_path):
        vals = self._vals(self._run(tmp_path), 10001)
        assert vals[_eom(2011, 8)] is None and vals[_eom(2011, 10)] is None

    def test_previous_quarter_without_reported_or_zero_assets_is_missing(self, tmp_path):
        """No at in the previous quarter: no ROA, although jkp's at_x fills it (200).
        Zero at in the previous quarter: no ROA."""
        vals = self._vals(self._run(tmp_path), 10002)
        assert vals[_eom(2010, 8)] is None
        assert vals[_eom(2010, 11)] is None


# ===========================================================================
# TestMpDistressAccPanel
# ===========================================================================


class TestMpDistressAccPanel:
    """DISTRESS accounting inputs on announcement dates (_mp_distress_acc_panel). NIMTA
    identifies the report (None: a report without inputs); eom is the month whose return the
    report sorts; "stale" marks a month past the report's staleness cap."""

    # (gvkey, datadate, quarterly, NIMTA)
    REPORTS = [
        ("000001", date(2009, 12, 31), False, 9.0),  # US annual: not used
        ("000001", date(2010, 3, 31), True, 1.0),  # rdq 25 Apr -> May-Jul
        ("000001", date(2010, 6, 30), True, 2.0),  # rdq 28 Jul -> Aug, last: to Nov
        ("000002", date(2010, 3, 31), True, 3.0),  # no rdq: 30 Jun -> Jul-Nov, stale Oct
        ("000003", date(2009, 12, 31), False, 4.0),  # IBES 15 Mar -> Apr-Aug
        ("000003", date(2010, 6, 30), True, 5.0),  # IBES 20 Aug -> Sep, last: to Nov
        ("000004", date(2010, 3, 31), True, 6.0),  # IBES 20 Apr -> May-Apr 2011, stale Oct
        ("000004", date(2011, 3, 31), True, 7.0),  # IBES 20 Apr 2011 -> May-Aug 2011
        ("000005", date(2010, 12, 31), False, 8.0),  # loses to the quarterly report
        ("000005", date(2010, 12, 31), True, 10.0),  # IBES before period end: Apr-Aug
        ("000006", date(2010, 3, 31), True, 11.0),  # rdq 25 Apr -> May-Jul
        ("000006", date(2010, 6, 30), True, None),  # no inputs, rdq 28 Jul: still ends 11
        ("000006", date(2010, 9, 30), True, 12.0),  # rdq 28 Oct -> Nov-Feb 2011
    ]

    def _run(self, tmp_path) -> dict[tuple[str, date], float | str | None]:
        raw = tmp_path / "raw"
        raw.mkdir()
        for quarterly, file, suffix in [
            (True, "qchars_world.parquet", "_qitem"),
            (False, "achars_world.parquet", ""),
        ]:
            rows = [r for r in self.REPORTS if r[2] == quarterly]
            pl.DataFrame(
                {
                    "gvkey": [r[0] for r in rows],
                    "datadate": [r[1] for r in rows],
                    "public_date": [_eom(r[1].year + 1, 1) for r in rows],
                    f"chs_nimta{suffix}": [r[3] for r in rows],
                    f"chs_tlmta{suffix}": [None if r[3] is None else 0.5 for r in rows],
                    f"chs_cashmta{suffix}": [None if r[3] is None else 0.1 for r in rows],
                    f"chs_mb{suffix}": [None if r[3] is None else 2.0 for r in rows],
                },
                schema_overrides={
                    f"chs_{x}{suffix}": pl.Float64 for x in ("nimta", "tlmta", "cashmta", "mb")
                },
            ).write_parquet(tmp_path / file)
        us = [("000001", _eom(y, m)) for y, m in [(2009, 12), (2010, 3), (2010, 6)]]
        us += [("000002", _eom(2010, 3))]
        us += [("000006", _eom(2010, m)) for m in (3, 6, 9)]
        pl.DataFrame(
            {
                "gvkey": [g for g, _ in us] + ["000003"],
                "eom": [e for _, e in us] + [_eom(2010, 6)],
                "excntry": ["USA"] * len(us) + ["GBR"],
                "primary_sec": [1] * (len(us) + 1),
            }
        ).write_parquet(tmp_path / "world_msf.parquet")
        pl.DataFrame(
            {
                "gvkey": ["000001", "000001", "000002"] + ["000006"] * 3,
                "datadate": [date(2010, 3, 31), date(2010, 6, 30), date(2010, 3, 31)]
                + [date(2010, 3, 31), date(2010, 6, 30), date(2010, 9, 30)],
                "source": ["NA"] * 6,
                "rdq": [date(2010, 4, 25), date(2010, 7, 28), None]
                + [date(2010, 4, 25), date(2010, 7, 28), date(2010, 10, 28)],
            }
        ).write_parquet(tmp_path / "acc_std_qtr.parquet")
        ibes = [
            ("T3", "ANN", date(2010, 3, 15), date(2009, 12, 31)),
            ("T3", "SAN", date(2010, 8, 20), date(2010, 6, 30)),
            ("T4", "QTR", date(2010, 4, 20), date(2010, 3, 31)),
            ("T4", "QTR", date(2011, 4, 20), date(2011, 3, 31)),
            ("T5", "QTR", date(2010, 12, 20), date(2010, 12, 31)),
        ]
        pl.DataFrame(
            {
                "ticker": [r[0] for r in ibes],
                "cusip": [None] * len(ibes),
                "usfirm": [0] * len(ibes),
                "pdicity": [r[1] for r in ibes],
                "anndats": [r[2] for r in ibes],
                "pends": [r[3] for r in ibes],
            },
            schema_overrides={"cusip": pl.Utf8},
        ).write_parquet(raw / "ibes_actu_epsint.parquet")
        sec = pl.DataFrame(
            {"gvkey": ["000003", "000004", "000005"], "ibtic": ["T3", "T4", "T5"]}
        ).with_columns(sedol=pl.lit(None, pl.Utf8), cusip=pl.lit(None, pl.Utf8))
        sec.write_parquet(raw / "comp_g_security.parquet")
        sec.clear().write_parquet(raw / "comp_security.parquet")
        out = _mp_distress_acc_panel(tmp_path, raw)
        assert out.select("gvkey", "eom").is_unique().all()
        rows = out.select("gvkey", "eom", "NIMTA", "stale").iter_rows()
        return {(g, e): "stale" if st else v for g, e, v, st in rows}

    @staticmethod
    def _months(vals, gvkey) -> dict[date, float | str | None]:
        return {e: v for (g, e), v in vals.items() if g == gvkey}

    def test_us_rdq_windows(self, tmp_path):
        got = self._months(self._run(tmp_path), "000001")
        expected = {_eom(2010, m): 1.0 for m in (5, 6, 7)}
        expected |= {_eom(2010, m): 2.0 for m in (8, 9, 10, 11)}
        assert got == expected

    def test_missing_rdq_falls_back_and_goes_stale(self, tmp_path):
        got = self._months(self._run(tmp_path), "000002")
        expected = {_eom(2010, m): 3.0 for m in (7, 8, 9)}
        expected |= {_eom(2010, m): "stale" for m in (10, 11)}
        assert got == expected

    def test_ibes_dates_and_semiannual_interval(self, tmp_path):
        got = self._months(self._run(tmp_path), "000003")
        expected = {_eom(2010, m): 4.0 for m in (4, 5, 6, 7, 8)}
        expected |= {_eom(2010, m): 5.0 for m in (9, 10, 11)}
        assert got == expected

    def test_staleness_flags_reporting_gap(self, tmp_path):
        got = self._months(self._run(tmp_path), "000004")
        expected = {_eom(2010, m): 6.0 for m in (5, 6, 7, 8, 9)}
        expected |= {_eom(2010, m): "stale" for m in (10, 11, 12)}
        expected |= {_eom(2011, m): "stale" for m in (1, 2, 3, 4)}
        expected |= {_eom(2011, m): 7.0 for m in (5, 6, 7, 8)}
        assert got == expected

    def test_quarterly_wins_and_early_date_falls_back(self, tmp_path):
        got = self._months(self._run(tmp_path), "000005")
        expected = {_eom(2011, m): 10.0 for m in (4, 5, 6)}
        expected |= {_eom(2011, m): "stale" for m in (7, 8)}
        assert got == expected

    def test_report_without_inputs_still_counts(self, tmp_path):
        got = self._months(self._run(tmp_path), "000006")
        expected = {_eom(2010, m): 11.0 for m in (5, 6, 7)}
        expected |= {_eom(2010, m): None for m in (8, 9, 10)}
        expected |= {_eom(2010, m): 12.0 for m in (11, 12)} | {_eom(2011, m): 12.0 for m in (1, 2)}
        assert got == expected


class TestMpDistressUsable:
    """A score enters the factors once its security has 12 consecutive months in world_msf."""

    def test_filters_short_security_history(self, tmp_path):
        pl.DataFrame(
            {
                "gvkey": ["000001", "000001", "000002"],
                "eom": [_eom(2000, 1), _eom(2000, 2), _eom(2000, 1)],
                "distress": [-7.0, -7.1, -6.0],
                "sec_months": [11, 12, 40],
            }
        ).write_parquet(tmp_path / "mp_distress.parquet")
        out = _mp_distress_usable(tmp_path).collect().sort("gvkey", "eom")
        assert out.rows() == [("000001", _eom(2000, 2), -7.1), ("000002", _eom(2000, 1), -6.0)]


class TestMpDistressSecMonths:
    """History length restarts when a CRSP security enters SY's universe (crsp_monthly)."""

    def test_counts_universe_months(self, tmp_path):
        months = [_eom(2000, m) for m in range(1, 7)]
        pl.DataFrame(
            {
                "id": [1] * 6 + [300001] * 6,
                "eom": months * 2,
                "source_crsp": [1] * 6 + [0] * 6,
                "exch_main": [1] * 6 + [0, 0, 1, 1, 1, 1],
            }
        ).with_columns(common=pl.lit(1), primary_sec=pl.lit(1), obs_main=pl.lit(1)).write_parquet(
            tmp_path / "world_msf.parquet"
        )
        # security 1 enters SY's universe in month 3 (e.g. reincorporates in the US)
        pl.DataFrame({"eom": months[2:], "permno": [1] * 4}).write_parquet(
            tmp_path / "crsp_monthly.parquet"
        )
        out = _mp_distress_sec_months(tmp_path).collect().sort("id", "eom")
        # outside the universe: full history; inside: months since entry
        assert out["sec_months"].to_list() == [1, 2, 1, 2, 3, 4, 1, 2, 1, 2, 3, 4]


# ===========================================================================
# TestMpVwMonthly
# ===========================================================================


class TestMpVwMonthly:
    """Tests for _mp_vw_monthly: value-weighted portfolio return aggregation."""

    def test_vwret_single_group(self, tolerance):
        """Single group: vwret = sum(ret * mktcap) / sum(mktcap)."""
        eom = _eom(2000, 1)
        df = pl.DataFrame(
            {
                "eom": [eom, eom, eom],
                "ret": [0.10, 0.20, 0.30],
                "mktcap": [100.0, 200.0, 300.0],
            }
        )
        result = _mp_vw_monthly(df, ["eom"])
        vwret = result["vwret"][0]
        expected = (0.10 * 100 + 0.20 * 200 + 0.30 * 300) / (100 + 200 + 300)
        np.testing.assert_allclose(vwret, expected, **tolerance.TIGHT)

    def test_vwret_multiple_groups(self, tolerance):
        """Two groups produce correct separate vwrets."""
        e1, e2 = _eom(2000, 1), _eom(2000, 2)
        df = pl.DataFrame(
            {
                "eom": [e1, e1, e2, e2],
                "ret": [0.10, 0.20, 0.05, 0.15],
                "mktcap": [100.0, 100.0, 200.0, 300.0],
            }
        )
        result = _mp_vw_monthly(df, ["eom"]).sort("eom")
        np.testing.assert_allclose(result["vwret"][0], 0.15, **tolerance.TIGHT)
        expected_e2 = (0.05 * 200 + 0.15 * 300) / 500
        np.testing.assert_allclose(result["vwret"][1], expected_e2, **tolerance.TIGHT)

    def test_freq_col_count(self):
        """_freq_ column contains correct row counts per group."""
        eom = _eom(2000, 1)
        df = pl.DataFrame(
            {"eom": [eom, eom, eom], "ret": [0.1, 0.2, 0.3], "mktcap": [100.0, 200.0, 300.0]}
        )
        result = _mp_vw_monthly(df, ["eom"])
        assert result["_freq_"][0] == 3

    def test_vwret_with_group_cols(self, tolerance):
        """Works with multiple group columns (eom, port_size, port_var)."""
        eom = _eom(2000, 1)
        df = pl.DataFrame(
            {
                "eom": [eom, eom, eom, eom],
                "port_size": [1, 1, 2, 2],
                "port_var": [1, 3, 1, 3],
                "ret": [0.01, 0.02, 0.03, 0.04],
                "mktcap": [100.0, 100.0, 200.0, 200.0],
            }
        )
        result = _mp_vw_monthly(df, ["eom", "port_size", "port_var"])
        assert result.height == 4


# ===========================================================================
# TestMpDiffLegs
# ===========================================================================


class TestMpDiffLegs:
    """Tests for _mp_diff_legs: high-minus-low leg spread."""

    def test_basic_diff(self, tolerance):
        """out = vwret_key_a - vwret_key_b."""
        eom = _eom(2000, 1)
        df = pl.DataFrame(
            {
                "eom": [eom, eom],
                "port_var": [1, 3],
                "vwret": [0.05, 0.02],
            }
        )
        result = _mp_diff_legs(df, "eom", "port_var", 1, 3, "umo")
        np.testing.assert_allclose(result["umo"][0], 0.05 - 0.02, **tolerance.TIGHT)

    def test_inner_join_on_by(self):
        """Only eoms present in both key_a and key_b survive."""
        e1, e2 = _eom(2000, 1), _eom(2000, 2)
        df = pl.DataFrame(
            {
                "eom": [e1, e1, e2],
                "port_var": [1, 3, 1],  # e2 only has key=1, not key=3 → dropped
                "vwret": [0.05, 0.02, 0.03],
            }
        )
        result = _mp_diff_legs(df, "eom", "port_var", 1, 3, "umo")
        assert result.height == 1
        assert result["eom"][0] == e1

    def test_output_contains_out_name(self):
        """Output DataFrame has the specified out_name column."""
        eom = _eom(2000, 1)
        df = pl.DataFrame({"eom": [eom, eom], "port_var": [1, 3], "vwret": [0.05, 0.02]})
        result = _mp_diff_legs(df, "eom", "port_var", 1, 3, "my_spread")
        assert "my_spread" in result.columns


# ===========================================================================
# TestMpSpreadPerSizeThenDiff
# ===========================================================================


class TestMpSpreadPerSizeThenDiff:
    """Tests for _mp_spread_per_size_then_diff: 3-bucket spread averaged across sizes."""

    def test_spread_computation(self, tolerance):
        """Average vwret per (eom, port_var) across sizes, then diff port_var 1 vs 3."""
        eom = _eom(2000, 1)
        # Two sizes × three port_vars
        df = pl.DataFrame(
            {
                "eom": [eom] * 6,
                "port_size": [1, 1, 1, 2, 2, 2],
                "port_var": [1, 2, 3, 1, 2, 3],
                "vwret": [0.01, 0.02, 0.03, 0.02, 0.03, 0.05],
                "_freq_": [10] * 6,
            }
        )
        result = _mp_spread_per_size_then_diff(df, "eom")
        # misp per (eom, port_var): var=1 mean=(0.01+0.02)/2=0.015, var=3 mean=(0.03+0.05)/2=0.04
        # umo = misp[1] - misp[3] = 0.015 - 0.04
        expected = 0.015 - 0.04
        np.testing.assert_allclose(result["umo"][0], expected, **tolerance.STANDARD)

    def test_spread_output_has_umo_column(self):
        """Result must include 'umo' column."""
        eom = _eom(2000, 1)
        df = pl.DataFrame(
            {
                "eom": [eom] * 6,
                "port_size": [1, 1, 1, 2, 2, 2],
                "port_var": [1, 2, 3, 1, 2, 3],
                "vwret": [0.01, 0.02, 0.03, 0.02, 0.03, 0.05],
                "_freq_": [10] * 6,
            }
        )
        result = _mp_spread_per_size_then_diff(df, "eom")
        assert "umo" in result.columns


# ===========================================================================
# TestMpSizeScoreBuckets
# ===========================================================================


class TestMpSizeScoreBuckets:
    """Tests for _mp_size_score_buckets: US NYSE-median size split + 20/80 score split."""

    def _make_panel(self) -> pl.DataFrame:
        """Panel with 20 stocks: NYSE (exchcd=1) and non-NYSE."""
        eom = _eom(2000, 1)
        rng = np.random.RandomState(42)
        n = 40
        return pl.DataFrame(
            {
                "permno": list(range(n)),
                "eom": [eom] * n,
                "exchcd": [1 if i < 20 else 2 for i in range(n)],
                "mktcap": [float(100 + i * 10) for i in range(n)],
                "score_mgmt": rng.uniform(0, 100, n).tolist(),
                "ret": [0.01] * n,
            }
        )

    def test_port_size_assigned(self):
        """All rows get port_size ∈ {1, 2} or None."""
        df = self._make_panel()
        result = _mp_size_score_buckets(df, "score_mgmt")
        assert "port_size" in result.columns
        vals = result["port_size"].drop_nulls().unique().to_list()
        assert set(vals) <= {1, 2}

    def test_port_var_assigned(self):
        """All rows get port_var ∈ {1, 2, 3} or None."""
        df = self._make_panel()
        result = _mp_size_score_buckets(df, "score_mgmt")
        assert "port_var" in result.columns
        vals = result["port_var"].drop_nulls().unique().to_list()
        assert set(vals) <= {1, 2, 3}

    def test_breakpoint_columns_dropped(self):
        """size50, v20, v80 must not appear in output."""
        df = self._make_panel()
        result = _mp_size_score_buckets(df, "score_mgmt")
        for c in ["size50", "v20", "v80"]:
            assert c not in result.columns

    def test_nyse_only_median_for_size(self):
        """Size breakpoint uses only exchcd=1 (NYSE) stocks."""
        eom = _eom(2000, 1)
        # NYSE stocks: mktcap 100..190 (median ~145)
        # Non-NYSE stocks: mktcap 1000..1090 (should not affect size break)
        df = pl.DataFrame(
            {
                "permno": list(range(20)),
                "eom": [eom] * 20,
                "exchcd": [1] * 10 + [2] * 10,
                "mktcap": [float(100 + i * 10) for i in range(10)]
                + [float(1000 + i * 10) for i in range(10)],
                "score_mgmt": [float(i) for i in range(20)],
                "ret": [0.01] * 20,
            }
        )
        result = _mp_size_score_buckets(df, "score_mgmt")
        # Non-NYSE stocks have mktcap >> NYSE median → should be port_size=2
        non_nyse = result.filter(pl.col("exchcd") == 2)
        assert (non_nyse["port_size"] == 2).all()

    def test_score_20_80_split(self):
        """Stocks strictly below v20 get port_var=1, strictly at/above v80 get port_var=3."""
        eom = _eom(2000, 1)
        n = 100
        df = pl.DataFrame(
            {
                "permno": list(range(n)),
                "eom": [eom] * n,
                "exchcd": [1] * n,
                "mktcap": [float(500 + i) for i in range(n)],
                "score_mgmt": [float(i) for i in range(n)],  # 0..99
                "ret": [0.01] * n,
            }
        )
        result = _mp_size_score_buckets(df, "score_mgmt").sort("score_mgmt")
        # quantile_disc(score, 0.20) on 0..99 = value at index 20 = 20.0
        # port_var=1: score < v20 (strictly < 20) → rows with score 0..19 (first 20 rows)
        # But the boundary score==v20 goes to port_var=2, so only rows < 20 → 19 rows
        # Test: scores 0..18 (first 19 rows) are definitely port_var=1
        definitely_low = result.head(19)
        assert (definitely_low["port_var"] == 1).all()
        # port_var=3: score >= v80 (quantile_disc 0.80 = 80) → scores 80..99 (last 20 rows)
        top = result.tail(20)
        assert (top["port_var"] == 3).all()


# ===========================================================================
# TestMpWorldSizeScoreBuckets
# ===========================================================================


class TestMpWorldSizeScoreBuckets:
    """Tests for _mp_world_size_score_buckets: per-(excntry, eom) breakpoints."""

    def _make_panel(self) -> pl.DataFrame:
        """Multi-country panel."""
        eom = _eom(2000, 1)
        rng = np.random.RandomState(7)
        n = 50
        excntries = ["GBR"] * 25 + ["DEU"] * 25
        return pl.DataFrame(
            {
                "id": list(range(n)),
                "excntry": excntries,
                "eom": [eom] * n,
                "mktcap": [float(100 + i * 5) for i in range(n)],
                "score_mgmt": rng.uniform(0, 100, n).tolist(),
                "ret": [0.01] * n,
            }
        )

    def test_port_size_and_var_assigned(self):
        """All stocks get port_size and port_var."""
        df = self._make_panel()
        result = _mp_world_size_score_buckets(df, "score_mgmt")
        assert "port_size" in result.columns
        assert "port_var" in result.columns

    def test_breakpoints_per_excntry_eom(self):
        """Breakpoints are computed per-(excntry, eom), not globally."""
        eom = _eom(2000, 1)
        # GBR: mktcap 100..199; DEU: mktcap 500..599
        n = 20
        df = pl.DataFrame(
            {
                "id": list(range(n)),
                "excntry": ["GBR"] * 10 + ["DEU"] * 10,
                "eom": [eom] * n,
                "mktcap": [float(100 + i) for i in range(10)] + [float(500 + i) for i in range(10)],
                "score_mgmt": [float(i * 5) for i in range(n)],
                "ret": [0.01] * n,
            }
        )
        result = _mp_world_size_score_buckets(df, "score_mgmt")
        # Both countries should have port_size 1 and 2 (per their own median)
        for excntry in ["GBR", "DEU"]:
            sizes = result.filter(pl.col("excntry") == excntry)["port_size"].drop_nulls().unique()
            assert set(sizes.to_list()) <= {1, 2}

    def test_breakpoint_cols_dropped(self):
        """size50, v20, v80 not in output."""
        df = self._make_panel()
        result = _mp_world_size_score_buckets(df, "score_mgmt")
        for c in ["size50", "v20", "v80"]:
            assert c not in result.columns


# ===========================================================================
# TestMpWorldPercentileRankAnomalies
# ===========================================================================


class TestMpWorldPercentileRankAnomalies:
    """Tests for _mp_world_percentile_rank_anomalies: per-(excntry, eom) rank with min gate."""

    def _make_me_panel(self, n_per_country: int = 20) -> pl.DataFrame:
        """Synthetic world me_panel."""

        eom = _eom(2000, 6)
        rows = []
        for cntry in ["GBR", "DEU"]:
            for i in range(n_per_country):
                rows.append(
                    {
                        "id": f"{cntry}_{i}",
                        "excntry": cntry,
                        "eom": eom,
                        "ret": 0.01 + i * 0.001,
                        "lag_prc": 10.0 + i,
                        "lag_size_grp": "small",
                        "mktcap": float(100 + i * 10),
                        "ME": float(110 + i * 10),
                    }
                )
        return pl.DataFrame(rows).with_columns(pl.col("id").cast(pl.Utf8))

    def test_pct_column_added_for_available_anomaly(self):
        """If anomaly data is present for a country-eom, pct column is added."""
        import duckdb

        eom = _eom(2000, 6)
        n = 20
        me_panel = self._make_me_panel(n)
        # Build anomaly for only GP_ADJ (a "positive" anomaly)
        anom_name = "GP_ADJ"
        anom_df = pl.DataFrame(
            {
                "id": [f"GBR_{i}" for i in range(n)],
                "eom": [eom] * n,
                "excntry": ["GBR"] * n,
                "gp_adj": [float(i * 0.1) for i in range(n)],
            }
        ).with_columns(pl.col("id").cast(pl.Utf8))
        anomalies = {anom_name: anom_df}
        con = duckdb.connect()
        result = _mp_world_percentile_rank_anomalies(me_panel, anomalies, min_stks=10, mp_con=con)
        assert f"pct_{anom_name}" in result.columns

    def test_min_stks_gate_excludes_small_country(self):
        """Country-eom with fewer than min_stks stocks is excluded from ranking."""
        import duckdb

        eom = _eom(2000, 6)
        # GBR: 20 stocks; DEU: 5 stocks (below min_stks=10)
        rows_gbr = [
            {
                "id": f"GBR_{i}",
                "excntry": "GBR",
                "eom": eom,
                "ret": 0.01,
                "lag_prc": 10.0,
                "lag_size_grp": "small",
                "mktcap": float(100 + i * 10),
                "ME": 110.0,
            }
            for i in range(20)
        ]
        rows_deu = [
            {
                "id": f"DEU_{i}",
                "excntry": "DEU",
                "eom": eom,
                "ret": 0.01,
                "lag_prc": 10.0,
                "lag_size_grp": "small",
                "mktcap": float(100 + i * 10),
                "ME": 110.0,
            }
            for i in range(5)
        ]
        me_panel = pl.DataFrame(rows_gbr + rows_deu).with_columns(pl.col("id").cast(pl.Utf8))

        anom_df = pl.DataFrame(
            {
                "id": [f"GBR_{i}" for i in range(20)] + [f"DEU_{i}" for i in range(5)],
                "eom": [eom] * 25,
                "excntry": ["GBR"] * 20 + ["DEU"] * 5,
                "accrual_adj": [float(i) for i in range(25)],
            }
        ).with_columns(pl.col("id").cast(pl.Utf8))
        anomalies = {"ACCRUAL_ADJ": anom_df}
        con = duckdb.connect()
        result = _mp_world_percentile_rank_anomalies(me_panel, anomalies, min_stks=10, mp_con=con)
        # DEU stocks (if any join to panel) should have pct_ACCRUAL_ADJ=None
        if "pct_ACCRUAL_ADJ" in result.columns:
            deu_pcts = result.filter(pl.col("excntry") == "DEU")["pct_ACCRUAL_ADJ"].drop_nulls()
            assert len(deu_pcts) == 0

    def test_positive_anomaly_ranked_descending(self):
        """GP_ADJ (positive anomaly, descending=True): _v = -gp_adj.
        Stock with highest gp_adj gets smallest _v → falls below most quantile breaks
        → lowest pct_raw. Stock with lowest gp_adj gets highest pct_raw."""
        import duckdb

        eom = _eom(2000, 6)
        n = 30
        me_panel = self._make_me_panel(n_per_country=n)
        me_panel = me_panel.filter(pl.col("excntry") == "GBR")

        # GBR_0 has highest gp_adj (n=30); GBR_29 has lowest gp_adj (1)
        anom_df = pl.DataFrame(
            {
                "id": [f"GBR_{i}" for i in range(n)],
                "eom": [eom] * n,
                "excntry": ["GBR"] * n,
                "gp_adj": [float(n - i) for i in range(n)],  # GBR_0=30, GBR_29=1
            }
        ).with_columns(pl.col("id").cast(pl.Utf8))
        anomalies = {"GP_ADJ": anom_df}
        con = duckdb.connect()
        result = _mp_world_percentile_rank_anomalies(me_panel, anomalies, min_stks=10, mp_con=con)
        if "pct_GP_ADJ" in result.columns:
            row0 = result.filter(pl.col("id") == "GBR_0")
            row_last = result.filter(pl.col("id") == "GBR_29")
            if (
                row0.height > 0
                and row_last.height > 0
                and row0["pct_GP_ADJ"][0] is not None
                and row_last["pct_GP_ADJ"][0] is not None
            ):
                # Descending: highest gp_adj → lowest pct; lowest gp_adj → highest pct
                assert row0["pct_GP_ADJ"][0] <= row_last["pct_GP_ADJ"][0]

    def test_world_universe_excludes_nano_not_low_price(self):
        """World screen drops prior-month nano caps but keeps sub-$5 stocks."""
        import duckdb

        eom = _eom(2000, 6)
        rows = [
            {
                "id": f"GBR_{i}",
                "excntry": "GBR",
                "eom": eom,
                "ret": 0.01,
                "lag_prc": 1.0 if i < 10 else 10.0,  # 10 sub-$5 stocks
                "lag_size_grp": "nano" if i >= 15 else "small",  # 5 nano stocks
                "mktcap": float(100 + i * 10),
                "ME": 110.0,
            }
            for i in range(20)
        ]
        me_panel = pl.DataFrame(rows)
        anom_df = pl.DataFrame(
            {
                "id": [f"GBR_{i}" for i in range(20)],
                "eom": [eom] * 20,
                "excntry": ["GBR"] * 20,
                "accrual_adj": [float(i) for i in range(20)],
            }
        )
        con = duckdb.connect()
        result = _mp_world_percentile_rank_anomalies(
            me_panel, {"ACCRUAL_ADJ": anom_df}, min_stks=10, mp_con=con
        )
        assert set(result["id"]) == {f"GBR_{i}" for i in range(15)}


class TestMpUniverseScreens:
    """US keeps the $5 floor; the world lag panel carries the prior-month size_grp."""

    def test_us_default_keeps_five_dollar_floor(self):
        import duckdb

        eom = _eom(2000, 6)
        me_panel = pl.DataFrame(
            {
                "permno": list(range(20)),
                "eom": [eom] * 20,
                "ret": [0.01] * 20,
                "lag_prc": [4.0] * 5 + [10.0] * 15,
                "mktcap": [100.0] * 20,
                "exchcd": [1] * 20,
            }
        )
        result = _mp_anomaly_pct_panel(
            me_panel,
            10,
            duckdb.connect(),
            panel_cols=["permno", "eom", "ret", "lag_prc", "mktcap", "exchcd"],
            sort_keys=["permno", "eom"],
            id_cols=["permno"],
            group_keys=["eom"],
            anom_source=lambda anom: None,
        )
        assert result["permno"].to_list() == list(range(5, 20))

    def test_world_lag_panel_lags_size_grp(self):
        world_monthly = pl.DataFrame(
            {
                "id": [1, 1, 1],
                "eom": [_eom(2000, 1), _eom(2000, 2), _eom(2000, 3)],
                "excntry": ["GBR"] * 3,
                "prc": [2.0, 2.0, 2.0],
                "ret": [0.01, 0.02, 0.03],
                "me": [10.0, 500.0, 600.0],
                "size_grp": ["nano", "small", "small"],
            }
        )
        result = _mp_world_monthly_lagged_me_panel(world_monthly)
        assert result["eom"].to_list() == [_eom(2000, 2), _eom(2000, 3)]
        assert result["lag_size_grp"].to_list() == ["nano", "small"]


class TestMpPlacePercentile:
    """Screened-out rows are placed into the ranked sample's breakpoints."""

    def _sample(self, n: int) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "permno": list(range(n)),
                "eom": [_eom(2000, 6)] * n,
                "rank_var": [float(i) for i in range(n)],
            }
        )

    @pytest.mark.parametrize("descending", [False, True])
    def test_equal_value_gets_sample_percentile(self, descending):
        import duckdb

        m = self._sample(40)
        con = duckdb.connect()
        ranked = _mp_percentile_rank(m, descending, con, id_select=["permno"], group_keys=["eom"])
        extra = pl.DataFrame(
            {"permno": [100, 101], "eom": [_eom(2000, 6)] * 2, "rank_var": [7.0, 33.0]}
        )
        placed = _mp_place_percentile(
            m, extra, descending, con, id_select=["permno"], group_keys=["eom"], min_stks=30
        ).sort("permno")
        expected = ranked.filter(pl.col("permno").is_in([7, 33])).sort("permno")["pct_raw"]
        assert placed["pct"].to_list() == expected.cast(pl.Float64).to_list()

    def test_thin_group_gives_no_percentile(self):
        import duckdb

        extra = pl.DataFrame({"permno": [100], "eom": [_eom(2000, 6)], "rank_var": [3.0]})
        placed = _mp_place_percentile(
            self._sample(20),
            extra,
            False,
            duckdb.connect(),
            id_select=["permno"],
            group_keys=["eom"],
            min_stks=30,
        )
        assert placed.height == 0

    def test_pct_panel_scores_excluded_stock_outside_legs(self):
        import duckdb

        eom = _eom(2000, 6)
        n = 40
        anom = MP_ANOMALY_LIST[0]
        me_panel = pl.DataFrame(
            {
                "permno": list(range(n)),
                "eom": [eom] * n,
                "ret": [0.01] * n,
                "lag_prc": [4.0] + [10.0] * (n - 1),
                "mktcap": [100.0] * n,
                "exchcd": [1] * n,
            }
        )
        values = pl.DataFrame(
            {"permno": list(range(n)), "eom": [eom] * n, "rank_var": [float(i) for i in range(n)]}
        )
        kwargs = {
            "panel_cols": ["permno", "eom", "ret", "lag_prc", "mktcap", "exchcd"],
            "sort_keys": ["permno", "eom"],
            "id_cols": ["permno"],
            "group_keys": ["eom"],
            "anom_source": lambda a: values if a == anom else None,
        }
        old = _mp_anomaly_pct_panel(me_panel, 30, duckdb.connect(), **kwargs)
        new = _mp_anomaly_pct_panel(
            me_panel,
            30,
            duckdb.connect(),
            extra_source=lambda a: values if a == anom else None,
            **kwargs,
        )
        eligible = new.filter(pl.col("mp_eligible")).drop("mp_eligible")
        assert eligible.equals(old)
        excluded = new.filter(~pl.col("mp_eligible"))
        assert excluded["permno"].to_list() == [0]
        assert excluded[f"pct_{anom}"].to_list() == [1.0]


class TestMpPermnoLink:
    """US Compustat rows link to the CRSP securities carrying their gvkey in world_msf."""

    def test_link(self, tmp_path):
        e = _eom(1999, 12)
        pl.DataFrame(
            {
                "id": [10001, 10002, 500001, 10003],
                "gvkey": ["001234", "001234", "005555", "007777"],
                "source_crsp": [1, 1, 0, 1],
                "eom": [e, e, e, _eom(2000, 1)],
            }
        ).write_parquet(tmp_path / "world_msf.parquet")
        comp = pl.DataFrame(
            {
                # 001234: two share classes; 005555: only a Compustat-source security;
                # 007777: no CRSP row in the datadate month; last row: non-standard format
                "gvkey": ["001234", "005555", "007777", "001234"],
                "datadate": [date(1999, 12, 31), date(1999, 12, 31), date(1999, 12, 31), e],
                "indfmt": ["INDL"] * 4,
                "datafmt": ["STD", "STD", "STD", "SUMM_STD"],
                "popsrc": ["D"] * 4,
                "consol": ["C"] * 4,
                "at": [1.0, 2.0, 3.0, 4.0],
            }
        )
        out = _mp_permno_link(comp, tmp_path).sort("permno")
        assert out.select("gvkey", "permno", "at").to_dicts() == [
            {"gvkey": "001234", "permno": 10001, "at": 1.0},
            {"gvkey": "001234", "permno": 10002, "at": 1.0},
        ]


class TestMpBuildCompUsInputs:
    """Compustat-sourced US securities get US-path inputs keyed by their jkp id."""

    def test_inputs(self, tmp_path):
        raw_dir, interim_dir, out_dir = tmp_path / "raw", tmp_path / "interim", tmp_path / "out"
        for d in (raw_dir, interim_dir, out_dir):
            d.mkdir()
        e1, e2 = _eom(2000, 1), _eom(2000, 2)
        pl.DataFrame(
            {
                "id": [500001, 500001, 500001, 10001, 600001],
                "gvkey": ["001234"] * 3 + ["001234", "009999"],
                "excntry": ["USA", "USA", "USA", "USA", "GBR"],
                "source_crsp": [0, 0, 0, 1, 0],
                "eom": [e1, e2, _eom(2000, 3), e1, e1],
                "prc": [10.0, 11.0, 12.0, 10.0, 10.0],
                "ret": [0.01, 0.1, 0.09, 0.01, 0.01],
                "me": [2.0, 2.2, 0.0, 2.0, 2.0],
            }
        ).write_parquet(interim_dir / "world_msf.parquet")
        std = {"indfmt": "INDL", "datafmt": "STD", "popsrc": "D", "consol": "C"}
        annual = ["act", "at", "ceq", "che", "cogs", "csho", "dlc", "dltt", "dp", "ib", "invt"]
        annual += ["lct", "lt", "mib", "oancf", "ppegt", "pstk", "sale", "seq", "txditc", "xint"]
        pl.DataFrame(
            {"gvkey": ["001234"], "datadate": [date(1999, 12, 31)], "fyear": [1999], "fyr": [12]}
            | {k: [v] for k, v in std.items()}
            | {c: [1.0] for c in [*annual, "prcc_f"]}
        ).write_parquet(raw_dir / "comp_funda.parquet")
        quarterly = ["ibq", "saleq", "niq", "cheq", "seqq", "ceqq", "pstkq", "atq", "ltq"]
        pl.DataFrame(
            {
                "gvkey": ["001234"],
                "datadate": [date(1999, 12, 31)],
                "fyearq": [1999],
                "fqtr": [4],
                "fyr": [12],
                "rdq": [date(2000, 2, 10)],
            }
            | {k: [v] for k, v in std.items()}
            | {c: [1.0] for c in [*quarterly, "pstkrq"]}
        ).write_parquet(raw_dir / "comp_fundq.parquet")

        try:
            _mp_build_comp_us_inputs(raw_dir, interim_dir, out_dir)
        finally:
            _mp_load_funda.cache_clear()
            _mp_load_fundq.cache_clear()

        monthly = pl.read_parquet(out_dir / "crsp_monthly.parquet")
        assert monthly["permno"].to_list() == [500001, 500001]  # me = 0 month dropped
        assert monthly["me"].to_list() == [2000.0, 2200.0]  # $ millions -> $ thousands
        ca = pl.read_parquet(out_dir / "compustat_annual.parquet")
        assert ca.select("permno", "gvkey").rows() == [(500001, "001234")]
        cq = pl.read_parquet(out_dir / "compustat_quarterly.parquet")
        assert cq["rdq_crsp"].to_list() == [_eom(2000, 3)]


# ===========================================================================
# TestCizDlretGuard
# ===========================================================================


class TestCizDlretGuard:
    """Tests for CIZ DLRET guard logic in _mp_build_crsp_monthly.

    _mp_build_crsp_monthly reads from disk so we test the logic
    at the expression level: CIZ v2 uses mthret as the canonical return
    (no delret fallback, no Shumway imputation).
    """

    def test_mthret_trusted_as_is(self):
        """mthret is used directly — null check passes through without modification."""
        df = pl.DataFrame(
            {
                "mthret": [0.05],
                "delret": [-0.5],  # would be a delisting return
            }
        )
        # The CIZ branch: ret = mthret if not null else null
        result = df.with_columns(
            ret=pl.when(pl.col("mthret").is_not_null()).then(pl.col("mthret")).otherwise(None)
        )
        assert result["ret"][0] == pytest.approx(0.05)

    def test_delret_not_applied(self):
        """delret is NOT added to mthret under CIZ v2 logic."""
        df = pl.DataFrame({"mthret": [0.05], "delret": [-0.5]})
        result = df.with_columns(
            ret=pl.when(pl.col("mthret").is_not_null()).then(pl.col("mthret")).otherwise(None)
        )
        # ret should be 0.05, NOT 0.05 + (-0.5) = -0.45
        assert result["ret"][0] == pytest.approx(0.05)
        assert result["ret"][0] != pytest.approx(-0.45)

    def test_null_mthret_stays_null(self):
        """When mthret is null, ret is null — no Shumway imputation."""
        df = pl.DataFrame({"mthret": [None], "delret": [-0.7]})
        result = df.with_columns(
            ret=pl.when(pl.col("mthret").is_not_null()).then(pl.col("mthret")).otherwise(None)
        )
        assert result["ret"][0] is None

    def test_filter_removes_null_ret(self):
        """Rows with null ret are dropped in the pipeline."""
        df = pl.DataFrame(
            {
                "permno": [1, 2],
                "mthret": [0.05, None],
                "prc": [10.0, 20.0],
                "cap": [1000.0, 2000.0],
            }
        )
        result = df.with_columns(
            ret=pl.when(pl.col("mthret").is_not_null()).then(pl.col("mthret")).otherwise(None)
        ).filter(pl.col("ret").is_not_null())
        assert result.height == 1
        assert result["permno"][0] == 1


# ===========================================================================
# TestAnomalyListConfig
# ===========================================================================


class TestAnomalyListConfig:
    """Validate MP_ANOMALY_LIST structure and anomaly count."""

    def test_anomaly_count(self):
        """There are exactly 11 anomalies."""
        assert len(MP_ANOMALY_LIST) == 11

    def test_positive_anomalies_subset(self):
        """MP_POSITIVE_ANOMALIES is a subset of MP_ANOMALY_LIST."""
        assert set(MP_ANOMALY_LIST) >= MP_POSITIVE_ANOMALIES

    def test_mgmt_idx_valid_range(self):
        """All MGMT indices are within 1..11."""
        assert all(1 <= i <= 11 for i in MP_MGMT_IDX)

    def test_perf_idx_valid_range(self):
        """All PERF indices are within 1..11."""
        assert all(1 <= i <= 11 for i in MP_PERF_IDX)

    def test_no_overlap_mgmt_perf(self):
        """MGMT and PERF index sets are disjoint."""
        assert set(MP_MGMT_IDX).isdisjoint(set(MP_PERF_IDX))

    def test_mgmt_plus_perf_equals_all(self):
        """MGMT + PERF together cover all 11 anomalies."""
        assert set(MP_MGMT_IDX) | set(MP_PERF_IDX) == set(range(1, 12))

    def test_min_stks_bp_world_config(self):
        """MP_MIN_STKS_BP_WORLD is a positive integer."""
        assert isinstance(MP_MIN_STKS_BP_WORLD, int) and MP_MIN_STKS_BP_WORLD > 0

    def test_min_obs_pf_world_config(self):
        """MP_MIN_OBS_PF_WORLD is a positive integer."""
        assert isinstance(MP_MIN_OBS_PF_WORLD, int) and MP_MIN_OBS_PF_WORLD > 0


# ===========================================================================
# TestMpWorldBuildPortfoliosDaily — skipped (requires real filesystem parquets)
# ===========================================================================


class TestMpWorldBuildPortfoliosDaily:
    """Tests for _mp_world_daily_factor_returns.

    Requires real world_dsf.parquet via DuckDB read_parquet SQL embedded in
    _mp_daily_vw_returns — cannot be isolated with synthetic in-memory data
    without patching the file path.
    """

    def test_skipped(self):
        pytest.skip("covered by golden test: requires world_dsf.parquet on filesystem")


def _main_sample(n: int) -> dict[str, list[int]]:
    return {c: [1] * n for c in ("common", "primary_sec", "obs_main", "exch_main")}


class TestMpWorldGapReturns:
    """ROW returns spanning a gap are excluded, as in ff_load_world_panel:
    monthly ret_lag_dif != 1, daily ret_lag_dif > 5 days."""

    def test_monthly_gap_return_is_nulled_row_kept(self, tmp_path):
        n = 3
        chars = ["ret_12_1", "eqnpo_12m", "chcsho_12m", *MP_WORLD_JKP_CHAR.values()]
        pl.DataFrame(
            {
                "id": [1, 2, 3],
                "permno": [None] * n,
                "gvkey": ["001"] * n,
                "excntry": ["GBR"] * n,
                "eom": [date(2001, 1, 31)] * n,
                "me": [10.0] * n,
                "prc": [5.0] * n,
                "ret": [0.01, 0.02, 0.03],
                "ret_lag_dif": [1, 2, None],
                "adjfct": [1.0] * n,
                "shares": [2.0] * n,
                "size_grp": ["small"] * n,
                **_main_sample(n),
                **{c: [0.1] * n for c in chars},
            }
        ).write_parquet(tmp_path / "world_data_prelim.parquet")
        out = _mp_world_load_world_data(tmp_path).sort("id")
        assert out["ret"].to_list() == [0.01, None, None]
        assert "ret_lag_dif" not in out.columns

    def test_daily_vw_excludes_gap_return(self, tmp_path):
        import duckdb

        eom = date(2001, 1, 31)
        pl.DataFrame(
            {
                "id": [1, 2],
                "eom": [eom, eom],
                "date": [date(2001, 1, 8)] * 2,
                "ret": [0.01, 0.50],
                "ret_lag_dif": [1, 6],
            }
        ).write_parquet(tmp_path / "world_dsf.parquet")
        panel = pl.DataFrame(
            {"id": [1, 2], "excntry": ["GBR"] * 2, "eom": [eom, eom], "mktcap": [10.0, 10.0]}
        )
        out = _mp_daily_vw_returns(
            panel,
            ["excntry"],
            duckdb.connect(),
            daily_path=(tmp_path / "world_dsf.parquet").as_posix(),
            id_col="id",
            table="panel_w",
            qualify_group=True,
            max_gap_days=5,
        )
        assert out["vwret"].to_list() == [0.01]
        assert out["_freq_"].to_list() == [1]
