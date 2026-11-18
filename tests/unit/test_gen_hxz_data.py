"""
Unit tests for HXZ q-factor builder helpers in aux_functions.py.

Covers Stage 1 (hxz_load_panel, hxz_attach_siccd), Stage 2
(_jkp_quarterly_roe), the characteristic tables (hxz_annual_characteristics,
hxz_roe_by_month, _hxz_us_class_fill), Stage 4 (_hxz_nyse_breaks, _hxz_country_breaks,
_hxz_classify_size_ia, _hxz_classify_roe, hxz_classify_portfolios), Stage 5
(hxz_compute_factors), and the two-calendar quarter dedup (one_row_per_date).

Does NOT call gen_hxz_data (covered by golden test) and does NOT require
WRDS I/O for helpers that only need in-memory DataFrames.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from jkp.data.aux_functions import (
    _hxz_classify_roe,
    _hxz_classify_size_ia,
    _hxz_us_class_fill,
    _jkp_quarterly_roe,
    country_breakpoints,
    hxz_annual_characteristics,
    hxz_attach_siccd,
    hxz_classify_portfolios,
    hxz_compute_factors,
    hxz_load_fundq,
    hxz_load_panel,
    hxz_roe_by_month,
    one_row_per_date,
)
from jkp.data.config import (
    FACTOR_MIN_STOCKS_BP,
    US_EXCNTRY,
)
from tests.unit.test_gen_ff_data import _write_world_dsf, _write_world_msf
from tests.unit.test_hxz_annual_roe import _write_acc


def _firms(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """[id, port_year, firm] rows: each class's permco in each period."""
    schema = {"id": pl.Int64, "port_year": pl.Int64, "firm": pl.Int64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _hxz_nyse_breaks(df, specs):
    """Test convenience: US NYSE-pool wrapper over country_breakpoints."""
    return country_breakpoints(
        df, specs, group_keys=["date"], pool=pl.col("bp_pool") & pl.col("elig"), min_stocks=1
    )


def _hxz_country_breaks(df, specs):
    """Test convenience: ROW pool wrapper over country_breakpoints."""
    return country_breakpoints(
        df,
        specs,
        group_keys=["excntry", "date"],
        pool=pl.col("elig") & pl.col("bp_pool"),
        min_stocks=FACTOR_MIN_STOCKS_BP,
    )


# ---------------------------------------------------------------------------
# Stage 1 helpers
# ---------------------------------------------------------------------------


class TestHxzAttachSiccd:
    """Tests for hxz_attach_siccd: event-time SIC join and is_fin flag."""

    def _write_sec_hist(self, test_paths, rows: list[dict]) -> None:
        sec = pl.DataFrame(rows).with_columns(
            pl.col("secinfostartdt", "secinfoenddt").cast(pl.Date)
        )
        p = test_paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet"
        sec.write_parquet(p)

    def test_basic_join(self, test_paths):
        """SIC is attached for matching date range."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 3310,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert result["siccd"][0] == 3310
        assert result["is_fin"][0] is False

    def test_is_fin_flagged_for_sic_6000_to_6999(self, test_paths):
        """is_fin=True for siccd in [6000, 6999]."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 6200,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert result["is_fin"][0] is True

    def test_is_fin_boundary_6000(self, test_paths):
        """is_fin=True at the lower boundary siccd=6000."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 6000,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert result["is_fin"][0] is True

    def test_is_fin_boundary_6999(self, test_paths):
        """is_fin=True at the upper boundary siccd=6999."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 6999,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert result["is_fin"][0] is True

    def test_date_outside_window_keeps_row_with_null_siccd(self, test_paths):
        """When obs_date is before secinfostartdt (no covering window), the
        panel row is kept with null siccd/is_fin rather than being dropped."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2010, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 3310,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2005, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert len(result) == 1
        assert result["siccd"][0] is None
        assert result["is_fin"][0] is None

    def test_overlapping_windows_picks_latest_start(self, test_paths):
        """Tie-break: most recent secinfostartdt wins when two windows overlap."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 3310,
                },
                {
                    "permno": 1,
                    "secinfostartdt": date(2015, 6, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 6200,
                },
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        # 2015-06-01 > 2000-01-01, so siccd=6200 should win
        assert result["siccd"][0] == 6200

    def test_after_last_window_uses_last_known_siccd(self, test_paths):
        """No window covers the date (e.g. the delisting month): the SIC of the
        latest window that started by then is used; later windows are ignored."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2009, 12, 31),
                    "siccd": 6200,
                },
                {
                    "permno": 1,
                    "secinfostartdt": date(2010, 1, 1),
                    "secinfoenddt": date(2020, 5, 31),
                    "siccd": 3310,
                },
                {
                    "permno": 1,
                    "secinfostartdt": date(2021, 1, 1),
                    "secinfoenddt": None,
                    "siccd": 6000,
                },
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert result["siccd"][0] == 3310
        assert result["is_fin"][0] is False

    def test_drops_secinfostartdt_secinfoenddt_columns(self, test_paths):
        """Output should not contain secinfostartdt or secinfoenddt."""
        self._write_sec_hist(
            test_paths,
            [
                {
                    "permno": 1,
                    "secinfostartdt": date(2000, 1, 1),
                    "secinfoenddt": date(2025, 12, 31),
                    "siccd": 3310,
                }
            ],
        )
        df = pl.DataFrame({"permno": [1], "obs_date": [date(2020, 6, 30)]}).lazy()
        result = hxz_attach_siccd(test_paths, df, "obs_date").collect()
        assert "secinfostartdt" not in result.columns
        assert "secinfoenddt" not in result.columns


# ---------------------------------------------------------------------------
# Stage 2 helpers
# ---------------------------------------------------------------------------


_JAN, _FEB, _APR = date(2020, 1, 31), date(2020, 2, 29), date(2020, 4, 30)


def _write_panel_inputs(
    test_paths,
    rows: list[dict],
    siccd: dict[int, int] | None = None,
    starts: dict[int, date] | None = None,
) -> None:
    """Monthly world_msf and raw CIZ files for hxz_load_panel. `rows` are
    _write_world_msf rows that may also give sic, naics and gics; `siccd` maps a US
    permno to its CRSP siccd, which also gets a security-info window from 2000 (or from
    `starts[permno]`)."""
    industry = ("sic", "naics", "gics")
    _write_world_msf(test_paths, [{k: v for k, v in r.items() if k not in industry} for r in rows])
    path = test_paths.interim_dir / "world_msf.parquet"
    extra = pl.DataFrame(
        {"id": [r["id"] for r in rows], "eom": [r["eom"] for r in rows]}
        | {c: [r.get(c) for r in rows] for c in industry},
        schema={"id": pl.Int64, "eom": pl.Date, "sic": pl.Int64, "naics": pl.Utf8, "gics": pl.Utf8},
    )
    pl.read_parquet(path).join(extra, on=["id", "eom"], how="left").write_parquet(path)
    siccd = siccd or {}
    us = [r for r in rows if r.get("excntry", US_EXCNTRY) == US_EXCNTRY]
    pl.DataFrame(
        {
            "permno": [r["id"] for r in us],
            "mthcaldt": [r["eom"] for r in us],
            "usincflg": ["Y"] * len(us),
            "siccd": [siccd.get(r["id"]) for r in us],
        },
        schema={"permno": pl.Int64, "mthcaldt": pl.Date, "usincflg": pl.Utf8, "siccd": pl.Int64},
    ).write_parquet(test_paths.raw_tables_dir / "crsp_msf_v2.parquet")
    pl.DataFrame(
        {
            "permno": list(siccd),
            "secinfostartdt": [(starts or {}).get(p, date(2000, 1, 1)) for p in siccd],
            "secinfoenddt": [None] * len(siccd),
            "siccd": list(siccd.values()),
        },
        schema={
            "permno": pl.Int64,
            "secinfostartdt": pl.Date,
            "secinfoenddt": pl.Date,
            "siccd": pl.Int64,
        },
    ).write_parquet(test_paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet")


class TestHxzLoadPanel:
    """hxz_load_panel: lagged ME, gap-nulled returns, universe filters and is_fin."""

    _NYSE = {"primaryexch": "N"}

    def test_monthly_me_lag1_needs_the_previous_calendar_month(self, test_paths):
        """Feb sees January's ME, April (no March row) has no lag, and security 2 does
        not borrow security 1's ME."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "me": 10.0, **self._NYSE},
                {"id": 1, "eom": _FEB, "me": 20.0, **self._NYSE},
                {"id": 1, "eom": _APR, "me": 40.0, **self._NYSE},
                {"id": 2, "eom": _JAN, "me": 7.0, **self._NYSE},
            ],
        )

        out = hxz_load_panel(test_paths, "monthly").sort("id", "date")

        assert out["id"].to_list() == [1, 1, 1, 2]
        assert out["me_lag1"].to_list() == [None, 10.0, None, None]

    def test_monthly_ret_is_null_when_it_spans_a_gap(self, test_paths):
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "ret": 0.01, **self._NYSE},
                {"id": 1, "eom": _APR, "ret": 0.03, "ret_lag_dif": 3, **self._NYSE},
                {"id": 101, "eom": _APR, "ret": 0.05, "ret_lag_dif": 2, "excntry": "GBR",
                 "source_crsp": 0, "size_grp": "large"},
            ],
        )  # fmt: skip

        out = hxz_load_panel(test_paths, "monthly").sort("id", "date")

        assert out["ret"].to_list() == [0.01, None, None]

    def test_us_universe_filters_and_ex_us_needs_me(self, test_paths):
        """US rows must be common, US-incorporated and on N/A/Q (an NYSE row without
        ME stays); an ex US row without ME leaves the panel. bp_pool follows the FF
        universe: NYSE in the US, size_grp small, large or mega elsewhere."""
        gbr = {"excntry": "GBR", "source_crsp": 0, "eom": _JAN}
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, **self._NYSE},
                {"id": 2, "eom": _JAN, "primaryexch": "Q"},
                {"id": 3, "eom": _JAN, "common": 0, **self._NYSE},
                {"id": 4, "eom": _JAN, "primaryexch": "X"},
                {"id": 5, "eom": _JAN, "me": None, **self._NYSE},
                {"id": 101, "size_grp": "mega", **gbr},
                {"id": 102, "size_grp": "micro", **gbr},
                {"id": 103, "size_grp": "small", "me": None, **gbr},
            ],
        )

        out = hxz_load_panel(test_paths, "monthly").sort("id")

        assert out["id"].to_list() == [1, 2, 5, 101, 102]
        assert out["bp_pool"].to_list() == [True, False, True, True, False]

    def test_date_start(self, test_paths):
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, **self._NYSE},
                {"id": 1, "eom": _FEB, **self._NYSE},
                {"id": 1, "eom": _APR, **self._NYSE},
            ],
        )

        out = hxz_load_panel(test_paths, "monthly", date_start=date(2020, 2, 1))

        assert out.sort("date")["date"].to_list() == [_FEB, _APR]

    def test_us_is_fin_from_world_sic_then_crsp_siccd(self, test_paths):
        """world_msf sic decides when present, else the CIZ siccd; with neither, null."""
        us = [{"eom": _JAN, **self._NYSE}]
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "sic": 6020, **us[0]},  # sic financial, siccd not
                {"id": 2, "sic": 3000, **us[0]},  # sic wins over a financial siccd
                {"id": 3, **us[0]},  # siccd financial
                {"id": 4, **us[0]},  # no industry at all
                {"id": 5, **us[0]},  # siccd financial, but no secinfo window started yet
            ],
            siccd={1: 3000, 2: 6020, 3: 6020, 5: 6020},
            starts={5: date(2020, 2, 1)},
        )

        out = hxz_load_panel(test_paths, "monthly").sort("id")

        assert out["is_fin"].to_list() == [True, False, True, None, None]

    def test_ex_us_is_fin_naics_then_sic_then_gics(self, test_paths):
        gbr = {"excntry": "GBR", "source_crsp": 0, "eom": _JAN, "size_grp": "small"}
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "naics": "522110", **gbr},
                {"id": 2, "naics": "531210", **gbr},
                {"id": 3, "sic": 6500, **gbr},  # naics null: SIC fallback
                {"id": 4, **gbr},  # no industry at all
                {"id": 5, "naics": "331110", "sic": 6500, **gbr},  # NAICS wins
                {"id": 7, "gics": "40101010", **gbr},  # GICS Financials
                {"id": 8, "gics": "60101010", **gbr},  # GICS Real Estate
                {"id": 9, "gics": "45102010", **gbr},  # GICS IT
                {"id": 10, "sic": 3310, "gics": "40101010", **gbr},  # SIC wins over GICS
            ],
        )

        out = hxz_load_panel(test_paths, "monthly").sort("id")

        assert out["is_fin"].to_list() == [True, True, True, False, False, True, True, False, False]

    def test_daily_me_lag1_is_previous_row_and_has_no_industry(self, test_paths):
        d = [date(2020, 6, 1), date(2020, 6, 2), date(2020, 6, 3)]
        eom = date(2020, 6, 30)
        pl.DataFrame(
            {
                "permno": [1, 1, 1, 2],
                "dlycaldt": [*d, d[0]],
                "usincflg": ["Y"] * 4,
                "primaryexch": ["N"] * 4,
                "permco": [1, 1, 1, 2],
            }
        ).write_parquet(test_paths.raw_tables_dir / "crsp_dsf_v2.parquet")
        gbr = {"excntry": "GBR", "source_crsp": 0, "eom": eom}
        _write_world_dsf(
            test_paths,
            [
                {"id": 1, "date": d[0], "me": 10.0, "eom": eom},
                {"id": 1, "date": d[1], "me": 11.0, "eom": eom, "ret_lag_dif": 9},
                {"id": 1, "date": d[2], "me": 12.0, "eom": eom},
                {"id": 2, "date": d[0], "me": 7.0, "eom": eom},
                {"id": 101, "date": d[0], "me": 5.0, **gbr},
                {"id": 101, "date": d[1], "me": 6.0, **gbr},
                {"id": 102, "date": d[1], "me": None, **gbr},
            ],
        )
        _write_world_msf(
            test_paths,
            [
                {"id": i, "eom": date(2020, 5, 31), "excntry": "GBR", "source_crsp": 0}
                for i in (101, 102)
            ],
        )

        out = hxz_load_panel(test_paths, "daily").sort("id", "date")

        assert out.columns == ["excntry", "date", "me", "bp_pool", "id", "ret", "me_lag1"]
        assert out.filter(pl.col("id") == 1)["me_lag1"].to_list() == [None, 10.0, 11.0]
        assert out.filter(pl.col("id") == 2)["me_lag1"].to_list() == [None]
        assert out.filter(pl.col("id") == 101)["me_lag1"].to_list() == [None, 5.0]
        assert 102 not in out["id"].to_list()  # ex US without ME
        # a return over more than FF_RET_MAX_GAP_DAYS days is null
        assert out.filter(pl.col("id") == 1)["ret"].to_list() == [0.01, None, 0.01]


class TestHxzLoadFundq:
    """hxz_load_fundq: NA screen, one row per (gvkey, fyearq, fqtr), sorted output."""

    @classmethod
    def _write(cls, test_paths, rows: list[dict]) -> None:
        base = {
            "gvkey": "g1",
            "fyr": 12,
            "fyearq": 2020,
            "fqtr": 1,
            "datadate": date(2020, 3, 31),
            "rdq": date(2020, 5, 1),
            "indfmt": "INDL",
            "datafmt": "STD",
            "popsrc": "D",
            "consol": "C",
        }
        schema = {
            "gvkey": pl.Utf8,
            "fyr": pl.Int64,
            "fyearq": pl.Int64,
            "fqtr": pl.Int64,
            "datadate": pl.Date,
            "rdq": pl.Date,
            "indfmt": pl.Utf8,
            "datafmt": pl.Utf8,
            "popsrc": pl.Utf8,
            "consol": pl.Utf8,
        }
        pl.DataFrame([base | r for r in rows], schema=schema).write_parquet(
            test_paths.raw_tables_dir / "comp_fundq.parquet"
        )

    def test_dedup_screens_and_sort(self, test_paths):
        self._write(
            test_paths,
            [
                # 0-1: same (gvkey, fyearq, fqtr) under two datadate: the latest datadate wins
                # even though its rdq is earlier.
                {"gvkey": "g1"},
                {"gvkey": "g1", "datadate": date(2020, 4, 30), "rdq": date(2020, 4, 1)},
                # 2-3: same datadate: the latest rdq wins.
                {"gvkey": "g2", "datadate": date(2020, 6, 30), "rdq": date(2020, 8, 1)},
                {"gvkey": "g2", "datadate": date(2020, 6, 30), "rdq": date(2020, 9, 1)},
                # 4: no fiscal quarter. 5-8: fail one NA screen each.
                {"gvkey": "g3", "fqtr": None},
                {"gvkey": "g4", "indfmt": "FS"},
                {"gvkey": "g5", "datafmt": "SUMM_STD"},
                {"gvkey": "g6", "popsrc": "I"},
                {"gvkey": "g7", "consol": "D"},
                # 9: sorts before g1 although written last.
                {"gvkey": "g0", "fyearq": 2019, "fqtr": 4},
            ],
        )

        out = hxz_load_fundq(test_paths)

        assert out.columns == ["gvkey", "datadate", "fyr", "fyearq", "fqtr", "rdq", "n"]
        assert out.select("gvkey", "fyearq", "fqtr", "datadate", "rdq", "n").rows() == [
            ("g0", 2019, 4, date(2020, 3, 31), date(2020, 5, 1), 9),
            ("g1", 2020, 1, date(2020, 4, 30), date(2020, 4, 1), 1),
            ("g2", 2020, 1, date(2020, 6, 30), date(2020, 9, 1), 3),
        ]
        assert out["fyr"].to_list() == [12, 12, 12]


class TestJkpQuarterlyRoe:
    """_jkp_quarterly_roe: niq_be = ni_qtr over the be_x of 3 months earlier, NA rows."""

    def test_lag_guard_and_source(self, test_paths):
        months = pl.date_range(date(2020, 1, 1), date(2020, 12, 1), "1mo", eager=True)
        eoms = months.dt.month_end().to_list()
        reports = {2: (100.0, 1.0), 5: (110.0, 5.0), 8: (-5.0, 6.0), 11: (120.0, 7.0)}
        rows = [
            {
                "gvkey": "g1",
                "curcd": "USD",
                "datadate": d,
                "source": "NA" if k in reports else None,
                "be_x": reports[k][0] if k in reports else None,
                "ni_qtr": reports[k][1] if k in reports else None,
            }
            for k, d in enumerate(eoms)
        ] + [
            {"gvkey": "g2", "curcd": "USD", "datadate": d, "source": s, "be_x": 50.0, "ni_qtr": 1.0}
            for d, s in zip(eoms[:4], [None, None, None, "GLOBAL"], strict=True)
        ]
        pl.DataFrame(rows).write_parquet(test_paths.interim_dir / "acc_std_qtr.parquet")

        out = _jkp_quarterly_roe(test_paths).sort("gvkey", "datadate")

        # Mar: nothing 3 months earlier; Jun: 5/100; Sep: 6/110; Dec: be_x 3 months
        # earlier is <= 0, so null. g2's only report is GLOBAL: dropped.
        assert out.columns == ["gvkey", "datadate", "roe"]
        assert out.select("datadate", "roe").rows() == [
            (eoms[2], None),
            (eoms[5], pytest.approx(0.05)),
            (eoms[8], pytest.approx(6.0 / 110.0)),
            (eoms[11], None),
        ]


# ---------------------------------------------------------------------------
# Stage 4 helpers
# ---------------------------------------------------------------------------


class TestHxzNyseBreaks:
    """Tests for _hxz_nyse_breaks: NYSE-only per-date QUANTILE_DISC breakpoints."""

    def _make_panel(self, rows):
        return pl.DataFrame(rows).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("me", "inv").cast(pl.Float64),
        )

    def test_nyse_only_filter(self):
        """Only bp_pool (NYSE) stocks contribute to breakpoints."""
        df = self._make_panel(
            [
                {"date": date(2020, 6, 30), "bp_pool": True, "elig": True, "me": 100.0, "inv": 0.1},
                {
                    "date": date(2020, 6, 30),
                    "bp_pool": False,
                    "elig": True,
                    "me": 999.0,
                    "inv": 0.9,
                },
                {
                    "date": date(2020, 6, 30),
                    "bp_pool": False,
                    "elig": True,
                    "me": 888.0,
                    "inv": 0.8,
                },
            ]
        )
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_nyse_breaks(df, specs)
        # Only the bp_pool stock has me=100, median = 100
        assert result["sizemedn"][0] == pytest.approx(100.0)

    def test_elig_filter(self):
        """Non-eligible stocks (elig=False) are excluded from breakpoints."""
        df = self._make_panel(
            [
                {"date": date(2020, 6, 30), "bp_pool": True, "elig": True, "me": 100.0, "inv": 0.2},
                {
                    "date": date(2020, 6, 30),
                    "bp_pool": True,
                    "elig": False,
                    "me": 999.0,
                    "inv": 0.9,
                },
            ]
        )
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_nyse_breaks(df, specs)
        assert result["sizemedn"][0] == pytest.approx(100.0)

    def test_30_70_breaks_computed(self):
        """30th and 70th percentile breaks are correct for simple sequence."""
        # 10 stocks with me = 1,2,...,10 → Q30=3, Q70=7 (QUANTILE_DISC)
        rows = [
            {"date": date(2020, 6, 30), "bp_pool": True, "elig": True, "me": float(i), "inv": 0.1}
            for i in range(1, 11)
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.30, "me30"), ("me", 0.70, "me70")]
        result = _hxz_nyse_breaks(df, specs)
        assert result["me30"][0] == pytest.approx(3.0)
        assert result["me70"][0] == pytest.approx(7.0)

    def test_per_date_grouping(self):
        """Breakpoints computed separately for each date."""
        rows = [
            {"date": date(2020, 6, 30), "bp_pool": True, "elig": True, "me": float(i), "inv": 0.1}
            for i in range(1, 5)
        ] + [
            {
                "date": date(2020, 7, 31),
                "bp_pool": True,
                "elig": True,
                "me": float(i * 10),
                "inv": 0.1,
            }
            for i in range(1, 5)
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_nyse_breaks(df, specs).sort("date")
        # Jun median of [1,2,3,4] = 2 (QUANTILE_DISC at 0.5)
        # Jul median of [10,20,30,40] = 20
        assert result["sizemedn"][0] == pytest.approx(2.0)
        assert result["sizemedn"][1] == pytest.approx(20.0)


class TestHxzCountryBreaks:
    """Tests for _hxz_country_breaks: per-(excntry,date) with FACTOR_MIN_STOCKS_BP gate."""

    def _make_panel(self, rows):
        return pl.DataFrame(rows).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("me", "inv").cast(pl.Float64),
        )

    def test_below_min_stocks_excluded(self):
        """excntry/date with fewer than FACTOR_MIN_STOCKS_BP eligible stocks → no row in output."""
        # Only 5 stocks (below FACTOR_MIN_STOCKS_BP=10)
        rows = [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i),
                "inv": 0.1,
            }
            for i in range(1, 6)
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_country_breaks(df, specs)
        assert len(result) == 0

    def test_above_min_stocks_included(self):
        """excntry/date with at least FACTOR_MIN_STOCKS_BP eligible stocks → breakpoints computed."""
        rows = [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i),
                "inv": 0.1,
            }
            for i in range(1, FACTOR_MIN_STOCKS_BP + 2)  # just above threshold
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_country_breaks(df, specs)
        assert len(result) == 1

    def test_non_elig_stocks_excluded(self):
        """Non-eligible stocks don't count toward the gate."""
        rows = [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i),
                "inv": 0.1,
            }
            for i in range(1, FACTOR_MIN_STOCKS_BP + 1)
        ] + [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": False,
                "bp_pool": True,
                "me": 999.0,
                "inv": 0.9,
            }
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_country_breaks(df, specs)
        # exactly FACTOR_MIN_STOCKS_BP eligible → included
        assert len(result) == 1

    def test_size_grp_filter(self):
        """Only bp_pool (size_grp small, large or mega) stocks contribute."""
        rows = [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": False,
                "me": float(i),
                "inv": 0.1,
            }
            for i in range(1, 20)
        ]
        df = self._make_panel(rows)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_country_breaks(df, specs)
        # micro excluded → zero eligible → no output row
        assert len(result) == 0

    def test_two_countries_independent(self):
        """Each excntry/date pair is computed independently."""
        rows_gbr = [
            {
                "excntry": "GBR",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i),
                "inv": 0.1,
            }
            for i in range(1, 12)
        ]
        rows_deu = [
            {
                "excntry": "DEU",
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i * 100),
                "inv": 0.2,
            }
            for i in range(1, 12)
        ]
        df = self._make_panel(rows_gbr + rows_deu)
        specs = [("me", 0.5, "sizemedn")]
        result = _hxz_country_breaks(df, specs).sort("excntry")
        assert len(result) == 2
        deu_row = result.filter(pl.col("excntry") == "DEU")
        assert deu_row["sizemedn"][0] > result.filter(pl.col("excntry") == "GBR")["sizemedn"][0]


class TestHxzClassifySizeIa:
    """Tests for _hxz_classify_size_ia: joint annual size+inv sort."""

    def _make_us_frame(self, rows):
        df = pl.DataFrame(rows).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("me", "inv", "be_a").cast(pl.Float64),
        )
        # _hxz_classify_size_ia splits on excntry; the ROW slice (empty for
        # pure-US frames) still selects ["excntry","id","gvkey",...] — add a null gvkey.
        if "gvkey" not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("gvkey"))
        return df

    def test_us_sizeport_assignment(self):
        """US: stock at/below NYSE median gets sizeport=1, above gets sizeport=2."""
        # 4 NYSE stocks, me=[10,20,30,40], median=20; bp_pool
        # 2 non-NYSE stocks also present for NYSE filter test
        rows = [
            {
                "excntry": "USA",
                "id": i,
                "permno": i,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": True,
                "me": float(i * 10),
                "inv": 0.1,
                "be_a": 100.0,
                "is_fin": False,
            }
            for i in range(1, 5)
        ]
        df = self._make_us_frame(rows)
        result = _hxz_classify_size_ia(df)
        result_us = result.filter(pl.col("excntry") == "USA").sort("id")
        # me=10,20 ≤ 20 → sizeport=1; me=30,40 > 20 → sizeport=2
        assert result_us["sizeport"][0] == 1
        assert result_us["sizeport"][1] == 1
        assert result_us["sizeport"][2] == 2
        assert result_us["sizeport"][3] == 2

    def test_us_size_median_counts_missing_be(self):
        """US size median pools NYSE non-financials with a missing BE (id 3), not
        BE <= 0 (id 4) or financials (id 5); the I/A pool stays the eligible ones."""
        rows = [
            {
                "excntry": "USA",
                "id": i,
                "permno": i,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": be is not None and be > 0 and not fin,
                "me": me,
                "inv": 0.1,
                "be_a": be,
                "is_fin": fin,
            }
            for i, me, be, fin in [
                (1, 10.0, 1.0, False),
                (2, 20.0, 1.0, False),
                (3, 30.0, None, False),
                (4, 5.0, -1.0, False),
                (5, 1.0, 1.0, True),
            ]
        ]
        result = _hxz_classify_size_ia(self._make_us_frame(rows)).sort("id")
        # Pool me = [10, 20, 30]: median 20, so id 2 is small; without id 3 it would
        # be [10, 20] and the median 10.
        assert result["sizeport"].to_list()[:2] == [1, 1]

    def test_us_invport_assignment(self):
        """US: invport based on inv 30/70 breakpoints from NYSE pool."""
        # 10 stocks with inv=0.1,0.2,...,1.0; Q30=0.3, Q70=0.7 (QUANTILE_DISC)
        rows = [
            {
                "excntry": "USA",
                "id": i,
                "permno": i,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": True,
                "me": 100.0,
                "inv": round(i * 0.1, 1),
                "be_a": 100.0,
                "is_fin": False,
            }
            for i in range(1, 11)
        ]
        df = self._make_us_frame(rows)
        result = _hxz_classify_size_ia(df).sort("id")
        # inv=0.1,0.2,0.3 → invport=1; inv=0.4..0.6,0.7 → invport=2; inv=0.8..1.0 → invport=3
        invports = result["invport"].to_list()
        assert invports[0] == 1  # inv=0.1
        assert invports[2] == 1  # inv=0.3
        assert invports[3] == 2  # inv=0.4
        assert invports[9] == 3  # inv=1.0

    def test_inelig_gets_null_ports(self):
        """Non-eligible stocks get null sizeport and invport."""
        rows = [
            {
                "excntry": "USA",
                "id": 1,
                "permno": 1,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": False,
                "me": 100.0,
                "inv": 0.2,
                "be_a": 100.0,
                "is_fin": False,
            },
        ] + [
            # add eligible stocks so NYSE breaks can be computed
            {
                "excntry": "USA",
                "id": i,
                "permno": i,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": True,
                "me": float(i * 10),
                "inv": round(i * 0.1, 1),
                "be_a": 100.0,
                "is_fin": False,
            }
            for i in range(2, 12)
        ]
        df = self._make_us_frame(rows)
        result = _hxz_classify_size_ia(df)
        inelig_row = result.filter(pl.col("id") == 1)
        assert inelig_row["sizeport"][0] is None
        assert inelig_row["invport"][0] is None

    def test_row_below_gate_gets_null_ports(self):
        """ROW with fewer than FACTOR_MIN_STOCKS_BP stocks → sizeport/invport null."""
        rows = [
            {
                "excntry": "GBR",
                "id": i,
                "gvkey": str(i),
                "date": date(2020, 6, 30),
                "elig": True,
                "bp_pool": True,
                "me": float(i * 10),
                "inv": round(i * 0.1, 1),
                "be_a": 100.0,
                "is_fin": False,
            }
            for i in range(1, 5)  # only 4 stocks, below gate
        ]
        df = pl.DataFrame(rows).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("me", "inv", "be_a").cast(pl.Float64),
        )
        # US slice (empty) selects ["excntry","id","permno",...] — add null permno
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("permno"))
        result = _hxz_classify_size_ia(df)
        # sizemedn not available → sizeport all null
        assert result["sizeport"].is_null().all()

    def test_output_has_sizeport_invport_inv(self):
        """US output contains sizeport, invport, and inv columns."""
        rows = [
            {
                "excntry": "USA",
                "id": i,
                "permno": i,
                "date": date(2020, 6, 30),
                "bp_pool": True,
                "elig": True,
                "me": float(i * 10),
                "inv": round(i * 0.1, 1),
                "be_a": 100.0,
                "is_fin": False,
            }
            for i in range(1, 11)
        ]
        df = self._make_us_frame(rows)
        result = _hxz_classify_size_ia(df)
        for col in ("sizeport", "invport", "inv"):
            assert col in result.columns


class TestHxzClassifyRoe:
    """Tests for _hxz_classify_roe: monthly ROE sort."""

    def _make_us_roe(self, n_stocks=10, base_date=date(2020, 1, 31)):
        return pl.DataFrame(
            {
                "excntry": ["USA"] * n_stocks,
                "id": list(range(1, n_stocks + 1)),
                "permno": list(range(1, n_stocks + 1)),
                "date": [base_date] * n_stocks,
                "bp_pool": [True] * n_stocks,
                "is_fin": [False] * n_stocks,
                "roe": [round(i * 0.1, 1) for i in range(1, n_stocks + 1)],
            }
        ).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("roe").cast(pl.Float64),
        )

    def test_us_roeport_assignment(self):
        """US: roeport 1/2/3 based on NYSE-only 30/70 breaks."""
        df = self._make_us_roe(n_stocks=10)
        result = _hxz_classify_roe(df).sort("id")
        # roe=0.1..0.3 → roeport=1; 0.4..0.6,0.7 → 2; 0.8..1.0 → 3
        assert result["roeport"][0] == 1  # roe=0.1
        assert result["roeport"][2] == 1  # roe=0.3
        assert result["roeport"][3] == 2  # roe=0.4
        assert result["roeport"][9] == 3  # roe=1.0

    def test_fin_stocks_get_null_roeport(self):
        """Financial stocks (is_fin=True) should not be classified (null roeport)."""
        df = self._make_us_roe(n_stocks=10)
        # Mark first stock as financial
        df = df.with_columns(is_fin=pl.when(pl.col("id") == 1).then(True).otherwise(False))
        result = _hxz_classify_roe(df)
        fin_row = result.filter(pl.col("id") == 1)
        assert fin_row["roeport"][0] is None

    def test_null_roe_gets_null_roeport(self):
        """Stocks with null ROE get null roeport even when eligible."""
        df = self._make_us_roe(n_stocks=10)
        df = df.with_columns(roe=pl.when(pl.col("id") == 1).then(None).otherwise(pl.col("roe")))
        result = _hxz_classify_roe(df)
        null_row = result.filter(pl.col("id") == 1)
        assert null_row["roeport"][0] is None

    def test_output_contains_roeport_and_roe(self):
        """Output schema has roeport and roe columns."""
        df = self._make_us_roe()
        result = _hxz_classify_roe(df)
        assert "roeport" in result.columns
        assert "roe" in result.columns

    def test_row_below_gate_gets_null_roeport(self):
        """ROW with fewer than FACTOR_MIN_STOCKS_BP eligible stocks → null roeport."""
        df = pl.DataFrame(
            {
                "excntry": ["DEU"] * 5,
                "id": list(range(1, 6)),
                "date": [date(2020, 1, 31)] * 5,
                "is_fin": [False] * 5,
                "bp_pool": [True] * 5,
                "roe": [0.1, 0.2, 0.3, 0.4, 0.5],
            }
        ).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("roe").cast(pl.Float64),
        )
        result = _hxz_classify_roe(df)
        assert result["roeport"].is_null().all()


# ---------------------------------------------------------------------------
# Stage 5 — hxz_compute_factors
# ---------------------------------------------------------------------------


class TestHxzComputeFactors:
    """Tests for hxz_compute_factors: 18-bucket VW → me_hxz, ia_hxz, roe_hxz."""

    def _make_panel(self, buckets_data):
        """Build a panel with sizeport/invport/roeport pre-assigned."""
        return pl.DataFrame(buckets_data).with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("ret", "me_lag1").cast(pl.Float64),
            pl.col("sizeport", "invport", "roeport").cast(pl.Int64),
        )

    def test_me_hxz_sign(self):
        """me_hxz = avg(small) - avg(big): small positive return, big negative → positive factor."""
        rows = []
        date_ = date(2020, 1, 31)
        # Small (sizeport=1) stocks: all R2 (neutral), all I2 → avg ret = 0.10
        for i in range(5):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": 0.10,
                    "me_lag1": 1.0,
                    "sizeport": 1,
                    "invport": 2,
                    "roeport": 2,
                }
            )
        # Big (sizeport=2) stocks: all R2, all I2 → avg ret = -0.05
        for i in range(5, 10):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": -0.05,
                    "me_lag1": 1.0,
                    "sizeport": 2,
                    "invport": 2,
                    "roeport": 2,
                }
            )
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        assert result["me_hxz"][0] == pytest.approx(0.10 - (-0.05))

    def test_ia_hxz_sign(self):
        """ia_hxz = avg(low_inv=I1) - avg(high_inv=I3)."""
        date_ = date(2020, 1, 31)
        rows = []
        for i in range(5):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": 0.05,
                    "me_lag1": 1.0,
                    "sizeport": 1,
                    "invport": 1,
                    "roeport": 2,
                }
            )  # I1
        for i in range(5, 10):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": -0.02,
                    "me_lag1": 1.0,
                    "sizeport": 1,
                    "invport": 3,
                    "roeport": 2,
                }
            )  # I3
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        assert result["ia_hxz"][0] == pytest.approx(0.05 - (-0.02))

    def test_roe_hxz_sign(self):
        """roe_hxz = avg(high_roe=R3) - avg(low_roe=R1)."""
        date_ = date(2020, 1, 31)
        rows = []
        for i in range(5):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": 0.08,
                    "me_lag1": 1.0,
                    "sizeport": 1,
                    "invport": 2,
                    "roeport": 3,
                }
            )  # R3
        for i in range(5, 10):
            rows.append(
                {
                    "excntry": "USA",
                    "id": i,
                    "date": date_,
                    "ret": -0.03,
                    "me_lag1": 1.0,
                    "sizeport": 1,
                    "invport": 2,
                    "roeport": 1,
                }
            )  # R1
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        assert result["roe_hxz"][0] == pytest.approx(0.08 - (-0.03))

    def test_us_bypasses_min_stocks_pf_gate(self):
        """US country bypasses FACTOR_MIN_STOCKS_PF gate even for single-stock buckets."""
        date_ = date(2020, 1, 31)
        # Only 1 stock per bucket across the whole 2×3×3 grid
        rows = [
            {
                "excntry": "USA",
                "id": 1,
                "date": date_,
                "ret": 0.10,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
            {
                "excntry": "USA",
                "id": 2,
                "date": date_,
                "ret": -0.05,
                "me_lag1": 1.0,
                "sizeport": 2,
                "invport": 2,
                "roeport": 2,
            },
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        # me_hxz should not be null (US bypass in effect)
        assert result["me_hxz"][0] is not None
        assert not np.isnan(result["me_hxz"][0])

    def test_row_below_min_stocks_pf_bucket_nulled(self):
        """ROW bucket with n < FACTOR_MIN_STOCKS_PF gets null vwret → null factor legs."""
        date_ = date(2020, 1, 31)
        rows = [
            # Only 1 stock in each small bucket → n=1 < FACTOR_MIN_STOCKS_PF=3 → null
            {
                "excntry": "DEU",
                "id": 1,
                "date": date_,
                "ret": 0.10,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
            # Large stocks with enough to fill all S2 buckets meaningfully
            {
                "excntry": "DEU",
                "id": 2,
                "date": date_,
                "ret": -0.05,
                "me_lag1": 1.0,
                "sizeport": 2,
                "invport": 2,
                "roeport": 2,
            },
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        # With n=1 < FACTOR_MIN_STOCKS_PF, small bucket is null, me_hxz = null - something
        # mean_horizontal skips nulls → me_hxz uses null for avg(small) → None or NaN
        row = result.filter(pl.col("excntry") == "DEU")
        # me_hxz may be null/NaN when only one small bucket and it's nulled
        me_hxz_val = row["me_hxz"][0]
        assert me_hxz_val is None or (isinstance(me_hxz_val, float) and np.isnan(me_hxz_val))

    def test_equal_weights_vw_exact(self, tolerance):
        """VW return with equal weights equals simple mean of returns."""
        date_ = date(2020, 1, 31)
        rets = [0.01, 0.02, 0.03, 0.04]
        rows = [
            {
                "excntry": "USA",
                "id": i,
                "date": date_,
                "ret": r,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            }
            for i, r in enumerate(rets)
        ] + [
            {
                "excntry": "USA",
                "id": 10 + i,
                "date": date_,
                "ret": 0.0,
                "me_lag1": 1.0,
                "sizeport": 2,
                "invport": 2,
                "roeport": 2,
            }
            for i in range(4)
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        expected_small = np.mean(rets)
        # me_hxz = avg(small) - avg(big) = mean(rets) - 0.0
        np.testing.assert_allclose(result["me_hxz"][0], expected_small, **tolerance.STANDARD)

    def test_output_schema(self):
        """Output has excntry, date, me_hxz, ia_hxz, roe_hxz."""
        date_ = date(2020, 1, 31)
        rows = [
            {
                "excntry": "USA",
                "id": 1,
                "date": date_,
                "ret": 0.01,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        for col in ("excntry", "date", "me_hxz", "ia_hxz", "roe_hxz"):
            assert col in result.columns

    def test_null_me_lag1_excluded(self):
        """Stocks with null or zero me_lag1 excluded from VW sum."""
        date_ = date(2020, 1, 31)
        rows = [
            {
                "excntry": "USA",
                "id": 1,
                "date": date_,
                "ret": 0.99,
                "me_lag1": None,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
            {
                "excntry": "USA",
                "id": 2,
                "date": date_,
                "ret": 0.01,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
            {
                "excntry": "USA",
                "id": 3,
                "date": date_,
                "ret": 0.0,
                "me_lag1": 1.0,
                "sizeport": 2,
                "invport": 2,
                "roeport": 2,
            },
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        # id=1 excluded (null me_lag1); small VW = 0.01; big VW = 0.0
        assert result["me_hxz"][0] == pytest.approx(0.01)

    def test_sorted_by_excntry_date(self):
        """Output is sorted by (excntry, date)."""
        rows = [
            {
                "excntry": "USA",
                "id": 1,
                "date": date(2020, 2, 28),
                "ret": 0.01,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
            {
                "excntry": "USA",
                "id": 2,
                "date": date(2020, 1, 31),
                "ret": 0.01,
                "me_lag1": 1.0,
                "sizeport": 1,
                "invport": 2,
                "roeport": 2,
            },
        ]
        df = self._make_panel(rows)
        result = hxz_compute_factors(df)
        dates = result["date"].to_list()
        assert dates == sorted(dates)


# ---------------------------------------------------------------------------
# Stage 4 combined — hxz_classify_portfolios
# ---------------------------------------------------------------------------


class TestHxzClassifyPortfolios:
    """hxz_classify_portfolios: June size and I/A sorts from the annual table,
    monthly Roe sorts from the Roe table, both attached to the monthly panel."""

    DATES = [date(2020, 6, 30), date(2020, 7, 31), date(2020, 12, 31), date(2021, 6, 30)]

    def _panel(self, is_fin: bool = False) -> pl.DataFrame:
        n = len(self.DATES)
        return pl.DataFrame(
            {
                "excntry": ["USA"] * n,
                "id": [1] * n,
                "date": self.DATES,
                "ret": [0.01] * n,
                "me": [100.0] * n,
                "me_lag1": [90.0] * n,
                "is_fin": [is_fin] * n,
                "bp_pool": [True] * n,
            }
        )

    def _annual(self) -> pl.DataFrame:
        return pl.DataFrame(
            {"id": [1, 1], "port_year": [2020, 2021], "inv": [0.1, 0.2], "be_a": [200.0, 210.0]},
            schema_overrides={"port_year": pl.Int32},
        )

    def _roe(self) -> pl.DataFrame:
        yms = [2020 * 12 + 6, 2020 * 12 + 7, 2020 * 12 + 12, 2021 * 12 + 6]
        return pl.DataFrame({"id": [1] * 4, "ym": yms, "roe": [0.05, 0.06, 0.07, 0.08]})

    def _classify(self, is_fin: bool = False) -> pl.DataFrame:
        return hxz_classify_portfolios(self._panel(is_fin), self._annual(), self._roe()).sort(
            "date"
        )

    def test_june_sort_held_july_to_june(self):
        """The June 2020 sort is held from July 2020 to June 2021."""
        out = self._classify()
        assert out["sizeport"].to_list() == [None, 1, 1, 1]
        assert out["inv"].to_list() == [None, 0.1, 0.1, 0.1]

    def test_roe_attached_by_month(self):
        out = self._classify()
        assert out["roe"].to_list() == [0.05, 0.06, 0.07, 0.08]
        assert out["roeport"].to_list() == [1, 1, 1, 1]

    def test_screen_changes_membership_not_values(self):
        """A financial firm enters no sort; its I/A and Roe are still the table values."""
        out = self._classify(is_fin=True)
        for col in ("sizeport", "invport", "roeport"):
            assert out[col].null_count() == out.height
        assert out["inv"].to_list() == [None, 0.1, 0.1, 0.1]
        assert out["roe"].to_list() == [0.05, 0.06, 0.07, 0.08]


# ---------------------------------------------------------------------------
# Characteristic tables — hxz_annual_characteristics, hxz_roe_by_month
# ---------------------------------------------------------------------------


class TestHxzCharacteristicTables:
    """The I/A and Roe tables cover every security: a GBR Compustat security
    (id 10), a US Compustat security (id 200001), a US CRSP permno that JKP links
    to g30 in world_msf (id 30), a second share class of the same permco without a
    gvkey (id 31), and a CRSP permno with 1960s quarters (id 40)."""

    @staticmethod
    def _write_msf(
        test_paths, rows: list[tuple[str, int, str | None, int, int | None, date, date]]
    ):
        """world_msf rows (excntry, id, gvkey, source_crsp, permco, first eom, last eom)."""
        frames = []
        for excntry, i, gvkey, src, permco, lo, hi in rows:
            eoms = pl.date_range(lo, hi, "1mo", eager=True).dt.month_end()
            frames.append(
                pl.DataFrame({"eom": eoms}).with_columns(
                    excntry=pl.lit(excntry),
                    id=pl.lit(i, dtype=pl.Int64),
                    gvkey=pl.lit(gvkey, dtype=pl.Utf8),
                    source_crsp=pl.lit(src, dtype=pl.Int64),
                    permco=pl.lit(permco, dtype=pl.Int64),
                )
            )
        pl.concat(frames).write_parquet(test_paths.interim_dir / "world_msf.parquet")

    @staticmethod
    def _write_accounting(test_paths, rows: list[tuple[str, date, float, float]], at_gr1) -> None:
        """acc_std_ann reports (gvkey, datadate, be_x, ni_x) on its monthly grid, and
        achars_world at_gr1 per (gvkey, datadate)."""
        _write_acc(test_paths.interim_dir / "acc_std_ann.parquet", rows)
        pl.DataFrame(
            {
                "gvkey": [g for g, _, _ in at_gr1],
                "datadate": [d for _, d, _ in at_gr1],
                "public_date": [d for _, d, _ in at_gr1],
                "at_gr1": [v for _, _, v in at_gr1],
            },
            schema={
                "gvkey": pl.Utf8,
                "datadate": pl.Date,
                "public_date": pl.Date,
                "at_gr1": pl.Float64,
            },
        ).write_parquet(test_paths.interim_dir / "achars_world.parquet")

    def _inputs(self, test_paths) -> pl.DataFrame:
        lo, hi = date(2017, 12, 1), date(2020, 6, 1)
        self._write_msf(
            test_paths,
            [
                ("GBR", 10, "g10", 0, None, lo, hi),
                ("USA", 200001, "g20", 0, None, lo, hi),
                ("USA", 30, "g30", 1, 30, lo, hi),
                ("USA", 31, None, 1, 30, lo, hi),
                ("USA", 40, "g40", 1, 40, date(1965, 12, 1), date(1966, 12, 1)),
            ],
        )
        d17, d18, d19 = date(2017, 12, 31), date(2018, 12, 31), date(2019, 12, 31)
        self._write_accounting(
            test_paths,
            [
                ("g10", d17, 1.0, 0.0),
                ("g10", d18, 1.0, 0.2),
                ("g10", d19, 1.0, 0.3),
                ("g20", d18, 1.0, 0.0),
                ("g30", d17, 1.0, 0.0),
                ("g30", d18, 1.0, 0.0),
            ],
            [("g10", d18, 0.1), ("g10", d19, 0.4), ("g20", d18, 0.05), ("g30", d18, 0.07)],
        )
        fundq_us = pl.DataFrame(
            {
                "gvkey": ["g20", "g20", "g30", "g40", "g40"],
                "datadate": [
                    date(2019, 9, 30),
                    date(2019, 12, 31),  # rdq <= datadate: dropped
                    date(2019, 9, 30),
                    date(1965, 12, 31),
                    date(1966, 3, 31),  # no rdq: never usable
                ],
                "rdq": [
                    date(2019, 10, 25),
                    date(2019, 12, 31),
                    date(2019, 10, 25),
                    date(1966, 2, 15),
                    None,
                ],
                "roe": [0.1, 0.5, 0.2, 0.1, 0.5],
            }
        )
        return fundq_us

    def test_annual_table(self, test_paths):
        """Fiscal year y-1 applies to port_year y through the June-y gvkey; the
        class 31 without one takes its permco's record."""
        self._inputs(test_paths)
        out = hxz_annual_characteristics(test_paths)
        assert out.columns == ["id", "port_year", "inv", "be_a"]
        assert out.rows() == [
            (10, 2018, None, 1.0),
            (10, 2019, 0.1, 1.0),
            (10, 2020, 0.4, 1.0),
            (30, 2018, None, 1.0),
            (30, 2019, pytest.approx(0.07), 1.0),
            (31, 2018, None, 1.0),
            (31, 2019, pytest.approx(0.07), 1.0),
            (200001, 2019, 0.05, 1.0),
        ]

    def test_us_ia_lag_after_link(self, test_paths):
        """US I/A (at_gr1) needs the link at the previous fiscal year-end: g30 links
        to permno 30 from June 2000, so the 1999 report is no lag and fiscal 2000 has
        no I/A."""
        self._write_msf(test_paths, [("USA", 30, "g30", 1, 30, date(2000, 6, 1), date(2002, 6, 1))])
        d99, d00, d01 = date(1999, 12, 31), date(2000, 12, 31), date(2001, 12, 31)
        self._write_accounting(
            test_paths,
            [("g30", d, 1.0, 0.0) for d in (d99, d00, d01)],
            [("g30", d00, 0.5), ("g30", d01, 1.0)],
        )
        out = hxz_annual_characteristics(test_paths)
        assert out.filter(pl.col("id") == 30).select("port_year", "inv").rows() == [
            (2000, None),
            (2001, None),
            (2002, 1.0),
        ]

    def test_roe_table(self, test_paths):
        fundq_us = self._inputs(test_paths)
        roe = hxz_roe_by_month(test_paths, fundq_us)
        assert roe.columns == ["id", "ym", "roe"]

        def at(i: int, y: int, m: int) -> list[float]:
            return roe.filter((pl.col("id") == i) & (pl.col("ym") == y * 12 + m))["roe"].to_list()

        # GBR: annual roe_a from 6 to 18 months after the fiscal year-end; latest year wins
        assert [at(10, 2019, 5), at(10, 2019, 6), at(10, 2020, 6)] == [[], [0.2], [0.3]]
        # US Compustat: month after rdq to six months after the quarter end
        assert [at(200001, 2019, m) for m in (10, 11)] == [[], [0.1]]
        assert [at(200001, 2020, m) for m in (3, 4)] == [[0.1], []]
        # US CRSP: the world_msf gvkey of the month (g30); class 31, without one,
        # takes its permco's Roe
        assert at(30, 2019, 11) == [0.2]
        assert (
            roe.filter(pl.col("id") == 31)
            .drop("id")
            .equals(roe.filter(pl.col("id") == 30).drop("id"))
        )
        # No sample start: a 1966 Roe exists; a quarter without rdq is never used
        assert [at(40, 1966, m) for m in (2, 3, 6, 7)] == [[], [0.1], [0.1], []]


class TestHxzUsClassFill:
    """_hxz_us_class_fill: a US share class without its own record takes its
    permco's (the permco's smallest permno with one), in the periods the class
    has a row."""

    @staticmethod
    def _fill(
        firms: list[tuple[int, int, int]],
        records: list[tuple[int, int, float, float]],
    ) -> list[tuple]:
        annual = pl.DataFrame(
            records,
            schema={"id": pl.Int64, "port_year": pl.Int64, "inv": pl.Float64, "be_a": pl.Float64},
            orient="row",
        )
        out = _hxz_us_class_fill(annual, _firms(firms), "port_year")
        assert out.columns == annual.columns
        return out.sort("id", "port_year").rows()

    def test_secondary_class_gets_company_record(self):
        # Class 1 is linked, class 2 is not (GOOGL/GOOG); class 2 lists in 2021 only
        firms = [(1, 2020, 1), (1, 2021, 1), (2, 2021, 1)]
        out = self._fill(firms, [(1, 2020, 0.1, 5.0), (1, 2021, 0.2, 6.0)])
        assert out == [(1, 2020, 0.1, 5.0), (1, 2021, 0.2, 6.0), (2, 2021, 0.2, 6.0)]

    def test_class_with_own_record_keeps_it(self):
        # 20 and 21 both linked in 2020 and keep their own records; 22 takes the
        # smallest permno's; in 2021 only 20 has a record
        firms = [(i, y, 20) for i in (20, 21, 22) for y in (2020, 2021)]
        out = self._fill(firms, [(20, 2020, 0.1, 5.0), (21, 2020, 0.4, 5.0), (20, 2021, 0.2, 6.0)])
        assert out == [
            (20, 2020, 0.1, 5.0),
            (20, 2021, 0.2, 6.0),
            (21, 2020, 0.4, 5.0),
            (21, 2021, 0.2, 6.0),
            (22, 2020, 0.1, 5.0),
            (22, 2021, 0.2, 6.0),
        ]


# ---------------------------------------------------------------------------
# Two fiscal calendars on one quarter end — one_row_per_date
# ---------------------------------------------------------------------------


class TestHxzTwoCalendarQuarters:
    """A firm that changes its fiscal year-end reports some quarter ends under
    both calendars. one_row_per_date keeps the established calendar's row, so its
    announcement date (rdq) times the quarter's Roe."""

    def test_established_calendar_kept(self):
        # FYE December, then June: 1999-09-30 and 1999-12-31 appear as FY1999
        # Q3/Q4 (fyr 12) and as FY2000 Q1/Q2 (fyr 6).
        fq = pl.DataFrame(
            [
                (date(1999, 3, 31), 12, 1999, 1, date(1999, 5, 1), 0),
                (date(1999, 6, 30), 12, 1999, 2, date(1999, 8, 1), 1),
                (date(1999, 9, 30), 12, 1999, 3, date(1999, 11, 1), 2),
                (date(1999, 12, 31), 12, 1999, 4, date(2000, 2, 1), 3),
                (date(1999, 9, 30), 6, 2000, 1, date(1999, 11, 5), 4),
                (date(1999, 12, 31), 6, 2000, 2, date(2000, 2, 5), 5),
                (date(2000, 3, 31), 6, 2000, 3, date(2000, 5, 1), 6),
            ],
            schema=["datadate", "fyr", "fyearq", "fqtr", "rdq", "n"],
            orient="row",
        ).with_columns(gvkey=pl.lit("g1"))
        out = (
            fq.lazy()
            .with_columns(source=pl.lit("NA"))
            .pipe(one_row_per_date)
            .collect()
            .sort("datadate")
        )
        assert out["datadate"].to_list() == [
            date(1999, 3, 31),
            date(1999, 6, 30),
            date(1999, 9, 30),
            date(1999, 12, 31),
            date(2000, 3, 31),
        ]
        assert out["fyr"].to_list() == [12, 12, 12, 12, 6]
        assert out["rdq"].to_list()[2:4] == [date(1999, 11, 1), date(2000, 2, 1)]
