"""
Unit tests for HXZ q-factor builder helpers in aux_functions.py.

Covers the build steps in order: build_hxz_panel, load_hxz_fundq, the I/A and Roe
tables (compute_hxz_annual_characteristics, compute_hxz_roe_by_month,
_hxz_us_class_fill), assign_hxz_portfolios, compute_hxz_factor_returns, and the
two-calendar quarter dedup (one_row_per_date).

Does NOT call gen_hxz_data (covered by golden test) and does NOT require
WRDS I/O for helpers that only need in-memory DataFrames.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from jkp.data.aux_functions import (
    _hxz_us_class_fill,
    assign_hxz_portfolios,
    build_hxz_panel,
    compute_hxz_annual_characteristics,
    compute_hxz_factor_returns,
    compute_hxz_roe_by_month,
    create_announcement_dates_table,
    load_hxz_fundq,
    one_row_per_date,
)
from jkp.data.config import (
    FACTOR_MIN_STOCKS_BP,
    US_EXCNTRY,
)
from tests.unit.test_gen_ff_data import _write_world_dsf, _write_world_msf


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
        **{c: pl.lit(0.0) for c in ("ope_x", "mib", "mibt", "mibn")},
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


def _firms(rows: list[tuple[int, int, int]]) -> pl.DataFrame:
    """[id, port_year, firm] rows: each class's permco in each period."""
    schema = {"id": pl.Int64, "port_year": pl.Int64, "firm": pl.Int64}
    return pl.DataFrame(rows, schema=schema, orient="row")


_JAN, _FEB, _APR = date(2020, 1, 31), date(2020, 2, 29), date(2020, 4, 30)


def _write_panel_inputs(test_paths, rows: list[dict]) -> None:
    """Monthly world_msf and raw CIZ files for build_hxz_panel. `rows` are
    _write_world_msf rows that may also give sic, naics and gics."""
    industry = ("sic", "naics", "gics")
    _write_world_msf(test_paths, [{k: v for k, v in r.items() if k not in industry} for r in rows])
    path = test_paths.interim_dir / "world_msf.parquet"
    extra = pl.DataFrame(
        {"id": [r["id"] for r in rows], "eom": [r["eom"] for r in rows]}
        | {c: [r.get(c) for r in rows] for c in industry},
        schema={"id": pl.Int64, "eom": pl.Date, "sic": pl.Int64, "naics": pl.Utf8, "gics": pl.Utf8},
    )
    pl.read_parquet(path).join(extra, on=["id", "eom"], how="left").write_parquet(path)
    us = [r for r in rows if r.get("excntry", US_EXCNTRY) == US_EXCNTRY]
    pl.DataFrame(
        {
            "permno": [r["id"] for r in us],
            "mthcaldt": [r["eom"] for r in us],
            "mthprcdt": [r.get("mthprcdt", r["eom"]) for r in us],
            "usincflg": ["Y"] * len(us),
            "siccd": [r.get("siccd") for r in us],
        },
        schema={
            "permno": pl.Int64,
            "mthcaldt": pl.Date,
            "mthprcdt": pl.Date,
            "usincflg": pl.Utf8,
            "siccd": pl.Int64,
        },
    ).write_parquet(test_paths.raw_tables_dir / "crsp_msf_v2.parquet")
    _write_no_naics_history(test_paths)


def _write_no_naics_history(test_paths) -> None:
    """An empty crsp_stksecurityinfohist: the universe's FF breakpoint screen reads
    NAICS history, which HXZ doesn't use."""
    pl.DataFrame(
        schema={
            "permno": pl.Int64,
            "secinfostartdt": pl.Date,
            "secinfoenddt": pl.Date,
            "naics": pl.Utf8,
        }
    ).write_parquet(test_paths.raw_tables_dir / "crsp_stksecurityinfohist.parquet")


class TestLoadHxzFundq:
    """load_hxz_fundq: NA screen, one row per fiscal quarter and quarter end, and
    jkp's niq_be."""

    @staticmethod
    def _write(test_paths, rows: list[dict], acc_rows: list[dict] | None = None) -> None:
        """comp_fundq rows (overrides of a g1 2020Q1 report) and acc_std_qtr rows."""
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
            "rp": "Q",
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
            "rp": pl.Utf8,
        }
        pl.DataFrame([base | r for r in rows], schema=schema).write_parquet(
            test_paths.raw_tables_dir / "comp_fundq.parquet"
        )
        acc_schema = {
            "gvkey": pl.Utf8,
            "curcd": pl.Utf8,
            "datadate": pl.Date,
            "source": pl.Utf8,
            "be_x": pl.Float64,
            "ni_qtr": pl.Float64,
        }
        pl.DataFrame(acc_rows or [], schema=acc_schema).write_parquet(
            test_paths.interim_dir / "acc_std_qtr.parquet"
        )
        create_announcement_dates_table(test_paths)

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

        out = load_hxz_fundq(test_paths)

        assert out.columns == ["gvkey", "datadate", "rdq", "roe"]
        assert out.select("gvkey", "datadate", "rdq").rows() == [
            ("g0", date(2020, 3, 31), date(2020, 5, 1)),
            ("g1", date(2020, 4, 30), date(2020, 4, 1)),
            ("g2", date(2020, 6, 30), date(2020, 9, 1)),
        ]

    def test_roe_is_niq_be_from_na_rows(self, test_paths):
        """Roe = ni_qtr over the be_x of 3 months earlier on acc_std_qtr's grid."""
        eoms = (
            pl.date_range(date(2020, 1, 1), date(2021, 1, 1), "1mo", eager=True)
            .dt.month_end()
            .to_list()
        )
        reports = {2: (100.0, 1.0), 5: (110.0, 5.0), 8: (-5.0, 6.0), 11: (120.0, 7.0)}
        acc = [
            {
                "gvkey": "g1",
                "curcd": "USD",
                "datadate": d,
                "source": "NA" if k in reports else None,
                "be_x": reports[k][0] if k in reports else None,
                "ni_qtr": reports[k][1] if k in reports else None,
            }
            for k, d in enumerate(eoms[:12])
        ] + [
            {"gvkey": "g2", "curcd": "USD", "datadate": d, "source": s, "be_x": 50.0, "ni_qtr": 1.0}
            for d, s in zip(eoms[:4], [None, None, None, "GLOBAL"], strict=True)
        ]
        quarters = [
            {"gvkey": "g1", "fqtr": q, "datadate": eoms[k], "rdq": eoms[k + 1]}
            for q, k in zip((1, 2, 3, 4), reports, strict=True)
        ] + [{"gvkey": "g2", "datadate": eoms[3], "rdq": eoms[4]}]
        self._write(test_paths, quarters, acc)

        out = load_hxz_fundq(test_paths)

        # Mar: nothing 3 months earlier; Jun: 5/100; Sep: 6/110; Dec: be_x 3 months
        # earlier is <= 0, so null. g2's report is GLOBAL: no Roe.
        assert out.select("gvkey", "datadate", "roe").rows() == [
            ("g1", eoms[2], None),
            ("g1", eoms[5], pytest.approx(0.05)),
            ("g1", eoms[8], pytest.approx(6.0 / 110.0)),
            ("g1", eoms[11], None),
            ("g2", eoms[3], None),
        ]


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


class TestComputeHxzCharacteristics:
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

    def test_row_roe_runs_18_months_from_its_announcement(self, test_paths):
        """Without a newer report, an announced ex-US Roe lasts 18 months after the
        announcement (g11: March 2019 -> April 2019 to September 2020); an undated one
        counts as announced 5 months after the fiscal year-end (g13: June 2019 to
        November 2020); an announcement more than 18 months after the fiscal year-end
        gives no Roe (g12: August 2020)."""
        lo, hi = date(2017, 12, 1), date(2021, 6, 1)
        self._write_msf(test_paths, [("GBR", i, f"g{i}", 0, None, lo, hi) for i in (11, 12, 13)])
        d17, d18 = date(2017, 12, 31), date(2018, 12, 31)
        self._write_accounting(
            test_paths,
            [(g, d, 1.0, ni) for g in ("g11", "g12", "g13") for d, ni in ((d17, 0.0), (d18, 0.2))],
            [],
        )
        pl.DataFrame(
            {
                "source": ["ibes", "ibes"],
                "gvkey": ["g11", "g12"],
                "datadate": [d18, d18],
                "rdq": [date(2019, 3, 15), date(2020, 8, 3)],
            }
        ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")
        fundq_us = pl.DataFrame(
            schema={"gvkey": pl.Utf8, "datadate": pl.Date, "rdq": pl.Date, "roe": pl.Float64}
        )

        roe = compute_hxz_roe_by_month(test_paths, fundq_us)

        def span(i: int) -> tuple[int, int]:
            months = roe.filter(pl.col("id") == i)["ym"]
            return (months.min(), months.max())

        assert span(11) == (2019 * 12 + 4, 2020 * 12 + 9)
        assert span(13) == (2019 * 12 + 6, 2020 * 12 + 11)
        assert roe.filter(pl.col("id") == 12).is_empty()

    @classmethod
    def _row_roe_at_fallback_start(
        cls, test_paths, reports: list[tuple[str, date]], be: list, ni: list
    ) -> list[list[float]]:
        """Undated ex-US reports (one GBR security per gvkey): the Roe each security
        has in the first month its report is usable, 6 months after the fiscal
        year-end. A later report is not usable yet, so that is the report's own Roe,
        or a previous one still in its window."""
        gvkeys = sorted({g for g, _ in reports})
        cls._write_msf(
            test_paths,
            [
                ("GBR", i, g, 0, None, date(2017, 12, 1), date(2025, 12, 1))
                for i, g in enumerate(gvkeys)
            ],
        )
        _write_acc(
            test_paths.interim_dir / "acc_std_ann.parquet",
            [(g, d, b, n) for (g, d), b, n in zip(reports, be, ni, strict=True)],
        )
        pl.DataFrame(
            schema={"source": pl.Utf8, "gvkey": pl.Utf8, "datadate": pl.Date, "rdq": pl.Date}
        ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")
        fundq_us = pl.DataFrame(
            schema={"gvkey": pl.Utf8, "datadate": pl.Date, "rdq": pl.Date, "roe": pl.Float64}
        )
        roe = compute_hxz_roe_by_month(test_paths, fundq_us)
        return [
            roe.filter(
                (pl.col("id") == gvkeys.index(g)) & (pl.col("ym") == d.year * 12 + d.month + 6)
            )["roe"].to_list()
            for g, d in reports
        ]

    def test_row_roe_uses_previous_be(self, test_paths):
        """roe = ni_x over the previous report's be_x: none for the first report, a
        missing lagged be_x (2021) or a previous be_x <= 0 (2024); a null Roe leaves
        the previous year's in place."""
        dates = [date(y, 12, 31) for y in range(2018, 2025)]
        got = self._row_roe_at_fallback_start(
            test_paths,
            [("002", d) for d in dates],
            [50.0, 100.0, None, 80.0, 40.0, -10.0, 60.0],
            [5.0, 20.0, 30.0, 8.0, 4.0, 1.0, 6.0],
        )
        assert got == [
            [],
            [pytest.approx(20.0 / 50.0)],
            [pytest.approx(30.0 / 100.0)],
            [pytest.approx(30.0 / 100.0)],
            [pytest.approx(4.0 / 80.0)],
            [pytest.approx(1.0 / 40.0)],
            [pytest.approx(1.0 / 40.0)],
        ]

    def test_row_roe_needs_report_12_months_earlier(self, test_paths):
        """A gap year (003), a 15-month year (004: Dec 2019 -> Mar 2021) and a
        3-month stub (005: Dec 2019 -> Mar 2020) leave Roe null."""
        reports = [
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
        got = self._row_roe_at_fallback_start(
            test_paths, reports, [100.0] * len(reports), [10.0] * len(reports)
        )
        tenth = [pytest.approx(0.1)]
        assert got == [[], tenth, [], [], [], tenth, [], [], tenth]

    def test_annual_table(self, test_paths):
        """Fiscal year y-1 applies to port_year y through the June-y gvkey; the
        class 31 without one takes its permco's record."""
        self._inputs(test_paths)
        out = compute_hxz_annual_characteristics(test_paths)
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
        """US I/A (at_gr1) needs the security at the previous fiscal year-end: permno
        30 trades from June 2000, so the 1999 report is no lag and fiscal 2000 has no
        I/A."""
        self._write_msf(test_paths, [("USA", 30, "g30", 1, 30, date(2000, 6, 1), date(2002, 6, 1))])
        d99, d00, d01 = date(1999, 12, 31), date(2000, 12, 31), date(2001, 12, 31)
        self._write_accounting(
            test_paths,
            [("g30", d, 1.0, 0.0) for d in (d99, d00, d01)],
            [("g30", d00, 0.5), ("g30", d01, 1.0)],
        )
        out = compute_hxz_annual_characteristics(test_paths)
        assert out.filter(pl.col("id") == 30).select("port_year", "inv").rows() == [
            (2000, None),
            (2001, None),
            (2002, 1.0),
        ]

    def test_us_ia_lag_across_gvkey_change(self, test_paths):
        """The security, not the gvkey, must exist at the previous fiscal year-end:
        permno 30 trades as SPAC gS until May 2000 and as g30 from June 2000, so
        fiscal 2000 keeps its I/A."""
        self._write_msf(
            test_paths,
            [
                ("USA", 30, "gS", 1, 30, date(1999, 6, 1), date(2000, 5, 1)),
                ("USA", 30, "g30", 1, 30, date(2000, 6, 1), date(2002, 6, 1)),
            ],
        )
        d99, d00, d01 = date(1999, 12, 31), date(2000, 12, 31), date(2001, 12, 31)
        self._write_accounting(
            test_paths,
            [("g30", d, 1.0, 0.0) for d in (d99, d00, d01)],
            [("g30", d00, 0.5), ("g30", d01, 1.0)],
        )
        out = compute_hxz_annual_characteristics(test_paths)
        assert out.filter(pl.col("id") == 30).select("port_year", "inv").rows() == [
            (2000, None),
            (2001, 0.5),
            (2002, 1.0),
        ]

    def test_roe_table(self, test_paths):
        fundq_us = self._inputs(test_paths)
        # g10's FY2018 is announced in March 2019 (and again later, under another
        # periodicity: the earliest counts); its FY2019 has no announcement date.
        pl.DataFrame(
            {
                "source": ["ibes", "ibes"],
                "gvkey": ["g10", "g10"],
                "datadate": [date(2018, 12, 31), date(2018, 12, 31)],
                "rdq": [date(2019, 3, 15), date(2019, 4, 2)],
            }
        ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")
        roe = compute_hxz_roe_by_month(test_paths, fundq_us)
        assert roe.columns == ["id", "ym", "roe"]

        def at(i: int, y: int, m: int) -> list[float]:
            return roe.filter((pl.col("id") == i) & (pl.col("ym") == y * 12 + m))["roe"].to_list()

        # GBR: annual roe_a from the month after its announcement (FY2018: March 2019),
        # or 6 months after the fiscal year-end without one (FY2019), to 18 months
        # after it; the latest year wins
        assert [at(10, 2019, m) for m in (3, 4)] == [[], [0.2]]
        assert [at(10, 2020, m) for m in (5, 6)] == [[0.2], [0.3]]
        # US Compustat: month after rdq to seven months after the quarter end
        assert [at(200001, 2019, m) for m in (10, 11)] == [[], [0.1]]
        assert [at(200001, 2020, m) for m in (4, 5)] == [[0.1], []]
        # US CRSP: the world_msf gvkey of the month (g30); class 31, without one,
        # takes its permco's Roe
        assert at(30, 2019, 11) == [0.2]
        assert (
            roe.filter(pl.col("id") == 31)
            .drop("id")
            .equals(roe.filter(pl.col("id") == 30).drop("id"))
        )
        # No sample start: a 1966 Roe exists; a quarter without rdq is never used
        assert [at(40, 1966, m) for m in (2, 3, 7, 8)] == [[], [0.1], [0.1], []]


class TestBuildHxzPanel:
    """build_hxz_panel: lagged ME, gap-nulled returns, universe filters and is_fin."""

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

        out = build_hxz_panel(test_paths, "monthly").sort("id", "date")

        assert out["id"].to_list() == [1, 1, 1, 2]
        assert out["me_lag1"].to_list() == [None, 10.0, None, None]

    def test_monthly_us_me_needs_a_last_trading_day_price(self, test_paths):
        """Security 1's February price is from an earlier day and security 2 has no
        price date: their February ME (and 1's March lag) are null. The ex-US
        security 101 keeps its ME."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "me": 10.0, **self._NYSE},
                {"id": 1, "eom": _FEB, "me": 20.0, "mthprcdt": date(2020, 2, 27), **self._NYSE},
                {"id": 1, "eom": date(2020, 3, 31), "me": 30.0, **self._NYSE},
                {"id": 2, "eom": _FEB, "me": 7.0, "mthprcdt": None, **self._NYSE},
                {"id": 101, "eom": _FEB, "me": 5.0, "excntry": "GBR", "source_crsp": 0,
                 "size_grp": "large"},
            ],
        )  # fmt: skip

        out = build_hxz_panel(test_paths, "monthly").sort("id", "date")

        assert out["me"].to_list() == [10.0, None, 30.0, None, 5.0]
        assert out["me_lag1"].to_list() == [None, 10.0, None, None, None]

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

        out = build_hxz_panel(test_paths, "monthly").sort("id", "date")

        assert out["ret"].to_list() == [0.01, None, None]

    def test_us_universe_filters_and_rows_without_me_stay(self, test_paths):
        """US rows must be common, US-incorporated and on N/A/Q; a row without ME
        stays in every country (5, 103). bp_pool follows the FF universe: NYSE in the
        US, size_grp small, large or mega elsewhere."""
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

        out = build_hxz_panel(test_paths, "monthly").sort("id")

        assert out["id"].to_list() == [1, 2, 5, 101, 102, 103]
        assert out["bp_pool"].to_list() == [True, False, True, True, False, True]

    def test_date_start(self, test_paths):
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, **self._NYSE},
                {"id": 1, "eom": _FEB, **self._NYSE},
                {"id": 1, "eom": _APR, **self._NYSE},
            ],
        )

        out = build_hxz_panel(test_paths, "monthly", date_start=date(2020, 2, 1))

        assert out.sort("date")["date"].to_list() == [_FEB, _APR]

    def test_us_is_fin_from_world_sic(self, test_paths):
        """US: SIC 6000-6999 on world_msf sic; no sic is non-financial; NAICS is ignored."""
        us = {"eom": _JAN, **self._NYSE}
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "sic": 6020, **us},
                {"id": 2, "sic": 3000, **us},
                {"id": 3, **us},  # no industry at all
                {"id": 4, "sic": 3000, "naics": "522110", **us},  # US uses SIC only
            ],
        )

        out = build_hxz_panel(test_paths, "monthly").sort("id")

        assert out["is_fin"].to_list() == [True, False, False, False]
        assert out["size_pool_any_be"].all()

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

        out = build_hxz_panel(test_paths, "monthly").sort("id")

        assert out["is_fin"].to_list() == [True, True, True, False, False, True, True, False, False]
        assert not out["size_pool_any_be"].any()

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
                "siccd": [None] * 4,
            },
            schema_overrides={"siccd": pl.Int64},
        ).write_parquet(test_paths.raw_tables_dir / "crsp_dsf_v2.parquet")
        _write_no_naics_history(test_paths)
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

        out = build_hxz_panel(test_paths, "daily").sort("id", "date")

        assert out.columns == ["excntry", "date", "me", "bp_pool", "id", "ret", "me_lag1"]
        assert out.filter(pl.col("id") == 1)["me_lag1"].to_list() == [None, 10.0, 11.0]
        assert out.filter(pl.col("id") == 2)["me_lag1"].to_list() == [None]
        assert out.filter(pl.col("id") == 101)["me_lag1"].to_list() == [None, 5.0]
        assert out.filter(pl.col("id") == 102)["me"].to_list() == [None]  # stays
        # a return over more than FF_RET_MAX_GAP_DAYS days is null
        assert out.filter(pl.col("id") == 1)["ret"].to_list() == [0.01, None, 0.01]


class TestAssignHxzPortfolios:
    """assign_hxz_portfolios: June size and I/A sorts from the annual table,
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
                "size_pool_any_be": [True] * n,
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
        # One stock: the minimum-stock rule is not what these tests check.
        return assign_hxz_portfolios(
            self._panel(is_fin), self._annual(), self._roe(), min_stocks_bp=1
        ).sort("date")

    def test_june_sort_held_july_to_june(self):
        """The June 2020 sort is held from July 2020 to June 2021."""
        out = self._classify()
        assert out["sizeport"].to_list() == [None, 1, 1, 1]
        assert out["invport"].to_list() == [None, 1, 1, 1]

    def test_roe_attached_by_month(self):
        out = self._classify()
        assert out["roeport"].to_list() == [1, 1, 1, 1]

    def test_financial_firm_enters_no_sort(self):
        out = self._classify(is_fin=True)
        for col in ("sizeport", "invport", "roeport"):
            assert out[col].null_count() == out.height


class TestAssignHxzPortfoliosSorts:
    """assign_hxz_portfolios' sorts on one June date: size 1 at or below the size
    median, else 2; I/A and Roe 1, 2, 3 by their 30th and 70th percentiles."""

    @staticmethod
    def _classify(rows: list[dict], min_stocks_bp: int = 1) -> pl.DataFrame:
        """rows: id plus overrides of excntry "USA", me 100, be_a 1, inv 0.1,
        roe 0.1, is_fin False, bp_pool True. Returns July 2020, the first month
        the June 2020 sort holds; Roe is that month's."""
        base = {
            "excntry": "USA",
            "me": 100.0,
            "be_a": 1.0,
            "inv": 0.1,
            "roe": 0.1,
            "is_fin": False,
            "bp_pool": True,
        }
        df = pl.DataFrame([{**base, **r} for r in rows]).with_columns(
            pl.col("me", "be_a", "inv", "roe").cast(pl.Float64),
            size_pool_any_be=pl.col("excntry") == US_EXCNTRY,
        )
        cols = ["excntry", "id", "date", "me", "is_fin", "bp_pool", "size_pool_any_be"]
        panel = pl.concat(
            df.with_columns(date=pl.lit(d)).select(cols)
            for d in (date(2020, 6, 30), date(2020, 7, 31))
        )
        annual = df.select("id", "inv", "be_a", port_year=pl.lit(2020))
        roe = df.select("id", "roe", ym=pl.lit(2020 * 12 + 7, pl.Int64))
        return (
            assign_hxz_portfolios(panel, annual, roe, min_stocks_bp)
            .filter(pl.col("date") == date(2020, 7, 31))
            .sort("id")
        )

    def test_size_median_split(self):
        out = self._classify([{"id": i, "me": i * 10.0} for i in range(1, 5)])
        # median of 10, 20, 30, 40 is 20 (QUANTILE_DISC)
        assert out["sizeport"].to_list() == [1, 1, 2, 2]

    def test_us_size_median_counts_missing_be(self):
        """The US median pools non-financials with a missing BE (id 3), not
        financials (id 5); id 3 itself is not sorted."""
        rows = [
            {"id": 1, "me": 10.0},
            {"id": 2, "me": 20.0},
            {"id": 3, "me": 30.0, "be_a": None},
            {"id": 5, "me": 1.0, "is_fin": True},
        ]
        # pool me = 10, 20, 30: median 20; without id 3 it would be 10
        assert self._classify(rows)["sizeport"].to_list() == [1, 1, None, None]

    def test_ex_us_size_median_needs_positive_be(self):
        rows = [
            {"id": 1, "excntry": "GBR", "me": 10.0},
            {"id": 2, "excntry": "GBR", "me": 20.0},
            {"id": 3, "excntry": "GBR", "me": 30.0, "be_a": None},
        ]
        # pool me = 10, 20: median 10
        assert self._classify(rows)["sizeport"].to_list() == [1, 2, None]

    def test_ia_and_roe_terciles(self):
        """0.1..1.0: 30th percentile 0.3, 70th 0.7 (QUANTILE_DISC)."""
        rows = [{"id": i, "inv": i / 10, "roe": i / 10} for i in range(1, 11)]
        out = self._classify(rows)
        terciles = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
        assert out["invport"].to_list() == terciles
        assert out["roeport"].to_list() == terciles

    def test_ineligible_gets_no_size_or_ia_port(self):
        rows = [{"id": 1, "be_a": -1.0}] + [{"id": i, "me": i * 10.0} for i in range(2, 12)]
        out = self._classify(rows)
        assert out["sizeport"][0] is None
        assert out["invport"][0] is None
        assert out["sizeport"][1:].null_count() == 0

    def test_financial_or_null_roe_gets_no_roe_port_and_no_say(self):
        """A financial (id 11, roe -5) or a null Roe (id 12) is not sorted and does
        not move the Roe breakpoints."""
        rows = [{"id": i, "roe": i / 10} for i in range(1, 11)]
        rows += [{"id": 11, "roe": -5.0, "is_fin": True}, {"id": 12, "roe": None}]
        out = self._classify(rows)
        assert out["roeport"].to_list() == [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, None, None]

    def test_outside_pool_sorted_on_pool_breakpoints(self):
        """Non-pool stocks (roe -1 and 5) don't move the breakpoints but are sorted."""
        rows = [{"id": i, "roe": i / 10} for i in range(1, 11)]
        rows += [
            {"id": 11, "roe": -1.0, "bp_pool": False},
            {"id": 12, "roe": 5.0, "bp_pool": False},
        ]
        out = self._classify(rows)
        assert out["roeport"].to_list() == [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 1, 3]

    def test_countries_sorted_separately(self):
        """Each country has its own median: every stock in the big-stock country is
        not big by the small-stock country's median."""
        rows = [{"id": i, "excntry": "GBR", "me": float(i)} for i in range(1, 5)]
        rows += [{"id": 10 + i, "excntry": "DEU", "me": 100.0 * i} for i in range(1, 5)]
        assert self._classify(rows)["sizeport"].to_list() == [1, 1, 2, 2, 1, 1, 2, 2]

    @pytest.mark.parametrize("excntry", ["DEU", "USA"])
    def test_below_min_stocks_bp_gets_no_ports(self, excntry):
        rows = [
            {"id": i, "excntry": excntry, "me": i * 10.0, "inv": i / 10, "roe": i / 10}
            for i in range(1, FACTOR_MIN_STOCKS_BP)
        ]
        out = self._classify(rows, min_stocks_bp=FACTOR_MIN_STOCKS_BP)
        for col in ("sizeport", "invport", "roeport"):
            assert out[col].is_null().all()


class TestComputeHxzFactorReturns:
    """Tests for compute_hxz_factor_returns: 18-bucket VW → me_hxz, ia_hxz, roe_hxz."""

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
        result = compute_hxz_factor_returns(df)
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
        result = compute_hxz_factor_returns(df)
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
        result = compute_hxz_factor_returns(df)
        assert result["roe_hxz"][0] == pytest.approx(0.08 - (-0.03))

    @pytest.mark.parametrize("excntry", ["DEU", "USA"])
    def test_below_min_stocks_pf_bucket_nulled(self, excntry):
        """A bucket with n < FACTOR_MIN_STOCKS_PF gets null vwret → null factor legs,
        in every country."""
        date_ = date(2020, 1, 31)
        rows = [
            # Only 1 stock in each small bucket → n=1 < FACTOR_MIN_STOCKS_PF=3 → null
            {
                "excntry": excntry,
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
                "excntry": excntry,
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
        result = compute_hxz_factor_returns(df)
        # With n=1 < FACTOR_MIN_STOCKS_PF, small bucket is null, me_hxz = null - something
        # mean_horizontal skips nulls → me_hxz uses null for avg(small) → None or NaN
        row = result.filter(pl.col("excntry") == excntry)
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
        result = compute_hxz_factor_returns(df)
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
        result = compute_hxz_factor_returns(df)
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
        result = compute_hxz_factor_returns(df, min_stocks_pf=1)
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
        result = compute_hxz_factor_returns(df)
        dates = result["date"].to_list()
        assert dates == sorted(dates)
