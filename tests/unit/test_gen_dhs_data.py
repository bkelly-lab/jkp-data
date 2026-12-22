"""
Unit tests for the DHS (Daniel, Hirshleifer and Sun 2020) factor builder in
aux_functions.py.

One test class per build step, in build order: build_dhs_panel,
compute_dhs_issuance_characteristics, assign_dhs_fin_portfolios,
assign_dhs_pead_portfolios and compute_dhs_factor_returns.

Does NOT call gen_dhs_data (covered by tests/golden/test_gen_dhs_data_golden.py).
"""

from __future__ import annotations

import math
from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import (
    assign_dhs_fin_portfolios,
    assign_dhs_pead_portfolios,
    build_dhs_panel,
    build_dhs_return_data,
    compute_dhs_factor_returns,
    compute_dhs_issuance_characteristics,
    compute_dhs_pead_signal,
)
from jkp.data.config import US_EXCNTRY
from tests.unit.test_gen_hxz_data import _write_panel_inputs

_JAN, _FEB, _MAR = date(2020, 1, 31), date(2020, 2, 29), date(2020, 3, 31)
_JUN, _JUL, _AUG = date(2020, 6, 30), date(2020, 7, 31), date(2020, 8, 31)
_NYSE = {"primaryexch": "N"}

_PANEL_SCHEMA = {
    "excntry": pl.Utf8,
    "id": pl.Int64,
    "date": pl.Date,
    "ret": pl.Float64,
    "me": pl.Float64,
    "me_lag1": pl.Float64,
    "bp_pool": pl.Boolean,
    "is_fin": pl.Boolean,
    "fin_lag1": pl.Boolean,
    "fin_june": pl.Boolean,
}


def _panel(rows: list[dict]) -> pl.DataFrame:
    """A build_dhs_panel frame from rows giving id, date and what differs from a US
    NYSE non-financial stock with ME 5 and me_lag1 5, in the pool and non-financial
    last month."""
    defaults = {"excntry": US_EXCNTRY, "ret": 0.01, "me": 5.0, "me_lag1": 5.0, "bp_pool": True,
                "is_fin": False, "fin_lag1": False, "fin_june": False}  # fmt: skip
    return pl.DataFrame([defaults | r for r in rows], schema=_PANEL_SCHEMA)


def _size_medians(rows: list[tuple[str, date, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"excntry": pl.Utf8, "date": pl.Date, "sizemedn": pl.Float64}, orient="row"
    )


def _issuance(rows: list[tuple[int, date, float | None, float | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"id": pl.Int64, "formation_eom": pl.Date, "ns": pl.Float64, "ir": pl.Float64},
        orient="row",
    )


def _ports(out: pl.DataFrame, col: str, when: date) -> dict[int, str]:
    return dict(out.filter(pl.col("date") == when).select("id", col).iter_rows())


class TestBuildDhsPanel:
    """build_dhs_panel: the authors' stock-month filters on the FF universe."""

    def test_me_screen_judged_at_formation(self, test_paths):
        """No row drops on its own month's return or ME. Security 1's February (no
        return) keeps its ME, so March is weighted by it; security 2's January ME of 0
        is null, so February has no weight; security 3 delists in February with no
        price at month end and keeps its return, weighted by January's ME."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "me": 10.0, **_NYSE},
                {"id": 1, "eom": _FEB, "me": 20.0, "ret": None, **_NYSE},
                {"id": 1, "eom": _MAR, "me": 30.0, **_NYSE},
                {"id": 2, "eom": _JAN, "me": 0.0, **_NYSE},
                {"id": 2, "eom": _FEB, "me": 4.0, **_NYSE},
                {"id": 3, "eom": _JAN, "me": 7.0, **_NYSE},
                {"id": 3, "eom": _FEB, "me": None, "ret": -0.3, **_NYSE},
            ],
        )

        out = build_dhs_panel(test_paths).sort("id", "date")

        assert out.select("id", "date", "me", "me_lag1").rows() == [
            (1, _JAN, 10.0, None),
            (1, _FEB, 20.0, 10.0),
            (1, _MAR, 30.0, 20.0),
            (2, _JAN, None, None),
            (2, _FEB, 4.0, None),
            (3, _JAN, 7.0, None),
            (3, _FEB, None, 7.0),
        ]
        assert out.filter(pl.col("id") == 3)["ret"].to_list()[1] == -0.3

    def test_lags_are_the_previous_months(self, test_paths):
        """February's me_lag1 is January's ME."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "me": 10.0, **_NYSE},
                {"id": 1, "eom": _FEB, "me": 20.0, "primaryexch": "Q"},
            ],
        )

        out = build_dhs_panel(test_paths).sort("date")

        assert out["me_lag1"].to_list() == [None, 10.0]
        assert out["bp_pool"].to_list() == [True, False]
        assert out["in_sample_at_start"].to_list() == [False, True]

    def test_us_stale_price_has_no_me(self, test_paths):
        """February's CRSP price is from before the month's last trading day: the row
        keeps its return (weighted by January's ME) but has no ME, so March has no
        weight, as in the FF and HXZ factors."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "me": 10.0, **_NYSE},
                {"id": 1, "eom": _FEB, "me": 20.0, "mthprcdt": date(2020, 2, 27), **_NYSE},
                {"id": 1, "eom": _MAR, "me": 30.0, **_NYSE},
            ],
        )

        out = build_dhs_panel(test_paths).sort("date")

        assert out["me"].to_list() == [10.0, None, 30.0]
        assert out["me_lag1"].to_list() == [None, 10.0, None]

    def test_first_year(self, test_paths):
        """first_year drops the months before it; the default keeps the full history."""
        _write_panel_inputs(
            test_paths,
            [{"id": 1, "eom": date(1965, 12, 31), **_NYSE}, {"id": 1, "eom": _JAN, **_NYSE}],
        )

        assert build_dhs_panel(test_paths, 1966)["date"].to_list() == [_JAN]
        assert build_dhs_panel(test_paths).height == 2

    def test_stock_keeps_the_month_it_leaves_its_exchange(self, test_paths):
        """Security 1 is on NYSE at the end of January and off the major exchanges
        at the end of February: it keeps February (in the sample at its start), out
        of the breakpoint pool."""
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, **_NYSE},
                {"id": 1, "eom": _FEB, "primaryexch": "X"},
                {"id": 1, "eom": _MAR, "primaryexch": "X"},
            ],
        )

        out = build_dhs_panel(test_paths).sort("date")

        assert out["date"].to_list() == [_JAN, _FEB]
        assert out["bp_pool"].to_list() == [True, False]

    def test_is_fin(self, test_paths):
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": _JAN, "sic": 6020, **_NYSE},
                {"id": 2, "eom": _JAN, "sic": 3000, **_NYSE},
                {"id": 101, "eom": _JAN, "excntry": "GBR", "source_crsp": 0,
                 "size_grp": "large", "naics": "522110"},
            ],
        )  # fmt: skip

        out = build_dhs_panel(test_paths).sort("id")

        assert out["is_fin"].to_list() == [True, False, True]

    def test_fin_june_is_the_formation_months(self, test_paths):
        """Security 1 is financial in June and not in July, security 2 the reverse:
        July's fin_june is June's."""
        jun, jul = date(2020, 6, 30), date(2020, 7, 31)
        _write_panel_inputs(
            test_paths,
            [
                {"id": 1, "eom": jun, "sic": 6020, **_NYSE},
                {"id": 1, "eom": jul, "sic": 3000, **_NYSE},
                {"id": 2, "eom": jun, "sic": 3000, **_NYSE},
                {"id": 2, "eom": jul, "sic": 6020, **_NYSE},
            ],
        )

        out = build_dhs_panel(test_paths).filter(pl.col("date") == jul).sort("id")

        assert out["is_fin"].to_list() == [False, True]
        assert out["fin_june"].to_list() == [True, False]


def _write_issuance_inputs(
    test_paths,
    reports: list[tuple[str, date, float | None, float | None]],
    msf: list[tuple[int, str, date]],
    prelim: list[dict],
    announcements: list[tuple[str, date, date]] = (),
    global_gvkeys: tuple[str, ...] = (),
) -> None:
    """acc_std_ann reports (gvkey, datadate, be_x, csho_gr1), from Compustat Global
    for global_gvkeys, else North America; msf, the (id, gvkey, eom) of US CRSP rows
    that only link a report; world_data_prelim rows giving id, gvkey, eom and what
    differs from a US CRSP row with a return, written over the msf rows of the same
    (id, eom), and the same rows as world_msf; announcement_dates (gvkey, datadate,
    rdq)."""
    pl.DataFrame(
        list(announcements),
        schema={"gvkey": pl.Utf8, "datadate": pl.Date, "rdq": pl.Date},
        orient="row",
    ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")
    pl.DataFrame(
        reports,
        schema={"gvkey": pl.Utf8, "datadate": pl.Date, "be_x": pl.Float64,
                "csho_gr1": pl.Float64},
        orient="row",
    ).with_columns(
        source=pl.when(pl.col("gvkey").is_in(global_gvkeys)).then(pl.lit("GLOBAL")).otherwise(pl.lit("NA"))
    ).write_parquet(
        test_paths.interim_dir / "acc_std_ann.parquet"
    )  # fmt: skip
    defaults = {"excntry": US_EXCNTRY, "source_crsp": 1, "ret": 0.01, "ret_lag_dif": 1,
                "eqnpo_60m": None}  # fmt: skip
    rows = {(i, eom): {"id": i, "gvkey": g, "eom": eom} for i, g, eom in msf}
    rows |= {(r["id"], r["eom"]): r for r in prelim}
    security_months = pl.DataFrame(
        [defaults | r for r in rows.values()],
        schema={"id": pl.Int64, "gvkey": pl.Utf8, "eom": pl.Date, "excntry": pl.Utf8,
                "source_crsp": pl.Int64, "ret": pl.Float64, "ret_lag_dif": pl.Int64,
                "eqnpo_60m": pl.Float64},
    )  # fmt: skip
    # the reports link through world_msf (load_security_gvkeys), the signals read
    # world_data_prelim; both hold the same security-months
    security_months.write_parquet(test_paths.interim_dir / "world_data_prelim.parquet")
    security_months.write_parquet(test_paths.interim_dir / "world_msf.parquet")


def _months(first: date, last: date) -> list[date]:
    return pl.date_range(first, last, "1mo", eager=True).dt.month_end().to_list()


class TestComputeDhsIssuanceCharacteristics:
    """compute_dhs_issuance_characteristics: NS and IR per security and June."""

    def test_us_ns_from_the_linked_report_with_previous_be(self, test_paths):
        """Permno 1 carries gvkey 001 at its 2018 and 2019 fiscal year ends. NS for
        June 2020 is the 2019 report's; NS for June 2019 has no 2017 book equity."""
        _write_issuance_inputs(
            test_paths,
            reports=[("001", date(2018, 12, 31), 5.0, 0.1), ("001", date(2019, 12, 31), 6.0, -0.2)],
            msf=[(1, "001", date(2018, 12, 31)), (1, "001", date(2019, 12, 31))],
            prelim=[],
        )

        out = compute_dhs_issuance_characteristics(test_paths)

        assert out.rows() == [(1, _JUN, pytest.approx(math.log1p(-0.2)), None)]

    def test_negative_previous_be_and_zero_ns_drop(self, test_paths):
        _write_issuance_inputs(
            test_paths,
            reports=[
                ("001", date(2018, 12, 31), -1.0, 0.1),
                ("001", date(2019, 12, 31), 6.0, -0.2),
                ("002", date(2018, 12, 31), 3.0, 0.1),
                ("002", date(2019, 12, 31), 3.0, 0.0),
            ],
            msf=[(i, g, d) for i, g in ((1, "001"), (2, "002"))
                 for d in (date(2018, 12, 31), date(2019, 12, 31))],
            prelim=[],
        )  # fmt: skip

        assert compute_dhs_issuance_characteristics(test_paths).is_empty()

    def test_us_ir_needs_60_returns_and_the_previous_years_book_equity(self, test_paths):
        """Permno 1 has 60 returns up to June 2020 and a fiscal 2019 report with
        positive book equity: IR = -eqnpo_60m, without the fiscal 2020 report, filed
        after June. Permno 2 misses one return in the window: no IR."""
        months = _months(date(2015, 7, 31), _JUN)
        prelim = [
            {"id": i, "gvkey": g, "eom": m, "eqnpo_60m": -0.3 if m == _JUN else None,
             "ret": None if (i == 2 and m == date(2017, 3, 31)) else 0.01}
            for i, g in ((1, "001"), (2, "002")) for m in months
        ]  # fmt: skip
        _write_issuance_inputs(
            test_paths,
            reports=[(g, date(2019, 12, 31), 4.0, 0.0) for g in ("001", "002")],
            msf=[(i, g, date(2019, 12, 31)) for i, g in ((1, "001"), (2, "002"))],
            prelim=prelim,
        )  # fmt: skip

        out = compute_dhs_issuance_characteristics(test_paths)

        assert out.rows() == [(1, _JUN, None, pytest.approx(0.3))]

    def test_us_ir_window_is_60_calendar_months(self, test_paths):
        """Permno 1 has 60 returns up to June 2020, but none from March to August
        2017, when it has no rows: no IR."""
        months = [
            m
            for m in _months(date(2015, 1, 31), _JUN)
            if not date(2017, 3, 1) <= m <= date(2017, 8, 31)
        ]
        prelim = [{"id": 1, "gvkey": "001", "eom": m, "eqnpo_60m": -0.3 if m == _JUN else None}
                  for m in months]  # fmt: skip
        _write_issuance_inputs(
            test_paths,
            reports=[("001", date(2019, 12, 31), 4.0, 0.0)],
            msf=[(1, "001", date(2019, 12, 31))],
            prelim=prelim,
        )

        assert len(months) == 60
        assert compute_dhs_issuance_characteristics(test_paths).is_empty()

    def test_ex_us_by_gvkey_on_june_rows(self, test_paths):
        """Security 101 (gvkey 100): NS of fiscal 2019 with 2018 book equity, IR with
        2019 book equity."""
        _write_issuance_inputs(
            test_paths,
            reports=[("100", date(2018, 12, 31), 2.0, 0.05), ("100", date(2019, 12, 31), 3.0, 0.1)],
            msf=[],
            prelim=[{"id": 101, "gvkey": "100", "eom": _JUN, "excntry": "GBR", "source_crsp": 0,
                     "eqnpo_60m": 0.2}],
        )  # fmt: skip

        out = compute_dhs_issuance_characteristics(test_paths)

        assert out.rows() == [(101, _JUN, pytest.approx(math.log1p(0.1)), pytest.approx(-0.2))]

    def test_ex_us_report_announced_after_june_gives_no_signal(self, test_paths):
        """Fiscal 2019 reports for the June 2020 sort: gvkey 100 announced in April
        2020 and gvkey 300 without a date count as known; gvkey 200, announced in
        August 2020, is not known in June: neither NS nor IR. Gvkey 400 moved its
        year end from March to December: its December 2019 report, announced in
        August 2020, gives way to its March 2019 report. Gvkey 500's 2018 report,
        announced late for the June 2019 sort, still gives the 2018 book equity of
        the June 2020 sort."""
        gvkeys = ("100", "200", "300", "500")
        _write_issuance_inputs(
            test_paths,
            reports=[(g, d, 2.0, 0.1) for g in gvkeys
                     for d in (date(2018, 12, 31), date(2019, 12, 31))]
            + [("400", date(2018, 3, 31), 2.0, 0.1), ("400", date(2019, 3, 31), 2.0, 0.3),
               ("400", date(2019, 12, 31), 2.0, 0.5)],
            msf=[],
            prelim=[{"id": int(g) + 1, "gvkey": g, "eom": _JUN, "excntry": "GBR",
                     "source_crsp": 0, "eqnpo_60m": 0.2} for g in (*gvkeys, "400")],
            announcements=[("100", date(2019, 12, 31), date(2020, 4, 20)),
                           ("200", date(2019, 12, 31), date(2020, 8, 3)),
                           ("400", date(2019, 12, 31), date(2020, 8, 3)),
                           ("500", date(2018, 12, 31), date(2019, 8, 5))],
        )  # fmt: skip

        out = compute_dhs_issuance_characteristics(test_paths).sort("id")

        assert out["id"].to_list() == [101, 301, 401, 501]
        assert out.filter(pl.col("id") == 501)["ns"].is_not_null().item()
        assert out.filter(pl.col("id") == 401)["ns"].item() == pytest.approx(math.log1p(0.3))

    def test_ex_us_falls_back_to_the_fiscal_year_end_gvkey(self, test_paths):
        """Security 101 has no gvkey on its June 2020 row; it carried gvkey 100 at
        the December 2019 year end and takes that report. Security 201's June gvkey
        200 has a report, so its year-end gvkey 300 is not used."""
        dec = date(2019, 12, 31)
        _write_issuance_inputs(
            test_paths,
            reports=[(g, d, 2.0, ns) for g, ns in (("100", 0.1), ("200", 0.2), ("300", 0.3))
                     for d in (date(2018, 12, 31), dec)],
            msf=[],
            prelim=[{"id": i, "gvkey": g, "eom": m, "excntry": "GBR", "source_crsp": 0}
                    for i, g, m in ((101, None, _JUN), (101, "100", dec),
                                    (201, "200", _JUN), (201, "300", dec))],
        )  # fmt: skip

        out = compute_dhs_issuance_characteristics(test_paths).sort("id")

        assert out.rows() == [
            (101, _JUN, pytest.approx(math.log1p(0.1)), None),
            (201, _JUN, pytest.approx(math.log1p(0.2)), None),
        ]

    def test_global_filer_fallback_fills_only_missing_us_non_crsp_signals(self, test_paths):
        """Gvkeys 100 (a North America filer) and 200 (a Compustat Global filer).
        Each December 2019 report, announced in August 2020, is not known at the
        June 2020 sort under the ex-US rule, which takes the March 2019 report of
        the same year; the US rule takes every report. CRSP permno 1 and US
        securities without CRSP data 2 and 4, which carry their gvkey at the year
        ends, take the US rule. Securities 5 (gvkey 200) and 7 (gvkey 100) have
        only a June row, so no US-rule signal: 5 falls back to the ex-US rule, as
        its firm's report under that rule is from Compustat Global; 7 has none.
        Canadian listings 3 and 6 take the ex-US rule."""
        dec18, mar19, dec19 = date(2018, 12, 31), date(2019, 3, 31), date(2019, 12, 31)
        us_non_crsp = [
            (2, "100", (dec18, dec19, _JUN)),
            (4, "200", (dec18, dec19, _JUN)),
            (5, "200", (_JUN,)),
            (7, "100", (_JUN,)),
        ]
        _write_issuance_inputs(
            test_paths,
            reports=[(g, d, 2.0, ns) for g in ("100", "200")
                     for d, ns in ((dec18, 0.1), (mar19, 0.3), (dec19, 0.5))],
            msf=[(1, "100", d) for d in (dec18, dec19)],
            prelim=[{"id": i, "gvkey": g, "eom": m, "excntry": US_EXCNTRY, "source_crsp": 0}
                    for i, g, months in us_non_crsp for m in months]
            + [{"id": i, "gvkey": g, "eom": _JUN, "excntry": "CAN", "source_crsp": 0}
               for i, g in ((3, "100"), (6, "200"))],
            announcements=[(g, dec19, date(2020, 8, 3)) for g in ("100", "200")],
            global_gvkeys=("200",),
        )  # fmt: skip

        out = compute_dhs_issuance_characteristics(test_paths).sort("id")

        late, known = pytest.approx(math.log1p(0.5)), pytest.approx(math.log1p(0.3))
        assert out.select("id", "ns").rows() == [
            (1, late), (2, late), (3, known), (4, late), (5, known), (6, known)
        ]  # fmt: skip
        assert out["formation_eom"].unique().to_list() == [_JUN]


class TestComputeDhsPeadSignal:
    def test_the_abr_of_month_t_is_held_in_month_t_plus_one(self, test_paths):
        """abr of January 2020 is held in February (a leap-year month-end); of June
        in July."""
        pl.DataFrame(
            {"id": [1, 1], "eom": [date(2020, 1, 31), _JUN], "abr": [0.1, 0.2]}
        ).write_parquet(test_paths.interim_dir / "announcement_return.parquet")

        out = compute_dhs_pead_signal(test_paths)

        assert out.rows() == [
            (1, date(2020, 2, 29), 0.1),
            (1, _JUL, 0.2),
        ]


class TestAssignDhsFinPortfolios:
    """assign_dhs_fin_portfolios: the June NS x IR sort, held July to June."""

    _MEDIAN = _size_medians([(US_EXCNTRY, _JUN, 10.0)])

    def _held(self, ids: list[int], months=(_JUN, _JUL, _AUG), **kw) -> pl.DataFrame:
        return _panel([{"id": i, "date": m, **kw} for i in ids for m in months])

    def test_ns_breakpoints_split_negatives_and_positives(self):
        """Negative NS split at their median, positive NS at their 70th percentile;
        held July and August 2020 (formed June 2020), not June."""
        ns = {1: -0.4, 2: -0.3, 3: -0.2, 4: -0.1, 5: 0.1, 6: 0.2, 7: 0.3, 8: 0.4, 9: 0.5}
        out = assign_dhs_fin_portfolios(
            self._held(list(ns)),
            _issuance([(i, _JUN, v, None) for i, v in ns.items()]),
            self._MEDIAN,
            min_stocks_bp=3,
        )

        jul = _ports(out, "fin_port", _JUL)
        assert jul[1] == "SL" and jul[4] == "SM"
        assert jul[5] == "SM" and jul[9] == "SH"
        assert _ports(out, "fin_port", _AUG) == jul
        assert _ports(out, "fin_port", _JUN) == {}

    def test_ir_quintile_extremes_and_overlap(self):
        """IR L at or below its 20th and H above its 80th percentile. H with H, or H
        with a missing class, is H; H with L is M."""
        ir = {i: i / 10 for i in range(1, 11)}
        ns = {1: None, 10: None, 9: 0.5}
        rows = [(i, _JUN, ns.get(i), v) for i, v in ir.items()]
        rows += [(11, _JUN, 0.4, None), (12, _JUN, 0.3, None), (13, _JUN, 0.1, None)]
        rows += [(14, _JUN, -0.5, None), (15, _JUN, -0.4, None), (16, _JUN, -0.1, None)]
        out = assign_dhs_fin_portfolios(
            self._held(list(range(1, 17))), _issuance(rows), self._MEDIAN, min_stocks_bp=3
        )

        jul = _ports(out, "fin_port", _JUL)
        assert jul[1] == "SL"  # IR L, no NS
        assert jul[10] == "SH"  # IR H, no NS
        assert jul[5] == "SM"
        assert jul[9] == "SH"  # IR H and NS H

    def test_june_size_and_missing_june_me(self):
        """Size by the June ME against the June median: 1 is big; 2 has no June row,
        so no June ME, and is not sorted."""
        panel = pl.concat([self._held([1], me=20.0), self._held([2], months=(_JUL,))])
        out = assign_dhs_fin_portfolios(
            panel, _issuance([(1, _JUN, None, 0.1), (2, _JUN, None, 0.2)]), self._MEDIAN,
            min_stocks_bp=1,
        )  # fmt: skip

        assert _ports(out, "fin_port", _JUL) == {1: "BL"}

    def test_breakpoints_use_the_june_pool(self):
        """Stocks 4-6 are in the pool in July but not in June: they don't set the
        IR breakpoints, which come from 1-3 alone, but are sorted on them."""
        panel = pl.concat(
            [
                self._held([1, 2, 3]),
                _panel([{"id": i, "date": _JUN, "bp_pool": False} for i in (4, 5, 6)]),
                self._held([4, 5, 6], months=(_JUL, _AUG)),
            ]
        )
        ir = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.05, 5: 0.25, 6: 0.9}
        out = assign_dhs_fin_portfolios(
            panel, _issuance([(i, _JUN, None, v) for i, v in ir.items()]), self._MEDIAN,
            min_stocks_bp=3,
        )  # fmt: skip

        jul = _ports(out, "fin_port", _JUL)
        assert jul == {1: "SL", 2: "SM", 3: "SM", 4: "SL", 5: "SM", 6: "SH"}

    def test_a_june_pool_stock_without_a_july_return_sets_breakpoints(self):
        """Stock 3 is in the June pool and delists at the end of June: with 1 and 2
        it makes the 3 stocks the breakpoints need."""
        panel = pl.concat([self._held([1, 2]), self._held([3], months=(_JUN,))])
        out = assign_dhs_fin_portfolios(
            panel, _issuance([(i, _JUN, None, i / 10) for i in (1, 2, 3)]), self._MEDIAN,
            min_stocks_bp=3,
        )  # fmt: skip

        assert sorted(_ports(out, "fin_port", _JUL)) == [1, 2]

    def test_a_stale_june_price_leaves_the_sort(self):
        """Stock 4's June row has no ME (a stale price): it neither sets the IR
        breakpoints, which come from 1-3, nor is sorted that year."""
        panel = pl.concat(
            [
                self._held([1, 2, 3]),
                self._held([4]).with_columns(
                    me=pl.when(pl.col("date") == _JUN).then(None).otherwise(pl.col("me"))
                ),
            ]
        )
        ir = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.9}
        out = assign_dhs_fin_portfolios(
            panel, _issuance([(i, _JUN, None, v) for i, v in ir.items()]), self._MEDIAN,
            min_stocks_bp=3,
        )  # fmt: skip

        assert _ports(out, "fin_port", _JUL) == {1: "SL", 2: "SM", 3: "SM"}

    def test_financial_screen_at_formation(self):
        """Stock 1 was financial in June: not sorted for the year. Stock 2 becomes
        financial in July, after formation: sorted in July and August."""
        panel = pl.concat(
            [
                self._held([1], months=(_JUL, _AUG), fin_june=True),
                self._held([2], months=(_JUN, _AUG)),
                _panel([{"id": 2, "date": _JUL, "is_fin": True}]),
            ]
        )
        out = assign_dhs_fin_portfolios(
            panel, _issuance([(1, _JUN, None, 0.1), (2, _JUN, None, 0.2)]), self._MEDIAN,
            min_stocks_bp=1,
        )  # fmt: skip

        assert sorted(out.select("id", "date").rows()) == [(2, _JUL), (2, _AUG)]

    def test_below_min_stocks_bp_no_class(self):
        out = assign_dhs_fin_portfolios(
            self._held([1, 2]),
            _issuance([(1, _JUN, -0.1, None), (2, _JUN, 0.1, None)]),
            self._MEDIAN,
            min_stocks_bp=3,
        )

        assert out.is_empty()


class TestAssignDhsPeadPortfolios:
    """assign_dhs_pead_portfolios: the monthly sort on the announcement return."""

    def test_breakpoints_and_previous_month_size(self):
        """abr L at or below its 20th and H above its 80th percentile; size against
        June's median in July. Stock 11 has no June ME and 12 was financial in June;
        13 becomes financial in July, after formation, and is sorted."""
        abr = {i: i / 100 for i in range(1, 11)} | {11: 0.5, 12: 0.5, 13: 0.5}
        panel = _panel(
            [{"id": i, "date": _JUN, "me": 20.0 if i == 10 else 5.0} for i in range(1, 11)]
            + [{"id": i, "date": _JUL, "me_lag1": 20.0 if i == 10 else 5.0} for i in range(1, 11)]
            + [
                {"id": 11, "date": _JUL, "me_lag1": None},
                {"id": 12, "date": _JUN, "is_fin": True},
                {"id": 12, "date": _JUL, "fin_lag1": True},
                {"id": 13, "date": _JUN},
                {"id": 13, "date": _JUL, "is_fin": True},
            ]
        )
        out = assign_dhs_pead_portfolios(
            panel,
            pl.DataFrame({"id": list(abr), "date": [_JUL] * len(abr), "abr": list(abr.values())}),
            _size_medians([(US_EXCNTRY, _JUN, 10.0)]),
            min_stocks_bp=3,
        )

        jul = _ports(out, "pead_port", _JUL)
        assert jul[1] == "SL" and jul[5] == "SM" and jul[10] == "BH"
        assert 11 not in jul and 12 not in jul and jul[13] == "SH"

    def test_breakpoints_use_last_months_pool(self):
        """Stock 4 is in the pool in July but not in June: it doesn't set July's
        breakpoints (from 1-3), but is sorted on them."""
        panel = _panel(
            [{"id": i, "date": d} for i in (1, 2, 3, 4) for d in (_JUN, _JUL)]
        ).with_columns(bp_pool=(pl.col("id") != 4) | (pl.col("date") == _JUL))
        out = assign_dhs_pead_portfolios(
            panel,
            pl.DataFrame({"id": [1, 2, 3, 4], "date": [_JUL] * 4, "abr": [0.1, 0.2, 0.3, 0.9]}),
            _size_medians([(US_EXCNTRY, _JUN, 10.0)]),
            min_stocks_bp=3,
        )

        assert _ports(out, "pead_port", _JUL) == {1: "SL", 2: "SM", 3: "SM", 4: "SH"}

    def test_a_pool_stock_without_a_return_in_the_holding_month_sets_breakpoints(self):
        """Stock 3 is in June's pool with an abr and delists at the end of June: with
        1 and 2 it makes the 3 stocks July's breakpoints need."""
        panel = _panel(
            [{"id": i, "date": d} for i in (1, 2) for d in (_JUN, _JUL)] + [{"id": 3, "date": _JUN}]
        )
        out = assign_dhs_pead_portfolios(
            panel,
            pl.DataFrame({"id": [1, 2, 3], "date": [_JUL] * 3, "abr": [0.1, 0.2, 0.3]}),
            _size_medians([(US_EXCNTRY, _JUN, 10.0)]),
            min_stocks_bp=3,
        )

        assert sorted(_ports(out, "pead_port", _JUL)) == [1, 2]

    def test_a_stale_price_does_not_set_breakpoints(self):
        """Stock 4's June row has no ME (a stale price): it doesn't set July's
        breakpoints (from 1-3) and, without July's weight, isn't sorted."""
        panel = _panel(
            [{"id": i, "date": d} for i in (1, 2, 3) for d in (_JUN, _JUL)]
            + [{"id": 4, "date": _JUN, "me": None}, {"id": 4, "date": _JUL, "me_lag1": None}]
        )
        out = assign_dhs_pead_portfolios(
            panel,
            pl.DataFrame({"id": [1, 2, 3, 4], "date": [_JUL] * 4, "abr": [0.1, 0.2, 0.3, 0.9]}),
            _size_medians([(US_EXCNTRY, _JUN, 10.0)]),
            min_stocks_bp=3,
        )

        assert _ports(out, "pead_port", _JUL) == {1: "SL", 2: "SM", 3: "SM"}

    def test_no_previous_median_no_sort(self):
        panel = _panel([{"id": i, "date": d} for i in range(1, 4) for d in (_JUN, _JUL)])
        out = assign_dhs_pead_portfolios(
            panel,
            pl.DataFrame({"id": [1, 2, 3], "date": [_JUL] * 3, "abr": [0.1, 0.2, 0.3]}),
            _size_medians([(US_EXCNTRY, _JUL, 10.0)]),
            min_stocks_bp=3,
        )

        assert out.is_empty()


def test_return_not_held_without_sample_at_start():
    """build_dhs_return_data: a month whose stock was out of the sample at the
    previous month end has no weight; the row stays."""
    panel = _panel([{"id": 1, "date": _JUL}, {"id": 2, "date": _JUL}]).with_columns(
        in_sample_at_start=pl.Series([True, False])
    )
    ports = pl.DataFrame({"id": [1, 2], "date": [_JUL, _JUL], "fin_port": ["SL", "SL"]})
    out = build_dhs_return_data(panel, ports, ports.rename({"fin_port": "pead_port"}))
    assert dict(out.select("id", "w").iter_rows()) == {1: 5.0, 2: None}


class TestComputeDhsFactorReturns:
    """compute_dhs_factor_returns: value-weighted portfolios and the two spreads."""

    def test_fin_and_pead_spreads(self):
        """Each portfolio holds one stock with return r: FIN = (SL+BL)/2 -
        (SH+BH)/2, PEAD = (SH+BH)/2 - (SL+BL)/2."""
        r = {"SL": 0.01, "SM": 0.02, "SH": 0.03, "BL": 0.04, "BM": 0.05, "BH": 0.06}
        held = pl.DataFrame(
            {
                "excntry": [US_EXCNTRY] * 6,
                "id": list(range(6)),
                "date": [_JUL] * 6,
                "ret": list(r.values()),
                "w": [1.0] * 6,
                "fin_port": list(r),
                "pead_port": list(r),
            }
        )

        out = compute_dhs_factor_returns(held, min_stocks_pf=1)

        assert out["fin_dhs"].item() == pytest.approx((0.01 + 0.04) / 2 - (0.03 + 0.06) / 2)
        assert out["pead_dhs"].item() == pytest.approx((0.03 + 0.06) / 2 - (0.01 + 0.04) / 2)

    def test_thin_portfolio_nulls_the_factor(self):
        held = pl.DataFrame(
            {
                "excntry": [US_EXCNTRY] * 6,
                "id": list(range(6)),
                "date": [_JUL] * 6,
                "ret": [0.01] * 6,
                "w": [1.0] * 6,
                "fin_port": ["SL", "SM", "SH", "BL", "BM", "BH"],
                "pead_port": [None] * 6,
            },
            schema_overrides={"pead_port": pl.Utf8},
        )

        out = compute_dhs_factor_returns(held, min_stocks_pf=2)

        assert out["fin_dhs"].to_list() == [None]
