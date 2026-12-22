"""Unit tests for compute_announcement_returns, the earnings announcement return (abr)."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from jkp.data.aux_functions import build_announcement_dates, compute_announcement_returns

# security -> (country, gvkey)
SECURITIES = {
    1: ("USA", "001"),
    2: ("GBR", "002"),
    3: ("USA", "003"),
    4: ("USA", "004"),
    5: ("USA", "005"),
    6: ("KOR", "006"),
    7: ("ISR", "007"),
    8: ("USA", "008"),
    9: ("USA", "009"),
}
# US securities without CRSP data; gvkey 008 files in Compustat Global
NON_CRSP_US = (8, 9)
GLOBAL_GVKEY = "008"
MKT = 0.001


def _weekdays(lo: date, hi: date, weekdays: tuple[int, ...] = (0, 1, 2, 3, 4)) -> list[date]:
    """Days from lo to hi on the given days of the week (0: Monday, 6: Sunday)."""
    days = (lo + timedelta(n) for n in range((hi - lo).days + 1))
    return [d for d in days if d.weekday() in weekdays]


def _write_inputs(test_paths, announcements: list[tuple]) -> None:
    """world_msf from July 2018 to 2020, daily returns of day-of-month / 1000 in 2019, a market
    return of MKT on every day, and announcement_dates rows (source, gvkey, datadate,
    rdq, periodicity). Security 3 has one return in its February window and security
    4's are mostly more than 5 days after the previous return. KOR (security 6) also
    trades on Saturdays; ISR (security 7) trades Sunday to Thursday; GBR has one
    Saturday session, 2019-01-05. Securities 8 and 9 are US securities without CRSP
    data; gvkey 008 has a Compustat Global report for the 2018-12-31 quarter."""
    eoms = pl.date_range(date(2018, 7, 1), date(2020, 12, 1), "1mo", eager=True).dt.month_end()
    pl.DataFrame(
        [
            {"id": i, "eom": e, "excntry": c, "gvkey": g,
             "source_crsp": int(c == "USA" and i not in NON_CRSP_US)}
            for i, (c, g) in SECURITIES.items()
            for e in eoms
        ]
    ).write_parquet(test_paths.interim_dir / "world_msf.parquet")  # fmt: skip
    for f, rows in (
        ("acc_std_qtr", [(GLOBAL_GVKEY, date(2018, 12, 31), "GLOBAL")]),
        ("acc_std_ann", []),
    ):
        pl.DataFrame(
            rows, schema={"gvkey": pl.Utf8, "datadate": pl.Date, "source": pl.Utf8}, orient="row"
        ).write_parquet(test_paths.interim_dir / f"{f}.parquet")  # fmt: skip
    days = _weekdays(date(2019, 1, 1), date(2019, 12, 31))
    trading_days = {
        "KOR": _weekdays(date(2019, 1, 1), date(2019, 12, 31), (0, 1, 2, 3, 4, 5)),
        "ISR": _weekdays(date(2019, 1, 1), date(2019, 12, 31), (6, 0, 1, 2, 3)),
        "GBR": sorted([*days, date(2019, 1, 5)]),
    }
    rows = [
        {"id": i, "excntry": c, "date": d, "ret": d.day / 1000, "ret_lag_dif": 1}
        for i, (c, _) in SECURITIES.items()
        for d in trading_days.get(c, days)
        if i != 3 or not (date(2019, 2, 11) <= d <= date(2019, 2, 14)) or d.day == 13
    ]
    for r in rows:
        if r["id"] == 4 and r["date"] in (date(2019, 2, 11), date(2019, 2, 12), date(2019, 2, 14)):
            r["ret_lag_dif"] = 7
    pl.DataFrame(rows).write_parquet(test_paths.interim_dir / "world_dsf.parquet")
    pl.DataFrame(
        [{"excntry": "USA", "date": d, "mkt_vw": MKT} for d in days]
        + [{"excntry": c, "date": d, "mkt_vw": MKT} for c, ds in trading_days.items() for d in ds]
    ).write_parquet(test_paths.interim_dir / "market_returns_daily.parquet")
    pl.DataFrame(
        announcements,
        schema={
            "source": pl.Utf8,
            "gvkey": pl.Utf8,
            "datadate": pl.Date,
            "rdq": pl.Date,
            "periodicity": pl.Utf8,
        },
        orient="row",
    ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")


def _month_ends(y0: int, m0: int, y1: int, m1: int) -> list[date]:
    """Month ends from (y0, m0) to (y1, m1)."""
    return list(pl.date_range(date(y0, m0, 1), date(y1, m1, 1), "1mo", eager=True).dt.month_end())


def _abr(test_paths, i: int) -> dict[date, float]:
    out = pl.read_parquet(test_paths.interim_dir / "announcement_return.parquet")
    assert out.columns == ["id", "eom", "abr"]
    return dict(out.filter(pl.col("id") == i).select("eom", "abr").iter_rows())


class TestAnnouncementReturn:
    def test_us_abr_is_held_up_to_six_months_after_the_quarter_end(self, test_paths):
        """A Wednesday 2019-02-13 announcement of the 2018-12-31 quarter: abr is ret - mkt
        summed over Monday to Thursday, stored from February to May 2019, the signal
        held from March to June, the last month at most 6 months after the quarter end. The next announcement,
        Friday 2019-05-31, has a window that ends in June, so it gives no abr.
        IBES dates of a US security are not used."""
        _write_inputs(
            test_paths,
            [
                ("comp_na", "001", date(2018, 12, 31), date(2019, 2, 13), "Q"),
                ("comp_na", "001", date(2019, 3, 31), date(2019, 5, 31), "Q"),
                ("ibes", "001", date(2018, 12, 31), date(2019, 1, 23), "QTR"),
            ],
        )
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 1)
        expected = (11 + 12 + 13 + 14) / 1000 - 4 * MKT
        assert sorted(abr) == [
            date(2019, 2, 28),
            date(2019, 3, 31),
            date(2019, 4, 30),
            date(2019, 5, 31),
        ]
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())

    def test_an_announcement_in_the_holding_month_does_not_keep_the_stock(self, test_paths):
        """The 2018-09-30 quarter is announced late, on Wednesday 2019-01-16; its abr is
        stored in January and February, held in February and March (5 and 6 months
        after the quarter end). March has none: April is 7 months after it, and the
        next quarter, announced on 2019-04-17, was not known at the end of March.
        April stores April's abr."""
        _write_inputs(
            test_paths,
            [
                ("comp_na", "005", date(2018, 9, 30), date(2019, 1, 16), "Q"),
                ("comp_na", "005", date(2019, 3, 31), date(2019, 4, 17), "Q"),
            ],
        )
        compute_announcement_returns(test_paths)
        january = (14 + 15 + 16 + 17) / 1000 - 4 * MKT
        april = (15 + 16 + 17 + 18) / 1000 - 4 * MKT
        abr = _abr(test_paths, 5)
        assert sorted(abr)[:3] == [date(2019, 1, 31), date(2019, 2, 28), date(2019, 4, 30)]
        assert abr[date(2019, 2, 28)] == pytest.approx(january, abs=1e-12)
        assert abr[date(2019, 4, 30)] == pytest.approx(april, abs=1e-12)

    def test_the_latest_fiscal_period_of_a_month_carries_forward(self, test_paths):
        """The 2018-09-30 quarter, announced 2019-01-16, is stored in January and
        February; March and April have none (April and May are more than 6 months
        after it). In May the firm announces the 2018-12-31 quarter on 2019-05-08 and
        the 2019-03-31 quarter on 2019-05-22: May stores the latest fiscal period's,
        the May 22 return."""
        _write_inputs(
            test_paths,
            [
                ("comp_na", "001", date(2018, 9, 30), date(2019, 1, 16), "Q"),
                ("comp_na", "001", date(2019, 3, 31), date(2019, 5, 22), "Q"),
                ("comp_na", "001", date(2018, 12, 31), date(2019, 5, 8), "Q"),
            ],
        )
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 1)
        assert date(2019, 3, 31) not in abr
        assert date(2019, 4, 30) not in abr
        may_22 = (20 + 21 + 22 + 23) / 1000 - 4 * MKT
        assert abr[date(2019, 5, 31)] == pytest.approx(may_22, abs=1e-12)

    def test_sunday_to_thursday_week(self, test_paths):
        """ISR trades Sunday to Thursday: a Thursday 2019-02-14 announcement's window is
        Tuesday, Wednesday, Thursday and Sunday; the idle Friday is not a day."""
        _write_inputs(test_paths, [("ibes", "007", date(2018, 12, 31), date(2019, 2, 14), "QTR")])
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 7)
        expected = (12 + 13 + 14 + 17) / 1000 - 4 * MKT
        assert abr[date(2019, 2, 28)] == pytest.approx(expected, abs=1e-12)

    def test_a_one_off_saturday_session_adds_only_itself(self, test_paths):
        """GBR traded on Saturday 2019-01-05 only: a Friday 2019-03-15 announcement's
        window is Wednesday to Friday and Monday."""
        _write_inputs(test_paths, [("ibes", "002", date(2018, 12, 31), date(2019, 3, 15), "QTR")])
        compute_announcement_returns(test_paths)
        expected = (13 + 14 + 15 + 18) / 1000 - 4 * MKT
        assert _abr(test_paths, 2)[date(2019, 3, 31)] == pytest.approx(expected, abs=1e-12)

    def test_saturday_trading_counts_in_the_window(self, test_paths):
        """KOR trades on Saturdays: a Friday 2019-02-15 announcement's window is
        Wednesday to Saturday."""
        _write_inputs(test_paths, [("ibes", "006", date(2018, 12, 31), date(2019, 2, 15), "QTR")])
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 6)
        expected = (13 + 14 + 15 + 16) / 1000 - 4 * MKT
        assert abr[date(2019, 2, 28)] == pytest.approx(expected, abs=1e-12)

    def test_row_semiannual_abr_lasts_nine_months(self, test_paths):
        """GBR, IBES: the half-year to 2019-06-30 is announced on Wednesday 2019-08-14
        (SAN) and again on 2019-09-18 (ANN); the earliest is kept, so abr is stored
        from August 2019 to February 2020, held to March 2020, nine months after the
        period end."""
        _write_inputs(
            test_paths,
            [
                ("ibes", "002", date(2019, 6, 30), date(2019, 8, 14), "SAN"),
                ("ibes", "002", date(2019, 6, 30), date(2019, 9, 18), "ANN"),
            ],
        )
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 2)
        assert min(abr) == date(2019, 8, 31)
        assert max(abr) == date(2020, 2, 29)
        expected = (12 + 13 + 14 + 15) / 1000 - 4 * MKT
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())

    @pytest.mark.parametrize(
        "rows",
        [
            # Compustat's rp SA is semiannual, as IBES's SAN
            [("comp_na", "002", date(2019, 6, 30), date(2019, 8, 14), "SA")],
            # a same-day tie of the sources keeps the longer age limit
            [
                ("comp_na", "002", date(2019, 6, 30), date(2019, 8, 14), "Q"),
                ("ibes", "002", date(2019, 6, 30), date(2019, 8, 14), "SAN"),
            ],
        ],
    )
    def test_compustat_semiannual_and_same_day_ties_last_nine_months(self, test_paths, rows):
        """GBR's half-year to 2019-06-30, announced 2019-08-14: abr from August 2019 to
        February 2020, as in the IBES-only case above."""
        _write_inputs(test_paths, rows)
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 2)
        assert (min(abr), max(abr)) == (date(2019, 8, 31), date(2020, 2, 29))

    def test_a_date_over_twelve_months_after_the_period_end_is_no_date(self, test_paths):
        """Annual IBES reports: GBR's year to 2018-03-31 announced 13 months later
        (Wednesday 2019-04-17) counts as undated, so it gives no abr; KOR's year to
        2018-06-30 announced 12 months later (Wednesday 2019-06-12) gives abr, stored
        from June to August 2019, held up to 15 months after the period end."""
        _write_inputs(
            test_paths,
            [
                ("ibes", "002", date(2018, 3, 31), date(2019, 4, 17), "ANN"),
                ("ibes", "006", date(2018, 6, 30), date(2019, 6, 12), "ANN"),
            ],
        )
        compute_announcement_returns(test_paths)
        assert _abr(test_paths, 2) == {}
        abr = _abr(test_paths, 6)
        assert sorted(abr) == [date(2019, 6, 30), date(2019, 7, 31), date(2019, 8, 31)]
        expected = (10 + 11 + 12 + 13) / 1000 - 4 * MKT
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())

    def test_a_later_announcement_of_an_earlier_period_does_not_replace_it(self, test_paths):
        """GBR announces its half-year to 2019-06-30 on Wednesday 2019-08-14 and then,
        on Wednesday 2019-10-16, its year to 2018-12-31. October keeps the half-year's
        abr, held up to 9 months after its period end (stored to February 2020)."""
        _write_inputs(
            test_paths,
            [
                ("ibes", "002", date(2019, 6, 30), date(2019, 8, 14), "SAN"),
                ("ibes", "002", date(2018, 12, 31), date(2019, 10, 16), "ANN"),
            ],
        )
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 2)
        assert sorted(abr) == _month_ends(2019, 8, 2020, 2)
        august = (12 + 13 + 14 + 15) / 1000 - 4 * MKT
        assert all(v == pytest.approx(august, abs=1e-12) for v in abr.values())

    def test_a_date_in_the_month_of_the_period_end_is_no_date(self, test_paths):
        """A Compustat date of 2019-03-20 for the quarter to 2019-03-31 comes before the
        quarter ends, so it gives no abr, as in the authors' code."""
        _write_inputs(test_paths, [("comp_na", "005", date(2019, 3, 31), date(2019, 3, 20), "Q")])
        compute_announcement_returns(test_paths)
        assert _abr(test_paths, 5) == {}

    def test_too_few_window_returns_give_no_abr(self, test_paths):
        """Security 3 has one return in its window; security 4 has four, but three of
        them come more than 5 days after the previous return."""
        _write_inputs(
            test_paths,
            [("comp_na", g, date(2018, 12, 31), date(2019, 2, 13), "Q") for g in ("003", "004")],
        )
        compute_announcement_returns(test_paths)
        assert _abr(test_paths, 3) == {}
        assert _abr(test_paths, 4) == {}

    def test_us_non_crsp_security_of_a_global_filer_falls_back_to_ibes(self, test_paths):
        """Securities 8 and 9, US without CRSP data, have no Compustat date, so no
        US-rule abr. Gvkey 008's 2018-12-31 quarter is a Compustat Global report:
        security 8 takes the abr of its IBES date, Wednesday 2019-02-13. Gvkey 009
        has no Global report: security 9 has none. Security 1, a CRSP security of
        a North America filer, keeps its Compustat date over its IBES one."""
        _write_inputs(
            test_paths,
            [
                ("ibes", g, date(2018, 12, 31), date(2019, 2, 13), "QTR")
                for g in ("001", "008", "009")
            ]
            + [("comp_na", "001", date(2018, 12, 31), date(2019, 2, 6), "Q")],
        )
        compute_announcement_returns(test_paths)
        expected = (11 + 12 + 13 + 14) / 1000 - 4 * MKT
        abr = _abr(test_paths, 8)
        assert sorted(abr) == _month_ends(2019, 2, 2019, 5)
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())
        assert _abr(test_paths, 9) == {}
        assert _abr(test_paths, 1)[date(2019, 2, 28)] == pytest.approx(
            (4 + 5 + 6 + 7) / 1000 - 4 * MKT, abs=1e-12
        )

    def test_outside_the_us_the_earliest_of_compustat_and_ibes(self, test_paths):
        """Outside the US a period's date is the earliest of IBES and Compustat North
        America (which covers Canada), as for the HXZ Roe. GBR's gvkey 002: the
        2018-12-31 quarter has Compustat Wednesday 2019-02-06 before IBES 2019-02-13,
        the 2019-03-31 quarter IBES Wednesday 2019-05-08 before Compustat 2019-05-15."""
        _write_inputs(
            test_paths,
            [
                ("ibes", "002", date(2018, 12, 31), date(2019, 2, 13), "QTR"),
                ("comp_na", "002", date(2018, 12, 31), date(2019, 2, 6), "Q"),
                ("ibes", "002", date(2019, 3, 31), date(2019, 5, 8), "QTR"),
                ("comp_na", "002", date(2019, 3, 31), date(2019, 5, 15), "Q"),
            ],
        )
        compute_announcement_returns(test_paths)
        abr = _abr(test_paths, 2)
        assert abr[date(2019, 2, 28)] == pytest.approx((4 + 5 + 6 + 7) / 1000 - 4 * MKT, abs=1e-12)
        assert abr[date(2019, 5, 31)] == pytest.approx((6 + 7 + 8 + 9) / 1000 - 4 * MKT, abs=1e-12)


class TestAnnouncementDates:
    def test_a_tied_ticker_takes_the_gvkey_trading_in_the_announcement_month(self, test_paths):
        """IBES ticker T1 links by CUSIP to gvkeys 001 and 002 equally often (a
        successor company kept the ticker). 002 trades in 2010 and 001 from 2011: a
        2010 announcement takes 002, a 2011 one 001, and a 2015 one, when neither
        trades, the lowest gvkey."""
        raw = test_paths.raw_tables_dir
        pl.DataFrame(
            schema={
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
        ).write_parquet(raw / "comp_fundq.parquet")
        announced = [date(2010, 5, 10), date(2011, 5, 10), date(2015, 5, 10)]
        pl.DataFrame(
            {
                "ticker": "T1",
                "cusip": "12345678",
                "usfirm": 0,
                "pdicity": "QTR",
                "anndats": announced,
                "pends": [date(y, 3, 31) for y in (2010, 2011, 2015)],
            }
        ).write_parquet(raw / "ibes_actu_epsint.parquet")
        pl.DataFrame(
            {"gvkey": ["001", "002"], "ibtic": None, "sedol": None, "cusip": "123456789"},
            schema={"gvkey": pl.Utf8, "ibtic": pl.Utf8, "sedol": pl.Utf8, "cusip": pl.Utf8},
        ).write_parquet(raw / "comp_g_security.parquet")
        pl.DataFrame(
            schema={"gvkey": pl.Utf8, "ibtic": pl.Utf8, "sedol": pl.Utf8, "cusip": pl.Utf8}
        ).write_parquet(raw / "comp_security.parquet")
        pl.DataFrame(
            {
                "gvkey": ["002"] * 12 + ["001"] * 12,
                "eom": [date(2010, m, 1) for m in range(1, 13)]
                + [date(2011, m, 1) for m in range(1, 13)],
            }
        ).with_columns(pl.col("eom").dt.month_end()).write_parquet(
            test_paths.interim_dir / "world_msf.parquet"
        )

        build_announcement_dates(test_paths)

        out = pl.read_parquet(test_paths.interim_dir / "announcement_dates.parquet")
        assert sorted(out.select("rdq", "gvkey").rows()) == list(
            zip(announced, ["002", "001", "001"], strict=True)
        )
