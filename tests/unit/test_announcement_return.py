"""Unit tests for announcement_return, the earnings announcement return (abr)."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from jkp.data.aux_functions import announcement_return

# security -> (country, gvkey)
SECURITIES = {
    1: ("USA", "001"),
    2: ("GBR", "002"),
    3: ("USA", "003"),
    4: ("USA", "004"),
    5: ("USA", "005"),
}
MKT = 0.001


def _weekdays(lo: date, hi: date) -> list[date]:
    days = (lo + timedelta(n) for n in range((hi - lo).days + 1))
    return [d for d in days if d.weekday() < 5]


def _write_inputs(test_paths, announcements: list[tuple]) -> None:
    """world_msf from July 2018 to 2020, daily returns of day-of-month / 1000 in 2019, a market
    return of MKT on every day, and announcement_dates rows (source, gvkey, datadate,
    rdq, periodicity). Security 3 has one return in its February window and security
    4's are mostly more than 5 days after the previous return."""
    eoms = pl.date_range(date(2018, 7, 1), date(2020, 12, 1), "1mo", eager=True).dt.month_end()
    pl.DataFrame(
        [
            {"id": i, "eom": e, "excntry": c, "gvkey": g}
            for i, (c, g) in SECURITIES.items()
            for e in eoms
        ]
    ).write_parquet(test_paths.interim_dir / "world_msf.parquet")
    days = _weekdays(date(2019, 1, 1), date(2019, 12, 31))
    rows = [
        {"id": i, "excntry": c, "date": d, "ret": d.day / 1000, "ret_lag_dif": 1}
        for i, (c, _) in SECURITIES.items()
        for d in days
        if i != 3 or not (date(2019, 2, 11) <= d <= date(2019, 2, 14)) or d.day == 13
    ]
    for r in rows:
        if r["id"] == 4 and r["date"] in (date(2019, 2, 11), date(2019, 2, 12), date(2019, 2, 14)):
            r["ret_lag_dif"] = 7
    pl.DataFrame(rows).write_parquet(test_paths.interim_dir / "world_dsf.parquet")
    pl.DataFrame(
        [{"excntry": c, "date": d, "mkt_vw": MKT} for c in ("USA", "GBR") for d in days]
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


def _abr(test_paths, i: int) -> dict[date, float]:
    out = pl.read_parquet(test_paths.interim_dir / "announcement_return.parquet")
    assert out.columns == ["id", "eom", "abr"]
    return dict(out.filter(pl.col("id") == i).select("eom", "abr").iter_rows())


class TestAnnouncementReturn:
    def test_us_abr_is_held_up_to_six_months_after_the_quarter_end(self, test_paths):
        """A Wednesday 2019-02-13 announcement of the 2018-12-31 quarter: abr is ret - mkt
        summed over Monday to Thursday, and is the signal from March to June 2019, the
        last month at most 6 months after the quarter end. The next announcement,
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
        announcement_return(test_paths)
        abr = _abr(test_paths, 1)
        expected = (11 + 12 + 13 + 14) / 1000 - 4 * MKT
        assert sorted(abr) == [
            date(2019, 3, 31),
            date(2019, 4, 30),
            date(2019, 5, 31),
            date(2019, 6, 30),
        ]
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())

    def test_an_announcement_in_the_month_resets_the_age(self, test_paths):
        """The 2018-09-30 quarter is announced late, on Wednesday 2019-01-16; its abr is
        the signal in February and March (5 and 6 months after the quarter end). April
        would be 7 months, but the next quarter is announced on 2019-04-17, so April is
        measured from 2019-03-31 and keeps January's abr; May takes April's. Without the
        April announcement (security 1, same January announcement) April has none."""
        late = ("comp_na", "005", date(2018, 9, 30), date(2019, 1, 16), "Q")
        _write_inputs(
            test_paths,
            [
                late,
                ("comp_na", "005", date(2019, 3, 31), date(2019, 4, 17), "Q"),
                ("comp_na", "001", date(2018, 9, 30), date(2019, 1, 16), "Q"),
            ],
        )
        announcement_return(test_paths)
        january = (14 + 15 + 16 + 17) / 1000 - 4 * MKT
        april = (15 + 16 + 17 + 18) / 1000 - 4 * MKT
        abr = _abr(test_paths, 5)
        assert sorted(abr)[:4] == [
            date(2019, 2, 28),
            date(2019, 3, 31),
            date(2019, 4, 30),
            date(2019, 5, 31),
        ]
        assert abr[date(2019, 4, 30)] == pytest.approx(january, abs=1e-12)
        assert abr[date(2019, 5, 31)] == pytest.approx(april, abs=1e-12)
        assert sorted(_abr(test_paths, 1)) == [date(2019, 2, 28), date(2019, 3, 31)]

    def test_two_announcements_after_a_dropped_month_give_no_signal(self, test_paths):
        """The 2018-09-30 quarter, announced 2019-01-16, is the signal in February and
        March; April is 7 months after it and drops. In May the firm announces the
        2018-12-31 quarter on 2019-05-08 and the 2019-03-31 quarter on 2019-05-22. May
        has no signal (the authors' code would hold the May 22 return in May); June
        takes the May 8 announcement's, 6 months after its quarter end."""
        _write_inputs(
            test_paths,
            [
                ("comp_na", "001", date(2018, 9, 30), date(2019, 1, 16), "Q"),
                ("comp_na", "001", date(2018, 12, 31), date(2019, 5, 8), "Q"),
                ("comp_na", "001", date(2019, 3, 31), date(2019, 5, 22), "Q"),
            ],
        )
        announcement_return(test_paths)
        abr = _abr(test_paths, 1)
        assert date(2019, 4, 30) not in abr
        assert date(2019, 5, 31) not in abr
        may_8 = (6 + 7 + 8 + 9) / 1000 - 4 * MKT
        assert abr[date(2019, 6, 30)] == pytest.approx(may_8, abs=1e-12)

    def test_row_semiannual_abr_lasts_nine_months(self, test_paths):
        """GBR, IBES: the half-year to 2019-06-30 is announced on Wednesday 2019-08-14
        (SAN) and again on 2019-09-18 (ANN); the earliest is kept, so abr is the
        signal from September 2019 to March 2020, nine months after the period end."""
        _write_inputs(
            test_paths,
            [
                ("ibes", "002", date(2019, 6, 30), date(2019, 8, 14), "SAN"),
                ("ibes", "002", date(2019, 6, 30), date(2019, 9, 18), "ANN"),
            ],
        )
        announcement_return(test_paths)
        abr = _abr(test_paths, 2)
        assert min(abr) == date(2019, 9, 30)
        assert max(abr) == date(2020, 3, 31)
        expected = (12 + 13 + 14 + 15) / 1000 - 4 * MKT
        assert all(v == pytest.approx(expected, abs=1e-12) for v in abr.values())

    def test_too_few_window_returns_give_no_abr(self, test_paths):
        """Security 3 has one return in its window; security 4 has four, but three of
        them come more than 5 days after the previous return."""
        _write_inputs(
            test_paths,
            [("comp_na", g, date(2018, 12, 31), date(2019, 2, 13), "Q") for g in ("003", "004")],
        )
        announcement_return(test_paths)
        assert _abr(test_paths, 3) == {}
        assert _abr(test_paths, 4) == {}
