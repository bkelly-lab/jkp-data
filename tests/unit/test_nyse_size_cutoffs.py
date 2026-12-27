"""
Tests for nyse_size_cutoffs and classify_stocks_size_groups.

The cutoffs come from CRSP's NYSE stocks. Months without any get the last CRSP cutoffs,
moved by the growth of the cutoffs of Compustat's NYSE stocks (comp_exchg = 11), so data
past the last CRSP month still get five size groups (#406).
"""

import random
import warnings
from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import classify_stocks_size_groups, nyse_size_cutoffs

CRSP_MONTH = date(2025, 12, 31)
COMP_MONTH = date(2026, 1, 31)

SCHEMA = {
    "id": pl.Int64,
    "eom": pl.Date,
    "me": pl.Float64,
    "crsp_nyse": pl.Int32,
    "comp_exchg": pl.Int64,
    "obs_main": pl.Int32,
    "exch_main": pl.Int32,
    "primary_sec": pl.Int32,
    "common": pl.Int32,
}


def _row(id_, eom, me, *, crsp_nyse=0, comp_exchg=None, **flags):
    main = {"obs_main": 1, "exch_main": 1, "primary_sec": 1, "common": 1} | flags
    return {
        "id": id_,
        "eom": eom,
        "me": me,
        "crsp_nyse": crsp_nyse,
        "comp_exchg": comp_exchg,
    } | main


def _crsp_nyse(eom=CRSP_MONTH, scale=1.0):
    """100 CRSP NYSE stocks with me = scale, 2*scale, ..., 100*scale."""
    return [_row(i, eom, i * scale, crsp_nyse=1) for i in range(1, 101)]


def _comp_nyse(eom=COMP_MONTH, scale=1.0, **flags):
    """100 Compustat NYSE stocks with me = scale, 2*scale, ..., 100*scale."""
    return [_row(1000 + i, eom, i * scale, comp_exchg=11, **flags) for i in range(1, 101)]


@pytest.fixture
def run(test_paths):
    """Write __msf_world3, run nyse_size_cutoffs, and return the cutoffs by month."""

    def _run(rows):
        path = test_paths.interim_dir / "__msf_world3.parquet"
        pl.DataFrame(rows, schema=SCHEMA).write_parquet(path)
        nyse_size_cutoffs(test_paths, path)
        cutoffs = pl.read_parquet(test_paths.interim_dir / "nyse_cutoffs.parquet")
        assert cutoffs["eom"].is_sorted()
        assert cutoffs["eom"].is_unique().all()
        return {r["eom"]: r for r in cutoffs.to_dicts()}

    return _run


def _expected(eom, scale=1.0):
    return {
        "eom": eom,
        "n": 100,
        "nyse_p1": 1 * scale,
        "nyse_p20": 20 * scale,
        "nyse_p50": 50 * scale,
        "nyse_p80": 80 * scale,
    }


@pytest.mark.unit
class TestNyseSizeCutoffs:
    def test_compustat_cutoffs_are_used_as_they_are_without_an_earlier_month_with_both(self, run):
        cutoffs = run(_crsp_nyse() + _comp_nyse(scale=10.0))
        assert cutoffs == {
            CRSP_MONTH: _expected(CRSP_MONTH),
            COMP_MONTH: _expected(COMP_MONTH, scale=10.0),
        }

    def test_last_crsp_cutoffs_move_by_compustat_growth(self, run):
        """Compustat's cutoffs are 4 times CRSP's in December and double in January."""
        rows = _crsp_nyse() + _comp_nyse(CRSP_MONTH, 4.0, obs_main=0) + _comp_nyse(scale=8.0)
        assert run(rows) == {
            CRSP_MONTH: _expected(CRSP_MONTH),
            COMP_MONTH: _expected(COMP_MONTH, scale=2.0),
        }

    def test_each_cutoff_moves_by_its_own_growth(self, run):
        """In January only the Compustat stocks above the median double."""
        january = [
            _row(1000 + i, COMP_MONTH, i * (2.0 if i > 50 else 1.0), comp_exchg=11)
            for i in range(1, 101)
        ]
        rows = _crsp_nyse(scale=3.0) + _comp_nyse(CRSP_MONTH, obs_main=0) + january
        assert run(rows)[COMP_MONTH] == {
            "eom": COMP_MONTH,
            "n": 100,
            "nyse_p1": 3.0,
            "nyse_p20": 60.0,
            "nyse_p50": 150.0,
            "nyse_p80": 480.0,
        }

    def test_growth_counts_from_the_last_month_with_both_sources(self, run):
        """The ratio of November (1/8) and of the month CRSP comes back (1) are not used."""
        nov, feb, mar = date(2025, 11, 30), date(2026, 2, 28), date(2026, 3, 31)
        rows = [
            *_crsp_nyse(nov),
            *_comp_nyse(nov, 8.0, obs_main=0),
            *_crsp_nyse(),
            *_comp_nyse(CRSP_MONTH, 4.0, obs_main=0),
            *_comp_nyse(COMP_MONTH, 8.0),
            *_comp_nyse(feb, 16.0),
            *_crsp_nyse(mar, 5.0),
            *_comp_nyse(mar, 5.0, obs_main=0),
        ]
        assert run(rows[::-1]) == {
            nov: _expected(nov),
            CRSP_MONTH: _expected(CRSP_MONTH),
            COMP_MONTH: _expected(COMP_MONTH, scale=2.0),
            feb: _expected(feb, scale=4.0),
            mar: _expected(mar, scale=5.0),
        }

    def test_many_months_in_any_order(self, run):
        """Each of 60 months after CRSP grows from the one CRSP month, whatever the row order."""
        months = [date(2026 + i // 12, i % 12 + 1, 28) for i in range(60)]
        rows = _crsp_nyse() + _comp_nyse(CRSP_MONTH, 2.0, obs_main=0)
        for i, eom in enumerate(months):
            rows += _comp_nyse(eom, 2.0 * (i + 1))
        random.Random(0).shuffle(rows)
        cutoffs = run(rows)
        assert cutoffs == {CRSP_MONTH: _expected(CRSP_MONTH)} | {
            eom: _expected(eom, scale=i + 1.0) for i, eom in enumerate(months)
        }

    def test_n_is_the_number_of_compustat_stocks_after_crsp(self, run):
        """An extra stock with the median me adds one to n and moves no cutoff."""
        extra = _row(9000, COMP_MONTH, 50.0, comp_exchg=11)
        cutoffs = run([*_crsp_nyse(), *_comp_nyse(CRSP_MONTH, obs_main=0), *_comp_nyse(), extra])
        assert cutoffs[CRSP_MONTH]["n"] == 100
        assert cutoffs[COMP_MONTH]["n"] == 101

    def test_n_counts_stocks_with_equal_me_and_p1_is_not_the_minimum(self, run):
        """me = 1, 2, ..., 199, 199: the 1st percentile of 200 stocks is the second smallest."""
        rows = [_row(i, COMP_MONTH, min(i, 199.0), comp_exchg=11) for i in range(1, 201)]
        assert run(rows)[COMP_MONTH] == {
            "eom": COMP_MONTH,
            "n": 200,
            "nyse_p1": 2.0,
            "nyse_p20": 40.0,
            "nyse_p50": 100.0,
            "nyse_p80": 160.0,
        }

    def test_compustat_stocks_do_not_move_a_month_that_crsp_covers(self, run):
        cutoffs = run(_crsp_nyse() + _comp_nyse(eom=CRSP_MONTH, scale=1000.0))
        assert cutoffs == {CRSP_MONTH: _expected(CRSP_MONTH)}

    def test_other_compustat_exchanges_are_ignored(self, run):
        others = [
            _row(5000 + i, COMP_MONTH, 1e6, comp_exchg=exchg)
            for i, exchg in enumerate([10, 12, 14, 194, None])
        ]
        assert run(_comp_nyse() + others) == {COMP_MONTH: _expected(COMP_MONTH)}

    @pytest.mark.parametrize(
        ("source", "flag"),
        [
            ({"crsp_nyse": 1}, "obs_main"),
            ({"crsp_nyse": 1}, "exch_main"),
            ({"crsp_nyse": 1}, "primary_sec"),
            ({"crsp_nyse": 1}, "common"),
            ({"comp_exchg": 11}, "exch_main"),
            ({"comp_exchg": 11}, "primary_sec"),
            ({"comp_exchg": 11}, "common"),
        ],
    )
    def test_only_main_securities_count(self, run, flag, source):
        base = _crsp_nyse(COMP_MONTH) if "crsp_nyse" in source else _comp_nyse()
        excluded = [_row(6000 + i, COMP_MONTH, 1e6, **source, **{flag: 0}) for i in range(50)]
        assert run(base + excluded) == {COMP_MONTH: _expected(COMP_MONTH)}

    def test_crsp_rows_that_do_not_qualify_do_not_block_compustat(self, run):
        """CRSP rows without me, not a main security, or with an unknown exchange are not cutoff stocks."""
        unusable = [
            _row(3, COMP_MONTH, 5.0, crsp_nyse=None),
            _row(1, COMP_MONTH, None, crsp_nyse=1),
            _row(2, COMP_MONTH, 5.0, crsp_nyse=1, common=0),
        ]
        assert run(_comp_nyse() + unusable) == {COMP_MONTH: _expected(COMP_MONTH)}

    def test_missing_market_equity_is_not_counted(self, run):
        assert run([*_comp_nyse(), _row(1, COMP_MONTH, None, comp_exchg=11)]) == {
            COMP_MONTH: _expected(COMP_MONTH)
        }


@pytest.mark.unit
class TestClassifyStocksSizeGroups:
    def _groups(self, test_paths, eom):
        world = pl.read_parquet(test_paths.interim_dir / "world_msf.parquet")
        return dict(world.filter(pl.col("eom") == eom).select("id", "size_grp").iter_rows())

    def test_month_without_crsp_gets_all_five_groups(self, run, test_paths):
        """A foreign stock in the month is classified on the same cutoffs."""
        foreign = [
            _row(1, COMP_MONTH, 0.5, comp_exchg=200),
            _row(2, COMP_MONTH, 1.0, comp_exchg=200),
            _row(3, COMP_MONTH, 20.0, comp_exchg=200),
            _row(4, COMP_MONTH, 50.0, comp_exchg=200),
            _row(5, COMP_MONTH, 80.0, comp_exchg=200),
            _row(6, COMP_MONTH, None, comp_exchg=200),
        ]
        run(_crsp_nyse() + _comp_nyse() + foreign)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            classify_stocks_size_groups(test_paths)
        groups = self._groups(test_paths, COMP_MONTH)
        assert [groups[i] for i in range(1, 7)] == [
            "nano",
            "micro",
            "small",
            "large",
            "mega",
            None,
        ]

    def test_warns_about_months_without_cutoffs(self, run, test_paths):
        """No NYSE stock in either source: the old 'mega' label stays, with a warning."""
        run([*_crsp_nyse(), _row(1, COMP_MONTH, 5.0, comp_exchg=200)])
        with pytest.warns(UserWarning, match=r"1 month\(s\), 2026-01-31 to 2026-01-31"):
            classify_stocks_size_groups(test_paths)
        assert self._groups(test_paths, COMP_MONTH) == {1: "mega"}

    def test_warning_gives_the_count_and_the_first_and_last_month(self, run, test_paths):
        months = [date(2026, m, 28) for m in (3, 1, 2)]
        rows = [_row(i, eom, 5.0, comp_exchg=200) for eom in months for i in (1, 2)]
        run([*_crsp_nyse(), *rows])
        with pytest.warns(UserWarning, match=r"3 month\(s\), 2026-01-28 to 2026-03-28"):
            classify_stocks_size_groups(test_paths)

    def test_no_warning_when_the_month_has_no_market_equity(self, run, test_paths):
        run([*_crsp_nyse(), _row(1, COMP_MONTH, None, comp_exchg=200)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            classify_stocks_size_groups(test_paths)
        assert self._groups(test_paths, COMP_MONTH) == {1: None}
