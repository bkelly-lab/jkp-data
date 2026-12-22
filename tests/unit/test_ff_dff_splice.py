"""
Unit tests for the DFF (Davis-Fama-French) hand-collected BE splice in
the fiscal records linked by link_accounting_to_securities.

DFF (2000) collected Moody's BE for NYSE firms absent from Compustat; the
splice (add_dff_book_equity) unions the permno-keyed DFF rows with the linked Compustat rows,
Compustat-first on any (id, formation_eom) collision (be = coalesce(comp, dff);
the DFF BE fills sorts with no Compustat BE).
DFF be(t) enters the June t sort with Dec(t-1) ME, so the unioned row carries
formation_eom = June 30 of t.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jkp.data.aux_functions import add_dff_book_equity, link_accounting_to_securities
from jkp.data.config import DFF_BE_FIRST_YEAR

# Reuse the synthetic fiscal-record and world_msf builders from the dedup tests.
from tests.unit.test_ff_compustat_dedup import _comp, _write_us_msf


def _write_dff(path, rows):
    """rows: list of (permno, first_year, last_year, {year: be}); BE columns start
    in DFF_BE_FIRST_YEAR, as in the real file."""
    end = max(max(be_by_year, default=DFF_BE_FIRST_YEAR) for _, _, _, be_by_year in rows)
    years = range(DFF_BE_FIRST_YEAR, end + 1)
    lines = []
    for permno, fy, ly, be_by_year in rows:
        vals = [f"{be_by_year.get(y, -99.990):.3f}" for y in years]
        lines.append(f"{permno} {fy} {ly} " + " ".join(vals))
    path.write_text("\n".join(lines) + "\n")
    return path


def _compustat_inputs(
    test_paths, *, gvkey="001", permno=10001, years=(2018, 2019), be=None, inv=None
):
    """Fiscal records of one gvkey (be 50 + i unless given) and the June rows
    that link them to the permno; returns the records."""
    be, inv = be or {}, inv or {}
    _write_us_msf(test_paths, [(permno, date(y + 1, 6, 30), gvkey) for y in years])
    return _comp([(gvkey, y, be.get(y, 50.0 + i), 0.1, inv.get(y)) for i, y in enumerate(years)])


class TestDffSplice:
    def test_dff_fills_missing_permno_year(self, test_paths):
        comp = _compustat_inputs(test_paths, permno=10001)
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt", [(20002, 1930, 1932, {1930: 5.0, 1931: 6.0})]
        )
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        row = out.filter((pl.col("id") == 20002) & (pl.col("formation_eom") == date(1930, 6, 30)))
        assert row.height == 1
        assert row["be"][0] == 5.0
        assert row["gvkey"][0] is None
        assert row["op"][0] is None
        assert row["inv"][0] is None

    def test_year_offset_alignment(self, test_paths):
        # DFF be(t=1930) must land in the June 1930 sort, pairing with Dec(1929) ME
        # downstream.
        comp = _compustat_inputs(test_paths)
        dff = _write_dff(test_paths.raw_tables_dir / "dff.txt", [(20002, 1930, 1930, {1930: 5.0})])
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        dff_rows = out.filter(pl.col("id") == 20002)
        assert dff_rows["formation_eom"].to_list() == [date(1930, 6, 30)]
        assert dff_rows["datadate"].to_list() == [None]

    def test_collision_keeps_compustat_be_and_fields(self, test_paths):
        # Compustat fiscal 2019 row vs DFF be(2020), both in the June 2020 sort,
        # same permno: ONE row, the Compustat BE, identity and accounting.
        comp = _compustat_inputs(test_paths, permno=10001, years=(2018, 2019), inv={2019: 0.1})
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt", [(10001, 2020, 2020, {2020: 999.0})]
        )
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        rows = out.filter((pl.col("id") == 10001) & (pl.col("formation_eom") == date(2020, 6, 30)))
        assert rows.height == 1
        assert rows["be"][0] == 51.0  # coalesce(comp, dff) -> Compustat value
        assert rows["gvkey"][0] == "001"  # Compustat row identity kept
        assert rows["inv"][0] == 0.1  # Compustat accounting fields survive

    def test_collision_fills_null_compustat_be(self, test_paths):
        # A linked Compustat row exists but its BE is null (seq missing, the
        # dominant 1950s collision case): coalesce fills BE from DFF.
        comp = _compustat_inputs(test_paths, years=(2018, 2019), be={2019: None})
        dff = _write_dff(test_paths.raw_tables_dir / "dff.txt", [(10001, 2020, 2020, {2020: 55.0})])
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        row = out.filter((pl.col("id") == 10001) & (pl.col("formation_eom") == date(2020, 6, 30)))
        assert row.height == 1
        assert row["be"][0] == 55.0
        assert row["gvkey"][0] == "001"

    def test_disjoint_union_row_count(self, test_paths):
        comp = _compustat_inputs(test_paths, permno=10001, years=(2018, 2019))
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt",
            [(20002, 1930, 1932, {1930: 5.0, 1931: 6.0, 1932: 7.0})],
        )
        base = link_accounting_to_securities(test_paths, comp)
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        assert out.height == base.height + 3
        keyed = out.select("id", "formation_eom")
        assert keyed.height == keyed.unique().height

    def test_negative_dff_be_dropped(self, test_paths):
        comp = _compustat_inputs(test_paths)
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt", [(20002, 1930, 1931, {1930: -5.0, 1931: 6.0})]
        )
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        assert out.filter(pl.col("id") == 20002)["formation_eom"].to_list() == [date(1931, 6, 30)]

    def test_units_no_double_scaling(self, test_paths):
        # be flows through unchanged ($ millions, like Compustat); the 1000x
        # beme scale is applied downstream, not in the loader.
        comp = _compustat_inputs(test_paths)
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt", [(20002, 1930, 1930, {1930: 67.743})]
        )
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        assert out.filter(pl.col("id") == 20002)["be"][0] == pytest.approx(67.743)

    def test_no_fanout_on_overlapping_inputs(self, test_paths):
        comp = _compustat_inputs(test_paths, permno=10001, years=(2018, 2019))
        dff = _write_dff(
            test_paths.raw_tables_dir / "dff.txt",
            [
                (10001, 2019, 2020, {2019: 1.0, 2020: 2.0}),  # both collide
                (20002, 1930, 1930, {1930: 5.0}),
            ],
        )
        out = add_dff_book_equity(link_accounting_to_securities(test_paths, comp), dff)

        keyed = out.select("id", "formation_eom")
        assert keyed.height == keyed.unique().height
        # Colliding cells merge into the Compustat rows; only the disjoint DFF
        # row carries a null gvkey.
        assert out.filter(pl.col("gvkey").is_null()).height == 1
        # And the colliding rows keep the Compustat be values.
        assert (
            out.filter((pl.col("id") == 10001) & (pl.col("formation_eom") == date(2019, 6, 30)))[
                "be"
            ][0]
            == 50.0
        )
        assert (
            out.filter((pl.col("id") == 10001) & (pl.col("formation_eom") == date(2020, 6, 30)))[
                "be"
            ][0]
            == 51.0
        )
