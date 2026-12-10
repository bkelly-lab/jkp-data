"""
Unit tests for the FF fiscal records.

A firm that moves its fiscal-year-end reports two `datadate` in one calendar
year. select_fiscal_records keeps one JKP record per (gvkey, formation_eom), the latest
datadate, which removes the downstream `(id, eom)` fan-out. BE, OP and INV are
JKP's values at the kept record.

Covers:
  - select_fiscal_records   (one record per year)
  - link_accounting_to_securities      (every security -> gvkey through world_msf; US CRSP early links)
  - load_jkp_annual_accounting           (FF OP definition, at_gr1 from achars_world)
"""

from __future__ import annotations

from datetime import date

import polars as pl

from jkp.data.aux_functions import (
    _report_announcements,
    add_known_at_june,
    compute_ff_annual_characteristics,
    link_accounting_to_securities,
    load_jkp_annual_accounting,
    select_fiscal_records,
)
from jkp.data.paths import DataPaths


def test_select_fiscal_records_latest_record_per_year():
    # A fiscal-year-end change gives two 2019 records; the latest (12-31) is kept.
    # A record with no BE, OP or INV drops before the pick, so 002 keeps its March
    # 2020 record. be is JKP's be_x, null when BE <= 0, so 003 (no BE, OP or INV)
    # drops.
    jkp_acc = pl.DataFrame(
        {
            "gvkey": ["001"] * 4 + ["002"] * 2 + ["003", "004"],
            "datadate": [
                date(2018, 12, 31),
                date(2019, 6, 30),
                date(2019, 12, 31),
                date(2020, 12, 31),
                date(2020, 3, 31),
                date(2020, 12, 31),
                date(2020, 12, 31),
                date(2020, 12, 31),
            ],
            "be_x": [1.0, 2.0, 3.0, 4.0, 5.0, None, None, None],
            "op": [None] * 7 + [0.2],
            "at_gr1": [None] * 8,
            "known_at_june": [True] * 8,
        },
        schema_overrides=dict.fromkeys(["be_x", "op", "at_gr1"], pl.Float64),
    )
    out = select_fiscal_records(jkp_acc)
    assert out.select("gvkey", "formation_eom", "be").rows() == [
        ("001", date(2019, 6, 30), 1.0),
        ("001", date(2020, 6, 30), 3.0),
        ("001", date(2021, 6, 30), 4.0),
        ("002", date(2021, 6, 30), 5.0),
        ("004", date(2021, 6, 30), None),
    ]


def test_select_fiscal_records_latest_known():
    # 001's December 2019 record is not known at the June 2020 sort: it is the
    # year's latest, and the June record is the latest known. 002 has no known
    # record, so only its latest stays.
    jkp_acc = pl.DataFrame(
        {
            "gvkey": ["001", "001", "001", "002"],
            "datadate": [
                date(2019, 3, 31),
                date(2019, 6, 30),
                date(2019, 12, 31),
                date(2019, 12, 31),
            ],
            "be_x": [1.0, 2.0, 3.0, 4.0],
            "op": [None] * 4,
            "at_gr1": [None] * 4,
            "known_at_june": [True, True, False, False],
        },
        schema_overrides=dict.fromkeys(["op", "at_gr1"], pl.Float64),
    )
    out = select_fiscal_records(jkp_acc)
    assert out.select("gvkey", "be", "latest", "latest_known").rows() == [
        ("001", 2.0, False, True),
        ("001", 3.0, True, False),
        ("002", 4.0, True, False),
    ]


# =============================================================================
# link_accounting_to_securities links a security to its fiscal records
# through the gvkey on the security's June row in world_msf.
# =============================================================================


def _comp(rows, latest: bool = True, latest_known: bool = True):
    """rows: (gvkey, fiscal year, be, op, inv) with a December 31 fiscal year-end,
    entering the next June's sort; by default each the latest record and the latest
    known at June."""
    return pl.DataFrame(
        [(g, date(y, 12, 31), date(y + 1, 6, 30), be, op, inv) for g, y, be, op, inv in rows],
        schema={
            "gvkey": pl.String,
            "datadate": pl.Date,
            "formation_eom": pl.Date,
            "be": pl.Float64,
            "op": pl.Float64,
            "inv": pl.Float64,
        },
        orient="row",
    ).with_columns(latest=pl.lit(latest), latest_known=pl.lit(latest_known))


def _write_us_msf(test_paths, rows):
    """rows: (permno, eom, gvkey) for US CRSP securities in world_msf."""
    pl.DataFrame(
        rows, schema={"id": pl.Int64, "eom": pl.Date, "gvkey": pl.String}, orient="row"
    ).with_columns(excntry=pl.lit("USA"), source_crsp=pl.lit(1)).write_parquet(
        test_paths.interim_dir / "world_msf.parquet"
    )


def test_ff_link_accounting_through_june_gvkey(test_paths):
    # The June 2020 row links fiscal 2019, the June 2021 row fiscal 2020; fiscal
    # 2018 has no June 2019 row and stays unlinked.
    _write_us_msf(
        test_paths,
        [(10001, date(2020, 6, 30), "001"), (10001, date(2021, 6, 30), "001")],
    )
    comp = _comp([("001", y, 50.0 + y - 2018, 0.1, 0.2) for y in (2018, 2019, 2020)])
    out = link_accounting_to_securities(test_paths, comp)
    assert out.select("id", "formation_eom", "be").rows() == [
        (10001, date(2020, 6, 30), 51.0),
        (10001, date(2021, 6, 30), 52.0),
    ]


def test_ff_link_accounting_ex_us_security_links_through_june_gvkey(test_paths):
    # A source_crsp 0 security links through its June-row gvkey like a CRSP one, but
    # gets no early link: its June 1963 row has no gvkey, so fiscal 1962 stays unlinked.
    pl.DataFrame(
        [
            (20001, date(2020, 6, 30), "001"),
            (20002, date(1963, 6, 30), None),
            (20002, date(1965, 1, 31), "002"),
        ],
        schema={"id": pl.Int64, "eom": pl.Date, "gvkey": pl.String},
        orient="row",
    ).with_columns(excntry=pl.lit("GBR"), source_crsp=pl.lit(0)).write_parquet(
        test_paths.interim_dir / "world_msf.parquet"
    )
    comp = _comp([("001", 2019, 50.0, 0.1, 0.2), ("002", 1962, 70.0, None, None)])
    out = link_accounting_to_securities(test_paths, comp)
    assert out.select("id", "formation_eom", "gvkey", "be").rows() == [
        (20001, date(2020, 6, 30), "001", 50.0)
    ]


def test_ff_link_accounting_june_row_without_gvkey(test_paths):
    # Outside the early-link years, a June row without a gvkey links nothing.
    _write_us_msf(
        test_paths,
        [(10001, date(2020, 6, 30), None), (10001, date(2020, 7, 31), "001")],
    )
    assert (
        link_accounting_to_securities(test_paths, _comp([("001", 2019, 50.0, None, None)])).height
        == 0
    )


def test_ff_link_accounting_falls_back_to_fiscal_year_end_gvkey(test_paths):
    # 10001: its link to 001 ends after December 2019, so June 2020 has no gvkey;
    # fiscal 2019 links through the December row. 10002 moves from 002 to 003, which
    # has no 2019 record; it takes 002's. 10003's June gvkey 004 has its own 2019
    # record, which wins over 005's at the fiscal year-end. 10004 has no June row.
    dec, june = date(2019, 12, 31), date(2020, 6, 30)
    _write_us_msf(
        test_paths,
        [
            (10001, dec, "001"),
            (10001, june, None),
            (10002, dec, "002"),
            (10002, june, "003"),
            (10003, dec, "005"),
            (10003, june, "004"),
            (10004, dec, "006"),
        ],
    )
    comp = _comp(
        [
            (g, 2019, be, None, None)
            for g, be in [("001", 1.0), ("002", 2.0), ("004", 4.0), ("005", 5.0), ("006", 6.0)]
        ]
    )
    out = link_accounting_to_securities(test_paths, comp)
    assert out.select("id", "gvkey", "be").rows() == [
        (10001, "001", 1.0),
        (10002, "002", 2.0),
        (10003, "004", 4.0),
    ]


def test_ff_link_accounting_record_without_jkp_values_dropped(test_paths):
    # JKP has no be_x, ope_x or at_gr1 for the record, so it leaves the fiscal
    # records and the US sorts.
    _write_acc_std_ann(
        test_paths.interim_dir / "acc_std_ann.parquet", [("001", None, None, None, None, None)]
    )
    _write_achars_world(test_paths.interim_dir / "achars_world.parquet", [])
    _write_us_msf(test_paths, [(10001, date(2020, 6, 30), "001")])
    comp = select_fiscal_records(
        load_jkp_annual_accounting(test_paths).with_columns(known_at_june=pl.lit(True))
    )
    assert link_accounting_to_securities(test_paths, comp).height == 0


def _write_announcements(test_paths: DataPaths, rows: list[tuple[str, date, date]]) -> None:
    """rows: (gvkey, period end, announcement date) in interim/announcement_dates."""
    pl.DataFrame(
        rows, schema={"gvkey": pl.String, "datadate": pl.Date, "rdq": pl.Date}, orient="row"
    ).write_parquet(test_paths.interim_dir / "announcement_dates.parquet")


def test_add_known_at_june(test_paths: DataPaths) -> None:
    # Fiscal 2019 records feed the June 2020 sort. A record announced after June
    # 2020 is not known; one announced in June or without a date is. The announcement
    # is the earliest date after the fiscal year-end, up to
    # ANNOUNCEMENT_MAX_LAG_MONTHS (12) after it; a later date counts as no date.
    fy = date(2019, 12, 31)
    _write_announcements(
        test_paths,
        [
            ("001", fy, date(2020, 6, 15)),  # June: known
            ("002", fy, date(2020, 7, 2)),  # July: dropped
            ("003", fy, date(2019, 12, 31)),  # not after the fiscal year-end: no date
            ("004", fy, date(2020, 8, 10)),  # earliest is May: known
            ("004", fy, date(2020, 5, 20)),
            ("005", fy, date(2020, 12, 15)),  # month 12: dropped
            ("006", fy, date(2021, 1, 5)),  # month 13 only: no date, known
            ("007", date(2019, 3, 31), date(2019, 5, 20)),  # March record: known
        ],
    )
    acc = pl.DataFrame(
        {
            "gvkey": ["001", "002", "003", "004", "005", "006", "007", "007"],
            "datadate": [fy] * 7 + [date(2019, 3, 31)],
            "be_x": [1.0] * 8,
        }
    )
    out = add_known_at_june(acc, _report_announcements(test_paths))
    assert out.columns == [*acc.columns, "known_at_june"]
    assert sorted(out.filter("known_at_june").select("gvkey", "datadate").rows()) == [
        ("001", fy),
        ("003", fy),
        ("004", fy),
        ("006", fy),
        ("007", date(2019, 3, 31)),
        ("007", fy),
    ]
    assert out.height == acc.height


def test_ff_link_accounting_ex_us_securities_take_latest_known(test_paths: DataPaths) -> None:
    # A US security, from CRSP or not (an ADR or over-the-counter line), takes the
    # year's latest record, French's timing; a security outside the US the latest
    # known at the June sort.
    june = date(2020, 6, 30)
    pl.DataFrame(
        [
            (10001, june, "001", 1, "USA"),
            (20002, june, "002", 0, "GBR"),
            (20004, june, "004", 0, "USA"),
        ],
        schema={
            "id": pl.Int64,
            "eom": pl.Date,
            "gvkey": pl.String,
            "source_crsp": pl.Int64,
            "excntry": pl.String,
        },
        orient="row",
    ).write_parquet(test_paths.interim_dir / "world_msf.parquet")
    gvkeys = ["001", "002", "004"]
    comp = pl.concat(
        [
            _comp([(g, 2019, 50.0, None, None) for g in gvkeys], latest_known=False),
            _comp([(g, 2019, 70.0, None, None) for g in gvkeys], latest=False).with_columns(
                datadate=pl.lit(date(2019, 6, 30))
            ),
        ]
    )
    out = link_accounting_to_securities(test_paths, comp)
    assert sorted(out.select("id", "be").rows()) == [(10001, 50.0), (20002, 70.0), (20004, 50.0)]


def test_compute_ff_annual_characteristics_late_report_gives_way(test_paths: DataPaths) -> None:
    # Two GBR firms move their fiscal year-end from March to December 2019. Firm 001
    # announces the December report in August 2020, after the June 2020 sort, so
    # the sort takes its March report, public since May 2019. Firm 002 announces
    # the December report in April 2020 and keeps it. The ids follow JKP's Compustat
    # form, so no DFF permno matches them.
    pl.DataFrame(
        [(200100101, "001"), (200200101, "002")],
        schema={"id": pl.Int64, "gvkey": pl.String},
        orient="row",
    ).with_columns(
        eom=pl.lit(date(2020, 6, 30)),
        excntry=pl.lit("GBR"),
        source_crsp=pl.lit(0),
        permco=pl.lit(None, dtype=pl.Int64),
        me=pl.lit(None, dtype=pl.Float64),
        me_company=pl.lit(None, dtype=pl.Float64),
    ).write_parquet(test_paths.interim_dir / "world_msf.parquet")
    march, december = date(2019, 3, 31), date(2019, 12, 31)
    pl.DataFrame(
        {
            "gvkey": ["001", "001", "002", "002"],
            "curcd": ["GBP"] * 4,
            "datadate": [march, december, march, december],
            "source": ["GLOBAL"] * 4,
            "be_x": [40.0, 60.0, 40.0, 60.0],
            "ope_x": [None] * 4,
            "mib": [None] * 4,
            "mibt": [None] * 4,
            "mibn": [None] * 4,
        },
        schema_overrides=dict.fromkeys(["ope_x", "mib", "mibt", "mibn"], pl.Float64),
    ).write_parquet(test_paths.interim_dir / "acc_std_ann.parquet")
    _write_achars_world(test_paths.interim_dir / "achars_world.parquet", [])
    _write_announcements(
        test_paths,
        [
            ("001", march, date(2019, 5, 20)),
            ("001", december, date(2020, 8, 15)),
            ("002", march, date(2019, 5, 20)),
            ("002", december, date(2020, 4, 20)),
        ],
    )
    panel = pl.DataFrame(
        {"id": [200100101, 200200101], "date": [december] * 2, "me": [100.0, 100.0]},
        schema_overrides={"id": pl.Int64},
    )
    out = compute_ff_annual_characteristics(test_paths, panel)
    assert sorted(out.select("id", "formation_eom", "be").rows()) == [
        (200100101, date(2020, 6, 30), 40.0),
        (200200101, date(2020, 6, 30), 60.0),
    ]


class TestEarlyLinks:
    """June 1963-66 formations (FF_CCM_BACKDATE_*): Compustat backfilled fy1962-64
    statements for firms whose gvkey link starts years later."""

    @staticmethod
    def _run(test_paths, fiscal_year, gvkey, msf_rows):
        _write_us_msf(test_paths, msf_rows)
        return link_accounting_to_securities(
            test_paths, _comp([(gvkey, fiscal_year, 50.0, None, None)])
        )

    def test_backfilled_year_linked(self, test_paths):
        # fy1962 feeds June 1963; the permno's first gvkey starts January 1965.
        out = self._run(
            test_paths,
            1962,
            "001",
            [(10001, date(1963, 6, 30), None), (10001, date(1965, 1, 31), "001")],
        )
        assert out.select("id", "formation_eom", "gvkey").rows() == [
            (10001, date(1963, 6, 30), "001")
        ]

    def test_no_early_link_after_gate(self, test_paths):
        # fy1970 feeds June 1971, after FF_CCM_BACKDATE_THROUGH.
        out = self._run(
            test_paths,
            1970,
            "001",
            [(10001, date(1971, 6, 30), None), (10001, date(1973, 1, 31), "001")],
        )
        assert out.height == 0

    def test_no_early_link_before_gate(self, test_paths):
        # fy1960 feeds June 1961, before FF_CCM_BACKDATE_FROM.
        out = self._run(
            test_paths,
            1960,
            "001",
            [(10001, date(1961, 6, 30), None), (10001, date(1963, 1, 31), "001")],
        )
        assert out.height == 0

    def test_distance_cap(self, test_paths):
        # A first gvkey in 1990 is more than FF_CCM_BACKDATE_MAX_YEARS after June 1963.
        out = self._run(
            test_paths,
            1962,
            "001",
            [(10001, date(1963, 6, 30), None), (10001, date(1990, 1, 31), "001")],
        )
        assert out.height == 0

    def test_first_gvkey_before_formation_not_used(self, test_paths):
        # The permno's first gvkey (001, 1955-60) predates the formation: an ended
        # link, not a late one, so gvkey 002's record from 1965 on is not linked.
        out = self._run(
            test_paths,
            1962,
            "002",
            [
                (10001, date(1955, 1, 31), "001"),
                (10001, date(1963, 6, 30), None),
                (10001, date(1965, 1, 31), "002"),
            ],
        )
        assert out.height == 0

    def test_june_gvkey_wins(self, test_paths):
        # The June row has a gvkey: it links, and no early link is looked for.
        _write_us_msf(
            test_paths,
            [(10001, date(1963, 6, 30), "001"), (10001, date(1965, 1, 31), "002")],
        )
        comp = _comp([("001", 1962, 50.0, None, None), ("002", 1962, 70.0, None, None)])
        out = link_accounting_to_securities(test_paths, comp)
        assert out.select("id", "formation_eom", "gvkey").rows() == [
            (10001, date(1963, 6, 30), "001")
        ]


# =============================================================================
# JKP's annual accounting for the FF loaders (load_jkp_annual_accounting):
# op = ope_x / (be_x + coalesce(mibt, mib + mibn)), at_gr1 from achars_world.
# =============================================================================


def _write_acc_std_ann(path, rows):
    """rows: (gvkey, be_x, ope_x, mib, mibt, mibn) on a 2019-12-31 report row."""
    pl.DataFrame(
        {
            "gvkey": [r[0] for r in rows],
            "curcd": ["USD"] * len(rows),
            "datadate": [date(2019, 12, 31)] * len(rows),
            "source": ["GLOBAL"] * len(rows),
            "be_x": [r[1] for r in rows],
            "ope_x": [r[2] for r in rows],
            "mib": [r[3] for r in rows],
            "mibt": [r[4] for r in rows],
            "mibn": [r[5] for r in rows],
        },
        schema_overrides=dict.fromkeys(["be_x", "ope_x", "mib", "mibt", "mibn"], pl.Float64),
    ).write_parquet(path)


def _write_achars_world(path, rows):
    """rows: (gvkey, datadate, public_date, at_gr1)."""
    pl.DataFrame(
        rows,
        schema={
            "gvkey": pl.String,
            "datadate": pl.Date,
            "public_date": pl.Date,
            "at_gr1": pl.Float64,
        },
        orient="row",
    ).write_parquet(path)


def test_select_fiscal_records_op_definition(test_paths):
    _write_acc_std_ann(
        test_paths.interim_dir / "acc_std_ann.parquet",
        [
            ("101", 50.0, None, None, None, None),  # ope_x missing -> null
            ("102", 50.0, 10.0, 2.0, 10.0, 8.0),  # mibt wins
            ("103", 50.0, 10.0, 2.0, None, 8.0),  # mib + mibn
            ("104", 50.0, 10.0, None, None, None),  # no minority interest
            ("105", None, 10.0, None, None, None),  # BE <= 0 (be_x null upstream) -> null
            ("106", 50.0, -10.0, None, -60.0, None),  # BE + MI < 0: no sign flip, null
            ("107", 50.0, 10.0, None, -50.0, None),  # BE + MI = 0 -> null
        ],
    )
    _write_achars_world(test_paths.interim_dir / "achars_world.parquet", [])
    op = dict(
        select_fiscal_records(
            load_jkp_annual_accounting(test_paths).with_columns(known_at_june=pl.lit(True))
        )
        .select("gvkey", "op")
        .iter_rows()
    )
    assert op.get("101") is None
    assert abs(op["102"] - 10.0 / 60.0) < 1e-12
    assert abs(op["103"] - 10.0 / 60.0) < 1e-12
    assert abs(op["104"] - 10.0 / 50.0) < 1e-12
    assert op.get("105") is None
    assert op.get("106") is None
    assert op.get("107") is None


def test_jkp_annual_acc_at_gr1_at_first_public_date(test_paths):
    _write_acc_std_ann(
        test_paths.interim_dir / "acc_std_ann.parquet",
        [("101", 50.0, 10.0, None, None, None), ("102", 50.0, 10.0, None, None, None)],
    )
    fy = date(2019, 12, 31)
    _write_achars_world(
        test_paths.interim_dir / "achars_world.parquet",
        [
            ("101", fy, date(2020, 5, 31), 0.9),  # later month of the same record
            ("101", fy, date(2020, 4, 30), 0.1),
        ],
    )
    out = load_jkp_annual_accounting(test_paths).sort("gvkey")
    # The first public_date's value; a record missing from achars_world gets null.
    assert out.select("gvkey", "at_gr1").rows() == [("101", 0.1), ("102", None)]
