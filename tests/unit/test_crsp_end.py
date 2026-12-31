"""Tests for the month where CRSP ends and Compustat takes over (issue #408).

A stock's id is its permno on CRSP rows and is built from gvkey and iid on Compustat rows.
The inputs below run through combine_crsp_comp_sf, so the ids are the real ones. CRSP covers
January and February 2026, Compustat January to April.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from unittest.mock import MagicMock

import polars as pl
import polars.testing
import pytest

from jkp.data import aux_functions as af
from jkp.data import main
from jkp.data.paths import DataPaths

JAN, FEB, MAR, APR = MONTHS = [
    date(2026, 1, 31),
    date(2026, 2, 28),
    date(2026, 3, 31),
    date(2026, 4, 30),
]
OI_COLS = ["ret_intraday", "ret_overnight", "ret_intraday_local", "ret_overnight_local"]
LEADS = ["ret_exc_lead1m", *(f"{c}_lead1m" for c in OI_COLS)]
DELISTED, GAP, NO_GVKEY = 10006, 10007, 10005
# permno -> (gvkey, iid)
CRSP_STOCKS: dict[int, tuple[str | None, str | None]] = {
    10001: ("001001", "01"),
    10002: ("001002", "01W"),
    10003: ("001003", "01C"),
    10004: ("001004", "90"),
    NO_GVKEY: (None, None),
    DELISTED: ("001006", "01"),
    GAP: ("001007", "01"),
}
# Compustat ids of the stocks that go on, as combine_crsp_comp_sf builds them
COMP_IDS = {10001: 100100101, 10002: 300100201, 10003: 200100301, 10004: 100100490}
COMP_ONLY = {("001001", "02"): 100100102, ("001009", "01"): 100100901}


def _ret(stock: int, month: date) -> float:
    """A different return per stock and month."""
    return round((stock % 100) / 1000 + month.month / 100, 6)


def _write_inputs(
    paths: DataPaths,
    crsp_months: list[date],
    comp_months: list[date],
    delisted: dict[int, date] | None = None,
) -> None:
    """Write crsp_{m,d}sf and comp_{m,d}sf, with two trading days per month.

    ``delisted`` maps permnos to the delisting dates in CRSP's delisting table.
    """
    ohlc = {"prc": 10.0, "prc_high": 11.0, "prc_low": 9.0, "dolvol": 100.0}
    oi = {c: 0.001 * (i + 1) for i, c in enumerate(OI_COLS)}
    crsp_m, crsp_d, comp_m, comp_d = [], [], [], []
    for permno, (gvkey, iid) in CRSP_STOCKS.items():
        for eom in crsp_months:
            ret = _ret(permno, eom)
            base = {
                "permno": permno,
                "exch_main": 1,
                "common": 1,
                "bidask": 0,
                "cfacshr": 1.0,
                "shrout": 10.0,
                "me": float(permno),
                "vol": 5.0,
                **ohlc,
            }
            crsp_m.append(
                {
                    **base,
                    "permco": permno + 10000,
                    "gvkey": gvkey,
                    "iid": iid,
                    "primaryexch": "N",
                    "conditionaltype": "RW",
                    "crsp_nyse": 1,
                    "me_company": 100.0,
                    "div_tot": 0.0,
                    "date": eom,
                    "ret": ret,
                    "ret_exc": ret,
                }
            )
            for day in (10, 20):
                crsp_d.append(
                    {**base, "date": eom.replace(day=day), "ret": ret / 2, "ret_exc": ret / 2, **oi}
                )
    linked = {k: v for k, v in CRSP_STOCKS.items() if v[0] is not None}
    # Compustat-only stocks get the numbers 11 and 12
    stocks = {**linked, **{11 + i: key for i, key in enumerate(COMP_ONLY)}}
    for stock, (gvkey, iid) in stocks.items():
        for eom in comp_months:
            if stock == GAP and eom == MAR:
                continue
            # A different level than CRSP, to tell the two sources apart
            ret = _ret(stock, eom) + 0.5
            base = {
                "gvkey": gvkey,
                "iid": iid,
                "excntry": "USA",
                "exch_main": 0 if stock == DELISTED and eom >= FEB else 1,
                "primary_sec": 1,
                "tpci": "0",
                "prcstd": 3,
                "curcdd": "USD",
                "fx": 1.0,
                "ajexdi": 1.0,
                "cshoc": 10.0,
                "me": float(stock) + 0.5,
                **ohlc,
            }
            comp_m.append(
                {
                    **base,
                    "exchg": 11,
                    "datadate": eom,
                    "eom": eom,
                    "prc_local": 10.0,
                    "cshtrm": 5.0,
                    "ret": ret,
                    "ret_local": ret,
                    "ret_exc": ret,
                    "ret_lag_dif": 2 if stock == GAP and eom == APR else 1,
                    "div_tot": 0.0,
                    "div_cash": 0.0,
                    "div_spc": 0.0,
                }
            )
            for day in (10, 20):
                r = ret / 2 + day / 1000
                comp_d.append(
                    {
                        **base,
                        "datadate": eom.replace(day=day),
                        "cshtrd": 5.0,
                        "ret": r,
                        "ret_local": r,
                        "ret_exc": r,
                        "ret_lag_dif": 1,
                        **{c: ret * (i + 1) / 10 for i, c in enumerate(OI_COLS)},
                    }
                )
    paths.interim_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in {
        "crsp_msf": crsp_m,
        "crsp_dsf": crsp_d,
        "comp_msf": comp_m,
        "comp_dsf": comp_d,
    }.items():
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(
            paths.interim_dir / f"{name}.parquet"
        )
    raw = paths.interim_dir / "raw_data_dfs"
    raw.mkdir(exist_ok=True)
    pl.DataFrame(
        list((delisted or {}).items()),
        schema={"permno": pl.Int64, "delistingdt": pl.Date},
        orient="row",
    ).write_parquet(raw / "crsp_msedelist.parquet")


def _msf(paths: DataPaths) -> pl.DataFrame:
    return pl.read_parquet(paths.interim_dir / "__msf_world.parquet")


def _build_msf(
    paths: DataPaths,
    crsp_months: list[date] = MONTHS[:2],
    comp_months: list[date] = MONTHS,
    edit: Callable[[pl.DataFrame], pl.DataFrame] = lambda df: df,
    delisted: dict[int, date] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run the steps up to link_leads_at_crsp_end; return the file before and after it."""
    _write_inputs(paths, crsp_months, comp_months, delisted)
    af.combine_crsp_comp_sf(paths)
    af.compound_overnight_intraday(paths)
    edit(_msf(paths)).write_parquet(paths.interim_dir / "__msf_world.parquet")
    before = _msf(paths)
    af.link_leads_at_crsp_end(paths)
    return before, _msf(paths)


def _leads(msf: pl.DataFrame, stock_id: int, eom: date) -> dict:
    return msf.filter(id=stock_id, eom=eom).select(LEADS).row(0, named=True)


class TestLinkLeads:
    def test_last_crsp_month_gets_the_compustat_leads(self, test_paths):
        _, msf = _build_msf(test_paths)
        for permno, comp_id in COMP_IDS.items():
            leads = _leads(msf, permno, FEB)
            assert leads["ret_exc_lead1m"] == pytest.approx(_ret(permno, MAR) + 0.5)
            following = msf.filter(id=comp_id, eom=MAR).row(0, named=True)
            for c in ("ret_exc", *OI_COLS):
                assert following[c] is not None
                assert leads[f"{c}_lead1m"] == following[c]

    def test_nothing_else_changes(self, test_paths):
        before, after = _build_msf(test_paths)
        changed = pl.col("id").is_in(list(COMP_IDS)) & (pl.col("eom") == FEB)
        pl.testing.assert_frame_equal(before.filter(~changed), after.filter(~changed))
        pl.testing.assert_frame_equal(before.drop(LEADS), after.drop(LEADS))
        assert before.filter(changed).select(LEADS).null_count().row(0) == (4,) * 5
        assert not (test_paths.interim_dir / "__msf_world_tmp.parquet").exists()

    def test_missing_lead_of_an_earlier_month_stays_null(self, test_paths):
        """A missing CRSP return before the last CRSP month is not filled from Compustat."""
        missing = pl.when(id=10001, eom=JAN).then(None).otherwise("ret_exc_lead1m")
        _, msf = _build_msf(test_paths, edit=lambda df: df.with_columns(ret_exc_lead1m=missing))
        assert _leads(msf, 10001, JAN)["ret_exc_lead1m"] is None
        assert _leads(msf, 10001, FEB)["ret_exc_lead1m"] is not None

    @pytest.mark.parametrize("permno", [DELISTED, GAP, NO_GVKEY])
    def test_stock_without_a_next_month_on_a_main_exchange_stays_null(self, test_paths, permno):
        """Moved to OTC, no Compustat row in the next month, and no gvkey."""
        _, msf = _build_msf(test_paths)
        assert set(_leads(msf, permno, FEB).values()) == {None}

    def test_delisted_stock_has_an_otc_return_to_leave_out(self, test_paths):
        _, msf = _build_msf(test_paths)
        assert _leads(msf, 100100601, FEB)["ret_exc_lead1m"] is not None

    def test_existing_lead_is_kept(self, test_paths):
        """A CRSP row that has a lead keeps it."""
        own = pl.when(id=10001, eom=FEB).then(0.123).otherwise("ret_exc_lead1m")
        _, msf = _build_msf(test_paths, edit=lambda df: df.with_columns(ret_exc_lead1m=own))
        assert _leads(msf, 10001, FEB)["ret_exc_lead1m"] == 0.123

    @pytest.mark.parametrize(
        ("crsp_months", "comp_months"),
        [(MONTHS[:2], MONTHS[:2]), (MONTHS, MONTHS), (MONTHS, MONTHS[:2])],
    )
    def test_file_is_not_rewritten_without_a_switch(self, test_paths, crsp_months, comp_months):
        """With END_DATE at the last CRSP month, the step does nothing."""
        before, after = _build_msf(test_paths, crsp_months, comp_months)
        pl.testing.assert_frame_equal(before, after)
        inode = (test_paths.interim_dir / "__msf_world.parquet").stat().st_ino
        af.link_leads_at_crsp_end(test_paths)
        assert (test_paths.interim_dir / "__msf_world.parquet").stat().st_ino == inode

    def test_two_permnos_with_one_gvkey_and_iid_add_no_rows(self, test_paths):
        """Both are main observations, so both get the return."""
        shared = pl.col("permno") == 10004
        before, after = _build_msf(
            test_paths,
            edit=lambda df: df.with_columns(
                gvkey=pl.when(shared).then(pl.lit("001001")).otherwise("gvkey"),
                iid=pl.when(shared).then(pl.lit("01")).otherwise("iid"),
            ),
        )
        assert after.height == before.height
        assert _leads(after, 10004, FEB) == _leads(after, 10001, FEB)

    def test_delisted_permno_does_not_affect_another_on_the_same_gvkey_and_iid(self, test_paths):
        shared = pl.col("permno") == 10004
        _, msf = _build_msf(
            test_paths,
            edit=lambda df: df.with_columns(
                gvkey=pl.when(shared).then(pl.lit("001001")).otherwise("gvkey"),
                iid=pl.when(shared).then(pl.lit("01")).otherwise("iid"),
            ),
            delisted={10004: FEB},
        )
        assert set(_leads(msf, 10004, FEB).values()) == {None}
        assert _leads(msf, 10001, FEB)["ret_exc_lead1m"] == pytest.approx(_ret(10001, MAR) + 0.5)


class TestCrspEndLinks:
    def test_ids_are_those_of_combine_crsp_comp_sf(self, test_paths):
        """The id formula gives each CRSP stock the id its own Compustat rows have."""
        _, msf = _build_msf(test_paths)
        links = af.crsp_end_links(msf.lazy(), FEB).collect()
        comp = msf.filter(source_crsp=0, eom=FEB).select("gvkey", "iid", comp_id="id")
        crsp = msf.filter(source_crsp=1, eom=FEB).select("gvkey", "iid", "eom", "permno", "me")
        expected = crsp.join(comp, on=["gvkey", "iid"]).select("eom", "comp_id", "permno", "me")
        assert expected.height == 6
        pl.testing.assert_frame_equal(links, expected, check_row_order=False)
        assert dict(links.select("permno", "comp_id").rows()).items() >= COMP_IDS.items()

    def test_crsp_end(self):
        def end(rows):
            schema = {"eom": pl.Date, "source_crsp": pl.Int32}
            return af._crsp_end(pl.DataFrame(rows, schema=schema, orient="row").lazy())

        assert end([(JAN, 1), (FEB, 1), (FEB, 0), (MAR, 0)]) == FEB
        assert end([(FEB, 1), (FEB, 0)]) is None
        assert end([(JAN, 0), (FEB, 1)]) is None
        assert end([(FEB, 0), (MAR, 0)]) is None
        assert end([]) is None


CHARS = ["char_a"]


def _publish(paths: DataPaths, edit_daily=lambda df: df) -> None:
    """Write the characteristics and daily return files from the linked monthly file."""
    af.setup_folder_structure(paths)
    interim = paths.interim_dir
    _msf(paths).with_columns(
        size_grp=pl.lit("large"),
        gics=pl.lit("10101010"),
        ff49=pl.lit(1),
        char_a=pl.col("me"),
    ).write_parquet(interim / "world_data.parquet")
    dsf = pl.read_parquet(interim / "world_dsf.parquet").with_columns(ret_exc_wins="ret_exc")
    edit_daily(dsf).write_parquet(interim / "world_dsf.parquet")
    af.filter_world(paths)
    af.filter_dsf(paths)
    af.save_main_data(paths)
    af.save_daily_ret(paths)


def _portfolios(paths: DataPaths, bound: float = 9.0, excntry: str = "USA", **kwargs) -> dict:
    cutoffs = pl.DataFrame(
        {"eom": MONTHS, "ret_exc_0_1": [-bound] * 4, "ret_exc_99_9": [bound] * 4}
    )
    return af.portfolios(
        paths,
        excntry,
        CHARS,
        pfs=2,
        bps="non_mc",
        bp_min_n=1,
        nyse_size_cutoffs=pl.DataFrame({"eom": MONTHS, "nyse_p80": [1e12] * 4}),
        ret_cutoffs=cutoffs.with_columns(
            eom_lag1=pl.col("eom").dt.month_start().dt.offset_by("-1d")
        ),
        ret_cutoffs_daily=cutoffs,
        **{"daily_pf": True, "daily_oi_cols": ["ret_intraday"], **kwargs},
    )


def _month(df: pl.DataFrame, col: str, eom: date) -> pl.DataFrame:
    return df.filter(pl.col(col).dt.month_end() == eom).sort(col)


# The stocks of the last CRSP month with a return in March: four that switch, two Compustat-only
STOCKS = [*COMP_IDS, 11, 12]
MEAN = sum(_ret(s, MAR) + 0.5 for s in STOCKS) / 6


class TestPublishedFiles:
    def test_me_lag1_comes_from_the_crsp_row(self, test_paths):
        _build_msf(test_paths)
        _publish(test_paths)
        chars = pl.read_parquet(test_paths.processed_dir / "characteristics" / "USA.parquet")
        me_lag1 = {(r["id"], r["eom"]): r["me_lag1"] for r in chars.iter_rows(named=True)}
        for permno, comp_id in COMP_IDS.items():
            assert me_lag1[permno, JAN] is None
            assert me_lag1[permno, FEB] == permno
            assert me_lag1[comp_id, MAR] == permno
            assert me_lag1[comp_id, APR] == permno + 0.5
        assert me_lag1[100100901, MAR] == 12.5
        # First Compustat main row two months after the last CRSP month
        assert me_lag1[100100701, APR] is None
        assert "me_crsp" not in chars.columns

    def test_me_lag1_with_two_permnos_on_one_compustat_id(self, test_paths):
        """The larger one is used, and no row is added."""
        shared = pl.col("permno") == 10004
        _build_msf(
            test_paths,
            edit=lambda df: df.with_columns(
                gvkey=pl.when(shared).then(pl.lit("001001")).otherwise("gvkey"),
                iid=pl.when(shared).then(pl.lit("01")).otherwise("iid"),
            ),
        )
        _publish(test_paths)
        chars = pl.read_parquet(test_paths.processed_dir / "characteristics" / "USA.parquet")
        assert chars.filter(id=100100101, eom=MAR)["me_lag1"].to_list() == [10004.0]
        daily = _portfolios(test_paths)["gics_daily"]
        assert _month(daily, "date", MAR)["n"].to_list() == [6, 6]

    @staticmethod
    def _save_main_data(paths: DataPaths, rows: pl.DataFrame) -> pl.DataFrame:
        af.setup_folder_structure(paths)
        rows.write_parquet(paths.interim_dir / "world_data_output.parquet")
        af.save_main_data(paths)
        return pl.read_parquet(paths.interim_dir / "world_data_output.parquet")

    def test_row_order_is_kept(self, test_paths):
        """The join that adds the CRSP row's me keeps the file sorted by id and month."""
        n = 20_000
        stocks = pl.select(number=pl.int_range(n))
        gvkey = pl.col("number").cast(pl.Utf8).str.zfill(6)
        crsp = stocks.select(
            pl.lit(1).alias("source_crsp"), gvkey.alias("gvkey"), id=pl.col("number") + 10_000
        ).join(pl.DataFrame({"eom": [JAN, FEB]}), how="cross")
        comp = stocks.select(
            pl.lit(0).alias("source_crsp"),
            gvkey.alias("gvkey"),
            id=pl.concat_str(pl.lit("1"), gvkey, pl.lit("01")).cast(pl.Int64),
        ).join(pl.DataFrame({"eom": [MAR, APR]}), how="cross")
        rows = pl.concat([crsp, comp]).with_columns(
            excntry=pl.lit("USA"), iid=pl.lit("01"), me=pl.col("id").cast(pl.Float64)
        )
        out = self._save_main_data(test_paths, rows.sample(fraction=1.0, shuffle=True, seed=1))
        pl.testing.assert_frame_equal(out, out.sort("id", "eom"))
        assert out.filter(eom=MAR)["me_lag1"].to_list() == [10_000.0 + i for i in range(n)]

    def test_own_previous_month_comes_first(self, test_paths):
        """A Compustat row that has a previous month of its own keeps that me_lag1."""
        rows = pl.DataFrame(
            {
                "id": [10001, 100100101, 100100101],
                "eom": [FEB, FEB, MAR],
                "source_crsp": [1, 0, 0],
                "gvkey": ["001001"] * 3,
                "iid": ["01"] * 3,
                "me": [1.0, 2.0, 3.0],
                "excntry": ["USA"] * 3,
            }
        )
        out = self._save_main_data(test_paths, rows)
        assert out.filter(id=100100101, eom=MAR)["me_lag1"].to_list() == [2.0]


class TestPortfolios:
    def test_returns_across_the_switch(self, test_paths):
        """From combine_crsp_comp_sf to monthly and daily portfolio and industry returns."""
        _build_msf(test_paths)
        _publish(test_paths)
        out = _portfolios(test_paths)

        for name in ("gics_returns", "ff49_returns"):
            (row,) = _month(out[name], "eom", MAR).iter_rows(named=True)
            assert row["n"] == 6
            assert row["ret_ew"] == pytest.approx(MEAN)
        assert _month(out["pf_returns"], "eom", MAR)["n"].sum() == 6
        for name in ("gics_daily", "ff49_daily"):
            days = _month(out[name], "date", MAR)
            assert days["n"].to_list() == [6, 6]
            assert days["ret_ew"].to_list() == pytest.approx([MEAN / 2 + 0.01, MEAN / 2 + 0.02])
        for name in ("pf_daily", "pf_daily_ret_intraday"):
            days = _month(out[name], "date", MAR).group_by("date").agg(pl.col("n").sum())
            assert days["n"].to_list() == [6, 6]
        # The months before and after do not depend on the switch
        assert _month(out["gics_daily"], "date", FEB)["n"].to_list() == [9, 9]
        assert _month(out["gics_daily"], "date", APR)["n"].to_list() == [6, 6]

    @pytest.mark.parametrize("flag", [{"primary_sec": 0}, {"tpci": "F"}])
    def test_stock_that_compustat_does_not_mark_as_main(self, test_paths, flag):
        """
        A second share class, or a stock that is not common in Compustat. Its daily rows are not
        published after CRSP, so it must leave the monthly returns too.
        """
        _write_inputs(test_paths, MONTHS[:2], MONTHS)
        for name in ("comp_msf", "comp_dsf"):
            path = test_paths.interim_dir / f"{name}.parquet"
            stock = pl.col("gvkey") == "001002"
            pl.read_parquet(path).with_columns(
                pl.when(stock).then(pl.lit(v)).otherwise(c).alias(c) for c, v in flag.items()
            ).write_parquet(path)
        af.combine_crsp_comp_sf(test_paths)
        af.compound_overnight_intraday(test_paths)
        af.link_leads_at_crsp_end(test_paths)
        assert set(_leads(_msf(test_paths), 10002, FEB).values()) == {None}
        _publish(test_paths)
        out = _portfolios(test_paths)

        mean = sum(_ret(s, MAR) + 0.5 for s in STOCKS if s != 10002) / 5
        (row,) = _month(out["gics_returns"], "eom", MAR).iter_rows(named=True)
        assert (row["n"], row["ret_ew"]) == (5, pytest.approx(mean))
        days = _month(out["gics_daily"], "date", MAR)
        assert days["n"].to_list() == [5, 5]
        assert days["ret_ew"].to_list() == pytest.approx([mean / 2 + 0.01, mean / 2 + 0.02])

    @pytest.mark.parametrize(
        ("delisting_date", "leaves"),
        [
            (date(2026, 1, 30), False),
            (date(2026, 2, 2), True),
            (date(2026, 2, 27), True),
            (date(2026, 3, 2), False),
        ],
    )
    def test_stock_delisted_in_the_last_crsp_month(self, test_paths, delisting_date, leaves):
        """It leaves the monthly and the daily returns, although Compustat still follows it."""
        _, msf = _build_msf(test_paths, delisted={10001: delisting_date})
        assert (set(_leads(msf, 10001, FEB).values()) == {None}) == leaves
        assert _leads(msf, 100100101, FEB)["ret_exc_lead1m"] is not None
        _publish(test_paths)
        out = _portfolios(test_paths)

        stocks = [s for s in STOCKS if not (leaves and s == 10001)]
        mean = sum(_ret(s, MAR) + 0.5 for s in stocks) / len(stocks)
        (row,) = _month(out["gics_returns"], "eom", MAR).iter_rows(named=True)
        assert (row["n"], row["ret_ew"]) == (len(stocks), pytest.approx(mean))
        for name in ("gics_daily", "pf_daily"):
            days = _month(out[name], "date", MAR).group_by("date").agg(pl.col("n").sum())
            assert days["n"].to_list() == [len(stocks)] * 2

    def test_crsp_daily_rows_past_the_last_monthly_row_are_not_counted_twice(self, test_paths):
        """CRSP daily rows without a monthly row have no obs_main, so they are filtered out."""
        _write_inputs(test_paths, MONTHS[:3], MONTHS)
        crsp_msf = test_paths.interim_dir / "crsp_msf.parquet"
        pl.read_parquet(crsp_msf).filter(pl.col("date") <= FEB).write_parquet(crsp_msf)
        af.combine_crsp_comp_sf(test_paths)
        af.compound_overnight_intraday(test_paths)
        af.link_leads_at_crsp_end(test_paths)
        dsf = pl.read_parquet(test_paths.interim_dir / "world_dsf.parquet")
        assert dsf.filter(id=10001, eom=MAR).height == 2
        _publish(test_paths)
        days = _month(_portfolios(test_paths)["gics_daily"], "date", MAR)
        assert days["n"].to_list() == [6, 6]
        assert days["ret_ew"].to_list() == pytest.approx([MEAN / 2 + 0.01, MEAN / 2 + 0.02])

    @pytest.mark.parametrize("sign", [1, -1])
    def test_last_crsp_month_is_winsorized_as_compustat(self, test_paths, sign):
        def flip(df: pl.DataFrame) -> pl.DataFrame:
            return df.with_columns(pl.col("ret_exc_lead1m", "ret_exc") * sign)

        _build_msf(test_paths, edit=flip)
        _publish(test_paths, lambda df: df.with_columns(pl.col("ret_exc") * sign))
        out = _portfolios(test_paths, bound=0.01)
        monthly = out["gics_returns"]
        assert _month(monthly, "eom", MAR)["n"].to_list() == [6]
        assert _month(monthly, "eom", MAR)["ret_ew"].to_list() == pytest.approx([sign * 0.01])
        # February's returns are CRSP returns for 7 of 9 stocks, and those are not winsorized
        crsp = sum(_ret(p, FEB) for p in CRSP_STOCKS)
        expected = sign * (crsp + 2 * 0.01) / 9
        assert _month(monthly, "eom", FEB)["ret_ew"].to_list() == pytest.approx([expected])
        days = _month(out["gics_daily"], "date", MAR)
        assert days["ret_ew"].to_list() == pytest.approx([sign * 0.01] * 2)

    def test_crsp_only_source_ends_with_crsp(self, test_paths):
        _build_msf(test_paths)
        _publish(test_paths)
        out = _portfolios(test_paths, source=["CRSP"])
        assert out["gics_returns"]["eom"].to_list() == [FEB]
        assert out["gics_returns"]["n"].to_list() == [7]

    def test_without_daily_returns(self, test_paths):
        _build_msf(test_paths)
        _publish(test_paths)
        out = _portfolios(test_paths, daily_pf=False, daily_oi_cols=None)
        assert _month(out["gics_returns"], "eom", MAR)["n"].to_list() == [6]
        assert "gics_daily" not in out

    def test_compustat_only_source_has_only_compustat_rows(self, test_paths):
        _build_msf(test_paths)
        _publish(test_paths)
        monthly = _portfolios(test_paths, source=["COMPUSTAT"])["gics_returns"].sort("eom")
        assert monthly["n"].to_list() == [2, 2, 6]

    def test_country_without_crsp(self, test_paths):
        _build_msf(test_paths)
        msf = (
            _msf(test_paths)
            .filter(source_crsp=0)
            .with_columns(excntry=pl.lit("GBR"), obs_main=pl.lit(1))
        )
        msf.write_parquet(test_paths.interim_dir / "__msf_world.parquet")
        _publish(
            test_paths,
            lambda df: df.filter(source_crsp=0).with_columns(
                excntry=pl.lit("GBR"), obs_main=pl.lit(1)
            ),
        )
        days = _portfolios(test_paths, excntry="GBR")["gics_daily"]
        assert _month(days, "date", MAR)["n"].to_list() == [6, 6]


class TestApFactors:
    N = 40

    def _run(self, tmp_path, *, crsp_end: date | None, gap_id: int | None = None) -> pl.DataFrame:
        """Monthly factors of ``N`` stocks that CRSP covers through ``crsp_end``.

        Compustat has every month; its rows have obs_main = 0 while CRSP covers the stock.
        """
        rows = []
        for i in range(self.N):
            for m, eom in enumerate(MONTHS):
                in_crsp = crsp_end is not None and eom <= crsp_end
                common = {
                    "excntry": "USA",
                    "eom": eom,
                    "date": eom,
                    "ret_exc": ((i * 7 + m) % 11) / 100,
                    "ret_lag_dif": 1,
                    "exch_main": 1,
                    "common": 1,
                    "primary_sec": 1,
                    "comp_exchg": 11,
                    "size_grp": "large" if i % 2 else "small",
                    "me": 100.0 + i,
                    "be_me": float((i * 13) % self.N),
                    "at_gr1": float((i * 17) % self.N),
                    "niq_be": float((i * 23) % self.N),
                }
                if in_crsp:
                    crsp = {"id": 10001 + i, "source_crsp": 1, "crsp_nyse": 1, "obs_main": 1}
                    rows.append({**common, **crsp})
                comp = {"id": 100100001 + i, "source_crsp": 0, "crsp_nyse": 0}
                rows.append({**common, **comp, "obs_main": 0 if in_crsp else 1})
        data = pl.DataFrame(rows)
        if gap_id is not None:
            data = data.filter(~((pl.col("id") == gap_id) & (pl.col("eom") == FEB)))
            # Another stock is not a main observation in the first month after CRSP
            other = (pl.col("id") == gap_id + 1) & (pl.col("eom") == MAR)
            data = data.with_columns(obs_main=pl.when(other).then(0).otherwise("obs_main"))
        data.write_parquet(tmp_path / "sf.parquet")
        pl.DataFrame(
            {"excntry": ["USA"] * 4, "eom": MONTHS, "mkt_vw_exc": [0.01] * 4}
        ).write_parquet(tmp_path / "mkt.parquet")
        args = [tmp_path / f"{f}.parquet" for f in ("sf", "sf", "mkt")]
        out = tmp_path / "out.parquet"
        af.ap_factors(DataPaths(base_dir=tmp_path), out, "m", *args, 10, 3)
        return pl.read_parquet(out).sort("eom")

    def test_first_month_after_crsp_equals_the_factors_without_a_switch(self, tmp_path):
        """The returns and characteristics are equal in both sources, so the factors are too."""
        factors = ["hml", "smb_ff", "inv", "roe", "smb_hxz"]
        switch = self._run(tmp_path, crsp_end=FEB)
        reference = self._run(tmp_path, crsp_end=None)
        assert switch.filter(eom=MAR).select(factors).null_count().row(0) == (0,) * 5
        pl.testing.assert_frame_equal(switch, reference)

    def test_non_main_rows_of_other_months_stay_out(self, tmp_path, monkeypatch):
        """Only the first month after CRSP accepts a stock whose lagged obs_main is 0."""
        seen = []

        def record(char, min_bp, min_pf, date_col, data, sf):
            seen.append(data.select("id", "eom", "source_crsp", "obs_main_l").collect())
            raise StopIteration

        monkeypatch.setattr(af, "sort_ff_style", record)
        with pytest.raises(StopIteration):
            self._run(tmp_path, crsp_end=FEB, gap_id=100100001)
        (base,) = seen
        n = self.N
        counts = base.group_by("eom", "source_crsp").len().sort("eom", "source_crsp")
        # The stock without a February Compustat row has no lag in March, and the stock that is
        # not a main observation in March is left out in April
        assert counts.rows() == [(FEB, 1, n), (MAR, 0, n - 1), (APR, 0, n - 1)]


def test_pipeline_links_the_leads_before_the_monthly_file_is_read(monkeypatch, tmp_path):
    """run_pipeline calls the step after the leads are computed and before anything copies them."""
    calls = []
    for name, obj in vars(main).copy().items():
        if callable(obj) and getattr(obj, "__module__", None) == af.__name__:
            monkeypatch.setattr(main, name, lambda *a, _name=name, **k: calls.append(_name))
    monkeypatch.setattr(main, "get_wrds_credentials", MagicMock())
    main.run_pipeline(output_dir=tmp_path)
    assert calls.count("link_leads_at_crsp_end") == 1
    i = calls.index("link_leads_at_crsp_end")
    assert calls[i - 1] == "compound_overnight_intraday"
    assert calls.index("merge_industry_to_world_msf") > i
