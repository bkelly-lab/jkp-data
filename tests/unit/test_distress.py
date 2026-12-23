"""Tests for the Campbell-Hilscher-Szilagyi distress score (compute_distress and its helpers)."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from jkp.data import aux_functions as af
from jkp.data.config import DISTRESS_BETAS, DISTRESS_DECAY, DISTRESS_MIN_STOCKS
from jkp.data.paths import DataPaths

pytestmark = pytest.mark.unit


def _eom(y: int, m: int) -> date:
    return pl.select(pl.date(y, m, 1).dt.month_end()).item()


def _report(**kw: float | None) -> pl.LazyFrame:
    base = {
        "lt": 200.0,
        "che": 20.0,
        "me_fiscal": 100.0,
        "nix_qtr": 4.0,
        "nix_x": 12.0,
        "seq_x": 50.0,
        "txditc_x": 15.0,
        "pstk_x": 5.0,
    }
    base.update(kw)
    return pl.LazyFrame(
        {k: [v] for k, v in base.items()}, schema=dict.fromkeys(base, pl.Float64)
    ).with_columns(datadate=pl.lit(date(1990, 12, 31)))


class TestAccountingInputs:
    def test_quarterly_ratios(self) -> None:
        out = af.add_distress_acc_inputs(_report(), quarterly=True).collect().row(0, named=True)
        # BE = 50 + 15 - 5 = 60; adjusted = 60 + 0.1 * (100 - 60) = 64; MTA = 300.
        assert out["chs_nimta"] == pytest.approx(4 / 300)
        assert out["chs_tlmta"] == pytest.approx(200 / 300)
        assert out["chs_cashmta"] == pytest.approx(20 / 300)
        assert out["chs_mb"] == pytest.approx(100 / 64)

    def test_annual_uses_a_quarter_of_nix(self) -> None:
        out = af.add_distress_acc_inputs(_report(), quarterly=False).collect()
        assert out["chs_nimta"].item() == pytest.approx(3 / 300)

    def test_missing_pstk_and_txditc_count_as_zero(self) -> None:
        out = af.add_distress_acc_inputs(_report(txditc_x=None, pstk_x=None), quarterly=True)
        # BE = 50; adjusted = 50 + 0.1 * (100 - 50) = 55
        assert out.collect()["chs_mb"].item() == pytest.approx(100 / 55)

    def test_no_deferred_taxes_from_1993(self) -> None:
        df = _report().with_columns(datadate=pl.lit(date(1993, 12, 31)))
        # BE = 50 - 5 = 45; adjusted = 45 + 0.1 * (100 - 45) = 50.5
        out = af.add_distress_acc_inputs(df, quarterly=True).collect()
        assert out["chs_mb"].item() == pytest.approx(100 / 50.5)

    def test_negative_adjusted_book_equity_is_floored(self) -> None:
        out = af.add_distress_acc_inputs(_report(seq_x=-500.0), quarterly=True).collect()
        assert out["chs_mb"].item() == pytest.approx(100 / 0.001)


def _msf(rows: list[tuple]) -> pl.LazyFrame:
    return pl.LazyFrame(
        rows,
        schema={
            "id": pl.Int64,
            "gvkey": pl.Utf8,
            "excntry": pl.Utf8,
            "eom": pl.Date,
            "me": pl.Float64,
            "prc": pl.Float64,
            "ret": pl.Float64,
            "ret_lag_dif": pl.Int64,
        },
        orient="row",
    ).with_columns(primary_sec=1, common=1, exch_main=1, obs_main=1)


class TestMarketPanel:
    def test_inputs_are_lagged_one_month(self) -> None:
        msf = _msf(
            [
                (1, "A", "USA", _eom(2000, 1), 30.0, 20.0, 0.10, 1),
                (1, "A", "USA", _eom(2000, 2), 30.0, 10.0, 0.00, 1),
                (2, "B", "USA", _eom(2000, 1), 70.0, 5.0, 0.00, 1),
                (1, "A", "USA", _eom(2000, 4), 30.0, 10.0, 0.00, 1),
            ]
        )
        sp500 = pl.LazyFrame(
            {"caldt": [date(2000, m, 28) for m in (1, 2, 4)], "sprtrn": 0.05, "totval": 1e5}
        )
        out = af._distress_market_inputs(msf, sp500).collect().filter(pl.col("gvkey") == "A")
        feb, apr = out.row(1, named=True), out.row(2, named=True)
        assert feb["EXRET"] == pytest.approx(pl.Series([1.1]).log()[0] - pl.Series([1.05]).log()[0])
        assert feb["RSIZE"] == pytest.approx(pl.Series([0.3]).log()[0])  # 30e3 / 1e5
        assert feb["PRICE"] == pytest.approx(pl.Series([15.0]).log()[0])  # capped at 15
        assert apr["EXRET"] is None  # March is missing


class TestSigma:
    def test_three_prior_months_only(self) -> None:
        rows = [
            (1, _eom(2000, m), r) for m, r in [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4), (5, 9.0)]
        ]
        dsf = pl.LazyFrame(rows, schema=["id", "eom", "ret"], orient="row").with_columns(
            primary_sec=1, common=1, exch_main=1, obs_main=1
        )
        out = af._distress_sigma(dsf).collect().filter(pl.col("eom") == _eom(2000, 5))
        assert out["SIGMA"].item() == pytest.approx((252 / 3 * (0.04 + 0.09 + 0.16)) ** 0.5)


def _panel(rows: list[tuple], months: list[date]) -> pl.DataFrame:
    """Market panel with accounting inputs: rows are (gvkey, us, base, NIMTA, MB) held
    constant over `months`; the other inputs are constant across firms."""
    return pl.DataFrame(
        [
            {
                "gvkey": g,
                "id": int(g),
                "us_rule": us,
                "own_rule": base,
                "excntry": "DEU",
                "eom": m,
                "EXRET": 0.01,
                "RSIZE": -5.0,
                "PRICE": 1.0,
                "NIMTA": nimta,
                "TLMTA": 0.5,
                "CASHMTA": 0.1,
                "MB": mb,
                "datadate": date(1999, 12, 31),
                "stale": False,
            }
            for g, us, base, nimta, mb in rows
            for m in months
        ]
    )


class TestInputs:
    def test_nimtaavg_weights(self) -> None:
        df = pl.DataFrame(
            {
                "gvkey": "A",
                "us_rule": False,
                "eom": [_eom(2000, m) for m in range(1, 11)],
                "NIMTA": [float(m) for m in range(1, 11)],
            }
        )
        scale = (1 - DISTRESS_DECAY**3) / (1 - DISTRESS_DECAY**12)
        out = df.with_columns(x=af._distress_decayed_average("NIMTA", [0, 3, 6, 9], scale))["x"]
        expected = scale * (10 + 7 * DISTRESS_DECAY + 4 * DISTRESS_DECAY**2 + DISTRESS_DECAY**3)
        assert out[-1] == pytest.approx(expected)
        assert out[-2] is None  # needs nine months of history

    def test_averages_and_lags_run_within_a_rule(self) -> None:
        # Firm A under both rules, with different NIMTA and MB per rule.
        months = [_eom(2000, m) for m in range(1, 13)]
        n = DISTRESS_MIN_STOCKS
        rows = [("1", True, True, 0.1, 2.0), ("1", False, False, 0.3, 4.0)] + [
            (f"{g}", False, True, 0.2, 3.0) for g in range(2, n + 1)
        ]
        panel = _panel(rows, months)
        sigma = panel.select("id", "eom", SIGMA=pl.lit(0.3)).unique()
        out = af._distress_inputs(panel, sigma).filter(pl.col("eom") == months[-1])
        by_rule = {r["us_rule"]: r for r in out.filter(pl.col("gvkey") == "1").to_dicts()}
        assert by_rule[True]["MB"] == 2.0
        assert by_rule[False]["MB"] == 4.0
        assert by_rule[True]["NIMTAAVG"] != pytest.approx(by_rule[False]["NIMTAAVG"])

    def test_cross_sectional_fills_use_base_rows_only(self) -> None:
        # Firm "1" has no NIMTA; its fill is the mean over base rows. The non-base duplicate of
        # firm "2" (NIMTA 99) must not move that mean.
        months = [_eom(2000, m) for m in range(1, 13)]
        n = DISTRESS_MIN_STOCKS
        rows = [("1", False, True, None, 2.0), ("2", True, False, 99.0, 2.0)] + [
            (f"{g}", False, True, 0.2, 2.0) for g in range(2, n + 2)
        ]
        panel = _panel(rows, months)
        sigma = panel.select("id", "eom", SIGMA=pl.lit(0.3)).unique()
        out = af._distress_inputs(panel, sigma).filter(
            (pl.col("gvkey") == "1") & (pl.col("eom") == months[-1])
        )
        assert out["NIMTAAVG"].item() is not None
        scale = (1 - DISTRESS_DECAY**3) / (1 - DISTRESS_DECAY**12)
        weights = sum(DISTRESS_DECAY**j for j in range(4))
        assert out["NIMTAAVG"].item() == pytest.approx(scale * weights * 0.2)


class TestScore:
    def _inputs(self, n: int, extra_nonbase: int = 0) -> pl.DataFrame:
        cols = ["NIMTAAVG", "TLMTA", "EXRETAVG", "SIGMA", "RSIZE", "CASHMTA", "MB", "PRICE"]
        total = n + extra_nonbase
        return pl.DataFrame(
            {
                "gvkey": [str(i) for i in range(total)],
                "id": list(range(total)),
                "us_rule": False,
                "datadate": date(1999, 12, 31),
                "stale": False,
                "own_rule": [i < n for i in range(total)],
                "excntry": "DEU",
                "eom": _eom(2000, 1),
            }
            | {c: [float(i) for i in range(total)] for c in cols}
        )

    def test_winsorized_linear_score(self) -> None:
        n = 40
        out = af._distress_score(self._inputs(n)).sort("gvkey")
        top = out.filter(pl.col("gvkey") == str(n - 1))["distress"].item()
        # The equiprobable 0.95 quantile of 0..39 is 37; PRICE is not winsorized.
        hi = 37.0
        wins = sum(DISTRESS_BETAS[c] for c in DISTRESS_BETAS if c not in ("intercept", "PRICE"))
        expected = DISTRESS_BETAS["intercept"] + wins * hi + DISTRESS_BETAS["PRICE"] * (n - 1)
        assert top == pytest.approx(expected, rel=1e-3)

    def test_too_few_stocks_get_no_score(self) -> None:
        assert af._distress_score(self._inputs(DISTRESS_MIN_STOCKS - 1)).height == 0

    def test_non_base_rows_do_not_count_toward_bounds(self) -> None:
        # 9 base rows plus non-base rows: the base count is still below the minimum.
        assert (
            af._distress_score(self._inputs(DISTRESS_MIN_STOCKS - 1, extra_nonbase=5)).height == 0
        )

    def test_non_base_rows_are_scored_but_do_not_move_bounds(self) -> None:
        n = 40
        alone = af._distress_score(self._inputs(n)).sort("gvkey")
        # Outliers appended as non-base rows get a score and leave the base firms' scores alone.
        with_extra = af._distress_score(self._inputs(n, extra_nonbase=3)).sort("gvkey")
        assert with_extra.height == n + 3
        assert with_extra.filter(pl.col("gvkey").is_in([str(i) for i in range(n)]))[
            "distress"
        ].to_list() == pytest.approx(alone["distress"].to_list())


FLAGS = {"primary_sec": 1, "common": 1, "exch_main": 1, "obs_main": 1}
QUARTERS = pl.date_range(date(1998, 12, 31), date(2001, 9, 30), "3mo", eager=True).dt.month_end()
SCORED = _eom(2001, 8)


def _stage_distress(
    paths: DataPaths, with_deu_listing: bool, global_filer: bool = False, g_crsp: bool = False
) -> None:
    """Stage a small world for compute_distress.

    Ten US firms 0-9, firm X with a US primary security (id 100) and optionally a non-primary
    German security (id 101), and firm Y (id 11) whose reports stop after 1999-12-31 and resume
    with 2001-03-31. Quarterly reports are Compustat NA with rdq 45 days after the quarter end.
    X has one extra annual report, fiscal year ending 2001-04-30, announced 2001-05-20 with an
    extreme total-liabilities ratio. The US rule ignores it (annual), the ex-US rule uses it.
    With global_filer, X's annual report is from Compustat Global and firm G (id 12, a US
    security, in CRSP only with g_crsp) reports only to Compustat Global, so the US rule has
    nothing for G.
    """
    interim = paths.interim_dir
    months = pl.date_range(date(1998, 1, 31), date(2001, 12, 31), "1mo", eager=True).dt.month_end()
    firms = {f"{g}": g for g in range(10)} | {"X": 100, "Y": 11}
    if global_filer:
        firms["G"] = 12

    msf_rows, dsf_rows = [], []
    for gvkey, sid in firms.items():
        k = sid % 10
        for i, m in enumerate(months):
            ret = 0.01 * ((k + i) % 7 - 3)
            msf_rows.append(
                {"id": sid, "gvkey": gvkey, "excntry": "USA", "eom": m, "me": 100.0 + 50 * k,
                 "prc": 10.0 + k, "ret": ret, "ret_lag_dif": 1, **FLAGS,
                 "source_crsp": int(gvkey != "G" or g_crsp)}
            )  # fmt: skip
            dsf_rows.append({"id": sid, "eom": m, "ret": ret, **FLAGS})
            if gvkey == "X" and with_deu_listing:
                msf_rows.append(
                    {"id": 101, "gvkey": "X", "excntry": "DEU", "eom": m, "me": 20.0,
                     "prc": 5.0, "ret": ret, "ret_lag_dif": 1, **FLAGS, "primary_sec": 0,
                     "source_crsp": 0}
                )  # fmt: skip
    pl.DataFrame(msf_rows).write_parquet(interim / "world_msf.parquet")
    pl.DataFrame(dsf_rows).write_parquet(interim / "world_dsf.parquet")
    pl.DataFrame({"caldt": months, "sprtrn": 0.005, "totval": 1.0e7}).write_parquet(
        paths.raw_tables_dir / "crsp_a_indexes_msp500.parquet"
    )

    def report(gvkey: str, datadate: date, tlmta: float | None = None) -> dict:
        k = firms[gvkey] % 10
        return {
            "gvkey": gvkey,
            "datadate": datadate,
            "public_date": datadate + timedelta(days=60),
            "source": "GLOBAL" if gvkey == "G" else "NA",
            "nimta": 0.01 + 0.002 * k,
            "tlmta": 0.1 + 0.08 * k if tlmta is None else tlmta,
            "cashmta": 0.05 + 0.01 * k,
            "mb": 1.0 + 0.2 * k,
        }

    quarterly = [
        report(g, q)
        for g in firms
        for q in QUARTERS
        if not (g == "Y" and date(2000, 3, 31) <= q <= date(2000, 12, 31))
    ]
    annual = [report("X", date(2001, 4, 30), tlmta=5.0)]
    if global_filer:
        annual[0]["source"] = "GLOBAL"

    def chars(rows: list[dict], suffix: str) -> pl.DataFrame:
        return pl.DataFrame(rows).select(
            "gvkey",
            "datadate",
            "public_date",
            "source",
            **{f"chs_{n}{suffix}": n for n in ("nimta", "tlmta", "cashmta", "mb")},
        )

    chars(quarterly, "_qitem").write_parquet(interim / "qchars_world.parquet")
    chars(annual, "").write_parquet(interim / "achars_world.parquet")
    dates = pl.DataFrame(
        {
            "gvkey": [r["gvkey"] for r in quarterly] + ["X"],
            "datadate": [r["datadate"] for r in quarterly] + [date(2001, 4, 30)],
            "rdq": [r["datadate"] + timedelta(days=45) for r in quarterly] + [date(2001, 5, 20)],
        }
    )
    dates.write_parquet(interim / "announcement_dates.parquet")
    dates.filter(pl.col("datadate").is_in(QUARTERS)).with_columns(
        source=pl.when(pl.col("gvkey") == "G").then(pl.lit("GLOBAL")).otherwise(pl.lit("NA"))
    ).write_parquet(interim / "acc_std_qtr.parquet")


def _run_distress(
    paths: DataPaths, with_deu_listing: bool, global_filer: bool = False, g_crsp: bool = False
) -> pl.DataFrame:
    _stage_distress(paths, with_deu_listing, global_filer, g_crsp)
    af.compute_distress(paths)
    return pl.read_parquet(paths.interim_dir / "distress.parquet")


class TestChsDistress:
    def test_us_security_of_a_global_filer_takes_the_ex_us_score(
        self, test_paths: DataPaths
    ) -> None:
        out = _run_distress(test_paths, with_deu_listing=False, global_filer=True)
        g = out.filter((pl.col("id") == 12) & (pl.col("eom") == SCORED))
        # G has no Compustat NA quarterly report, so the US rule gives nothing; it falls back.
        assert g.height == 1
        assert g["distress_market_id"][0] == 12

    def test_crsp_security_of_a_global_filer_does_not_fall_back(
        self, test_paths: DataPaths
    ) -> None:
        out = _run_distress(test_paths, with_deu_listing=False, global_filer=True, g_crsp=True)
        assert out.filter(pl.col("id") == 12).is_empty()

    def test_existing_us_score_is_not_replaced_by_the_fallback(self, test_paths: DataPaths) -> None:
        out = _run_distress(test_paths, with_deu_listing=False, global_filer=True)
        x = out.filter((pl.col("id") == 100) & (pl.col("eom") == SCORED)).row(0, named=True)
        # X's ex-US report in force is from Compustat Global, but it has a US-rule score.
        assert x["distress_datadate"] == date(2001, 3, 31)

    def test_security_takes_the_score_of_its_countrys_rule(self, test_paths: DataPaths) -> None:
        out = _run_distress(test_paths, with_deu_listing=True)
        at = out.filter(pl.col("eom") == SCORED)
        us = at.filter(pl.col("id") == 100).row(0, named=True)
        deu = at.filter(pl.col("id") == 101).row(0, named=True)
        # The US security takes the quarterly report in force, the German one the annual report.
        assert us["distress_datadate"] == date(2001, 3, 31)
        assert deu["distress_datadate"] == date(2001, 4, 30)
        # Both use the primary security's market data, and the extreme TLMTA raises the score.
        assert us["distress_market_id"] == deu["distress_market_id"] == 100
        assert deu["distress"] > us["distress"]

    def test_non_us_listing_leaves_other_securities_scores_unchanged(
        self, test_paths: DataPaths
    ) -> None:
        # The duplicate row of X under the ex-US rule is not a base row, so it must not enter
        # the cross-sectional fills and bounds of the US firms.
        with_deu = _run_distress(test_paths, with_deu_listing=True).filter(pl.col("id") != 101)
        without = _run_distress(test_paths, with_deu_listing=False)
        key = ["id", "eom"]
        a, b = with_deu.sort(key), without.sort(key)
        assert a.height == b.height > 0
        assert a["distress"].to_list() == pytest.approx(b["distress"].to_list())

    def test_stale_months_have_no_score(self, test_paths: DataPaths) -> None:
        out = _run_distress(test_paths, with_deu_listing=False)
        y = out.filter(pl.col("id") == 11)
        # Y's 1999-12-31 report is in force from March 2000, capped at June 2000.
        assert y.filter(pl.col("eom") == _eom(2000, 6)).height == 1
        assert y.filter(pl.col("eom").is_between(_eom(2000, 7), _eom(2001, 5))).height == 0
        assert out.filter((pl.col("id") == 5) & (pl.col("eom") == _eom(2000, 8))).height == 1
