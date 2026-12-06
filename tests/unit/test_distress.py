"""Tests for the Campbell-Hilscher-Szilagyi distress score (chs_distress and its helpers)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jkp.data import aux_functions as af
from jkp.data.config import DISTRESS_BETAS, DISTRESS_DECAY, DISTRESS_MIN_STOCKS

pytestmark = pytest.mark.unit


def _eom(y: int, m: int) -> date:
    return pl.select(pl.date(y, m, 1).dt.month_end()).item()


def _report(**kw: float | None) -> pl.LazyFrame:
    base = {
        "seq": 50.0,
        "ceq": 40.0,
        "pstk": 5.0,
        "at": 300.0,
        "lt": 200.0,
        "che": 20.0,
        "me_fiscal": 100.0,
        "nix_qtr": 4.0,
        "nix_x": 12.0,
    }
    base.update(kw)
    return pl.LazyFrame({k: [v] for k, v in base.items()}, schema=dict.fromkeys(base, pl.Float64))


class TestAccountingInputs:
    def test_quarterly_ratios(self) -> None:
        out = af.add_distress_acc_inputs(_report(), quarterly=True).collect().row(0, named=True)
        # BE = seq - pstk = 45; adjusted = 45 + 0.1 * (100 - 45) = 50.5; MTA = 300.
        assert out["chs_nimta"] == pytest.approx(4 / 300)
        assert out["chs_tlmta"] == pytest.approx(200 / 300)
        assert out["chs_cashmta"] == pytest.approx(20 / 300)
        assert out["chs_mb"] == pytest.approx(100 / 50.5)

    def test_annual_uses_a_quarter_of_nix(self) -> None:
        out = af.add_distress_acc_inputs(_report(), quarterly=False).collect()
        assert out["chs_nimta"].item() == pytest.approx(3 / 300)

    @pytest.mark.parametrize(
        ("kw", "be"),
        [
            ({"seq": None}, 40.0),  # ceq + pstk - pstk
            ({"seq": None, "ceq": None}, 95.0),  # at - lt - pstk
            ({"seq": None, "pstk": None}, 100.0),  # at - lt, pstk as 0
        ],
    )
    def test_book_equity_ladder(self, kw: dict[str, float | None], be: float) -> None:
        out = af.add_distress_acc_inputs(_report(**kw), quarterly=True).collect()
        assert out["chs_mb"].item() == pytest.approx(100 / (be + 0.1 * (100 - be)))

    def test_negative_adjusted_book_equity_is_floored(self) -> None:
        out = af.add_distress_acc_inputs(_report(seq=-500.0), quarterly=True).collect()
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
    ).with_columns(primary_sec=1, common=1, exch_main=1, obs_main=1, source_crsp=1)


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
        mkt = pl.LazyFrame(
            {"excntry": ["USA"] * 3, "eom": [_eom(2000, m) for m in (1, 2, 4)], "mkt_vw": 0.05}
        )
        out = af._distress_market_panel(msf, mkt).collect().filter(pl.col("gvkey") == "A")
        feb, apr = out.row(1, named=True), out.row(2, named=True)
        assert feb["EXRET"] == pytest.approx(pl.Series([1.1]).log()[0] - pl.Series([1.05]).log()[0])
        assert feb["RSIZE"] == pytest.approx(pl.Series([0.3]).log()[0])  # 30 / (30 + 70)
        assert feb["PRICE"] == pytest.approx(pl.Series([15.0]).log()[0])  # capped at 15
        assert apr["EXRET"] is None  # March is missing

    def test_us_uses_the_crsp_sample(self) -> None:
        msf = _msf(
            [
                (1, "A", "USA", _eom(2000, 1), 30.0, 20.0, 0.0, 1),
                (1, "A", "USA", _eom(2000, 2), 30.0, 20.0, 0.0, 1),
                (2, "A", "USA", _eom(2000, 2), 10.0, 20.0, 0.0, 1),  # second share class
                (3, "C", "USA", _eom(2000, 2), 60.0, 20.0, 0.0, 1),  # Compustat-only
            ]
        ).with_columns(
            primary_sec=pl.when(pl.col("id") == 2).then(0).otherwise(1),
            source_crsp=pl.when(pl.col("id") == 3).then(0).otherwise(1),
        )
        mkt = pl.LazyFrame(
            {"excntry": "USA", "eom": [_eom(2000, m) for m in (1, 2)], "mkt_vw": 0.0}
        )
        out = af._distress_market_panel(msf, mkt).collect()
        assert out["gvkey"].unique().to_list() == ["A"]
        # RSIZE is lagged: February's value is January's 30 / 30; check the total via March
        assert out.filter(pl.col("eom") == _eom(2000, 2))["RSIZE"].item() == pytest.approx(0.0)
        assert af._distress_market_panel(msf, mkt).collect().height == 2


class TestSigma:
    def test_three_prior_months_only(self) -> None:
        rows = [
            (1, _eom(2000, m), r) for m, r in [(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4), (5, 9.0)]
        ]
        dsf = pl.LazyFrame(rows, schema=["id", "eom", "ret"], orient="row").with_columns(
            excntry=pl.lit("USA"), primary_sec=1, common=1, exch_main=1, obs_main=1, source_crsp=1
        )
        out = af._distress_sigma(dsf).collect().filter(pl.col("eom") == _eom(2000, 5))
        assert out["SIGMA"].item() == pytest.approx((252 / 3 * (0.04 + 0.09 + 0.16)) ** 0.5)


def _acc(gvkey: str, eom: date, ann: float | None, qtr: float | None, dd_a: date, dd_q: date):
    return {
        "gvkey": gvkey,
        "eom": eom,
        "__dd_a": dd_a,
        "__dd_q": dd_q,
        **dict.fromkeys(af.distress_acc_inputs(), ann),
        **{f"__q_{i}": qtr for i in af.distress_acc_inputs()},
    }


class TestInputs:
    def _run(self, excntry: str, ann: float | None, qtr: float | None, later: bool) -> float | None:
        months = [_eom(2000, m) for m in range(1, 13)]
        dd_a, dd_q = _eom(1999, 6), _eom(1999, 9 if later else 3)
        n = DISTRESS_MIN_STOCKS
        market = pl.DataFrame(
            {
                "gvkey": [f"{g}" for g in range(n) for _ in months],
                "id": [g for g in range(n) for _ in months],
                "excntry": excntry,
                "eom": months * n,
                "EXRET": 0.0,
                "RSIZE": -5.0,
                "PRICE": 1.0,
            }
        )
        acc = pl.DataFrame(
            [_acc("0", m, ann, qtr, dd_a, dd_q) for m in months]
            + [_acc(f"{g}", m, 0.5, 0.5, dd_a, dd_q) for g in range(1, n) for m in months]
        )
        sigma = market.select("id", "eom", SIGMA=pl.lit(0.3))
        out = af._distress_inputs(market, acc, sigma)
        return out.filter((pl.col("gvkey") == "0") & (pl.col("eom") == months[-1]))["MB"].item()

    def test_us_uses_quarterly_only(self) -> None:
        assert self._run("USA", ann=1.0, qtr=None, later=False) is None

    def test_elsewhere_annual_fills_missing_quarterly(self) -> None:
        assert self._run("DEU", ann=1.0, qtr=None, later=False) == 1.0

    def test_elsewhere_later_quarterly_wins(self) -> None:
        assert self._run("DEU", ann=1.0, qtr=2.0, later=True) == 2.0
        assert self._run("DEU", ann=1.0, qtr=2.0, later=False) == 1.0

    def test_nimtaavg_weights(self) -> None:
        df = pl.DataFrame(
            {
                "gvkey": "A",
                "eom": [_eom(2000, m) for m in range(1, 11)],
                "NIMTA": [float(m) for m in range(1, 11)],
            }
        )
        scale = (1 - DISTRESS_DECAY**3) / (1 - DISTRESS_DECAY**12)
        out = df.with_columns(x=af._decayed_average("NIMTA", [0, 3, 6, 9], scale))["x"]
        expected = scale * (10 + 7 * DISTRESS_DECAY + 4 * DISTRESS_DECAY**2 + DISTRESS_DECAY**3)
        assert out[-1] == pytest.approx(expected)
        assert out[-2] is None  # needs nine months of history


class TestScore:
    def _inputs(self, n: int) -> pl.DataFrame:
        cols = ["NIMTAAVG", "TLMTA", "EXRETAVG", "SIGMA", "RSIZE", "CASHMTA", "MB", "PRICE"]
        return pl.DataFrame(
            {"gvkey": [str(i) for i in range(n)], "excntry": "DEU", "eom": _eom(2000, 1)}
            | {c: [float(i) for i in range(n)] for c in cols}
        )

    def test_winsorized_linear_score(self) -> None:
        n = 40
        out = af._distress_score(self._inputs(n)).sort("gvkey")
        top = out.filter(pl.col("gvkey") == str(n - 1))["distress"].item()
        # quantile_disc(0.95) of 0..39 is 37 (polars SQL); PRICE is not winsorized.
        hi = 37.0
        wins = sum(DISTRESS_BETAS[c] for c in DISTRESS_BETAS if c not in ("intercept", "PRICE"))
        expected = DISTRESS_BETAS["intercept"] + wins * hi + DISTRESS_BETAS["PRICE"] * (n - 1)
        assert top == pytest.approx(expected, rel=1e-3)

    def test_too_few_stocks_get_no_score(self) -> None:
        assert af._distress_score(self._inputs(DISTRESS_MIN_STOCKS - 1)).height == 0
