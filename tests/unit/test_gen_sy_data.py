"""Unit tests for the Stambaugh-Yuan (SY) mispricing builder in ``aux_functions``.

Covers the frame-in/frame-out stages: ``build_sy_panel``, ``compute_sy_percentiles``,
``compute_sy_scores``, ``assign_sy_portfolios``, ``compute_sy_factor_returns`` and
``_sy_next_quarter_end``. Inputs are small hand-built frames with hand-checked expected values.
The file-reading stages (``load_sy_universe`` and the anomaly stages) need CRSP, world and
Compustat inputs and are not covered here.
"""

from __future__ import annotations

from datetime import date

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jkp.data.aux_functions import (
    _sy_next_quarter_end,
    assign_sy_portfolios,
    build_sy_panel,
    compute_sy_factor_returns,
    compute_sy_percentiles,
    compute_sy_scores,
)
from jkp.data.config import (
    SY_ANOMALIES,
    SY_MGMT_ANOMALIES,
    SY_MIN_OBS_EXUS,
    SY_MIN_OBS_US,
    SY_MIN_STKS_EXUS,
    SY_MIN_STKS_US,
    SY_POSITIVE_ANOMALIES,
)

EOM = date(2000, 1, 31)
XX = "XXX"  # a non-US country


def _anomalies(rows: list[dict]) -> pl.DataFrame:
    """Anomaly frame from rows with id, excntry, eom and any subset of the 11 anomalies."""
    schema = {"id": pl.Int64, "excntry": pl.Utf8, "eom": pl.Date}
    schema |= dict.fromkeys(SY_ANOMALIES, pl.Float64)
    return pl.DataFrame(rows, schema=schema)


def _panel(ids: list[int], eom: date, sample: bool = True) -> pl.DataFrame:
    return pl.DataFrame({"id": ids, "eom": [eom] * len(ids), "sample": [sample] * len(ids)})


def _pct(
    values: list[float], sample: list[bool] | None = None, excntry: str = XX, anomaly: str = "NOA"
) -> dict[int, int]:
    """Percentile of each id (1..n) for one anomaly in one country-month."""
    n = len(values)
    sample = sample or [True] * n
    ids = list(range(1, n + 1))
    anomalies = _anomalies(
        [
            {"id": i, "excntry": excntry, "eom": EOM, anomaly: v}
            for i, v in zip(ids, values, strict=True)
        ]
    )
    panel = pl.DataFrame({"id": ids, "eom": [EOM] * n, "sample": sample})
    out = compute_sy_percentiles(panel, anomalies)
    return dict(zip(out["id"], out["pct"], strict=True))


class TestPercentiles:
    def test_hand_checked_ranks(self) -> None:
        # n = 10: breakpoint k is the ceil(k / 10)-th smallest value, so value j (j-th
        # smallest, distinct) is at or above 10 * j breakpoints: pct = 1 + 10 * j, capped
        # at 1 + 99 for the largest.
        pct = _pct([float(v) for v in range(1, 11)])
        assert pct == {i: 1 + 10 * i for i in range(1, 10)} | {10: 100}

    def test_dtype_and_columns(self) -> None:
        anomalies = _anomalies([{"id": i, "excntry": XX, "eom": EOM, "NOA": i} for i in range(10)])
        out = compute_sy_percentiles(_panel(list(range(10)), EOM), anomalies)
        assert out.columns == ["id", "excntry", "eom", "anomaly", "pct"]
        assert out.schema["pct"].is_integer()

    def test_ties_share_the_percentile_of_the_last_tied_value(self) -> None:
        # Nine values of 1 and one of 2: all nine tied values have c = 9, pct = 1 + 90.
        pct = _pct([1.0] * 9 + [2.0])
        assert pct == {**dict.fromkeys(range(1, 10), 91), 10: 100}

    def test_positive_anomaly_is_ranked_on_the_negated_value(self) -> None:
        assert "MOMENTUM" in SY_POSITIVE_ANOMALIES
        pct = _pct([float(v) for v in range(1, 11)], anomaly="MOMENTUM")
        # The largest momentum is the most underpriced and gets the lowest percentile.
        assert pct[10] == 11
        assert pct[1] == 100

    def test_non_sample_rows_are_placed_but_do_not_count(self) -> None:
        # Ten sample values 1..10, plus an id in the panel outside the sample, and ids absent
        # from the panel. Each is placed against the sample's breakpoints; n stays 10.
        sample_rows = [{"id": i, "excntry": XX, "eom": EOM, "NOA": float(i)} for i in range(1, 11)]
        extra = [
            {"id": 11, "excntry": XX, "eom": EOM, "NOA": 0.0},  # in panel, not sample
            {"id": 12, "excntry": XX, "eom": EOM, "NOA": 5.5},  # not in panel
            {"id": 13, "excntry": XX, "eom": EOM, "NOA": 99.0},  # not in panel
        ]
        panel = pl.DataFrame(
            {"id": list(range(1, 12)), "eom": [EOM] * 11, "sample": [True] * 10 + [False]}
        )
        out = compute_sy_percentiles(panel, _anomalies(sample_rows + extra))
        pct = dict(zip(out["id"], out["pct"], strict=True))
        assert pct[11] == 1  # below every sample value
        assert pct[12] == 51  # five sample values below it
        assert pct[13] == 100  # above every sample value
        assert pct[5] == 51  # unchanged by the extra rows

    @pytest.mark.parametrize(
        ("excntry", "min_stks"), [(XX, SY_MIN_STKS_EXUS), ("USA", SY_MIN_STKS_US)]
    )
    def test_group_below_minimum_gets_no_percentile(self, excntry: str, min_stks: int) -> None:
        enough = _pct([float(v) for v in range(min_stks)], excntry=excntry)
        assert len(enough) == min_stks
        short = _pct([float(v) for v in range(min_stks - 1)], excntry=excntry)
        assert short == {}

    def test_thin_group_does_not_count_non_sample_values(self) -> None:
        # Nine sample values plus a non-sample one: still below the ex-US minimum of 10.
        values = [float(v) for v in range(SY_MIN_STKS_EXUS)]
        sample = [True] * (SY_MIN_STKS_EXUS - 1) + [False]
        assert _pct(values, sample) == {}

    def test_countries_and_months_are_ranked_separately(self) -> None:
        n = SY_MIN_STKS_EXUS
        rows = [
            {"id": i, "excntry": c, "eom": EOM, "NOA": float(v)}
            for c, base in (("AAA", 0), ("BBB", 1000))
            for i, v in enumerate(range(base, base + n), start=1 if c == "AAA" else 101)
        ]
        panel = _panel([r["id"] for r in rows], EOM)
        out = compute_sy_percentiles(panel, _anomalies(rows))
        by_country = out.group_by("excntry").agg(pl.col("pct").sort())
        pcts = {r["excntry"]: r["pct"] for r in by_country.iter_rows(named=True)}
        assert pcts["AAA"] == pcts["BBB"]

    @pytest.mark.parametrize("n", [10, 20, 25, 40, 50, 100, 37])
    def test_matches_duckdb_quantile_disc(self, n: int) -> None:
        # Values with ties; n = 25 and 50 have n * k a multiple of 100 for several k, where
        # a floating-point k / 100 is most likely to disagree with the exact rank.
        values = [float((i * 7) % 13) for i in range(n)]
        pct = _pct(values)
        ks = [k / 100 for k in range(1, 100)]
        con = duckdb.connect()
        con.register("v", pl.DataFrame({"value": values}).to_arrow())
        bps = con.execute("SELECT unnest(quantile_disc(value, ?)) FROM v", [ks]).fetchall()
        breakpoints = [b[0] for b in bps]
        expected = {i + 1: 1 + sum(b <= v for b in breakpoints) for i, v in enumerate(values)}
        assert pct == expected


class TestScores:
    @staticmethod
    def _frames() -> tuple[pl.DataFrame, pl.DataFrame]:
        # Ten ex-US stocks whose 11 anomalies all equal their id (1..10), so each anomaly's
        # percentile is p(id) = 1 + 10 * id (100 for id 10), or p(11 - id) for the three
        # positive anomalies, which are ranked on the negated value.
        rows = [
            {"id": i, "excntry": XX, "eom": EOM} | {a: float(i) for a in SY_ANOMALIES}
            for i in range(1, 11)
        ]
        # id 11 is outside the panel with 2 mgmt and 3 performance anomalies.
        rows.append(
            {"id": 11, "excntry": XX, "eom": EOM}
            | {"NOA": 5.0, "INVASSET": 5.0, "DISTRESS": 0.5, "OSCORE": 10.5, "GP_ADJ": 5.5}
        )
        # id 12 has only 2 anomalies in each leg: no score at all.
        rows.append(
            {"id": 12, "excntry": XX, "eom": EOM}
            | {"NOA": 5.0, "INVASSET": 5.0, "DISTRESS": 5.0, "OSCORE": 5.0}
        )
        panel = pl.DataFrame(
            {
                "id": list(range(1, 11)),
                "eom": [EOM] * 10,
                "sample": [True] * 10,
                "mktcap": [float(i) for i in range(1, 11)],
                "nyse": [False] * 10,
            }
        )
        return panel, _anomalies(rows)

    def test_leg_means_and_minimum_anomalies(self) -> None:
        def p(j: int) -> int:
            return 100 if j == 10 else 1 + 10 * j

        assert len(SY_MGMT_ANOMALIES) == 6
        panel, anomalies = self._frames()
        out = compute_sy_scores(panel, anomalies).sort("id")
        scores = {r["id"]: r for r in out.iter_rows(named=True)}
        # Management leg: six non-positive anomalies, mean p(id).
        # Performance leg: DISTRESS and OSCORE give p(id); GP_ADJ, MOMENTUM, ROA give p(11 - id).
        for i in range(1, 11):
            assert scores[i]["mispricing_mgmt"] == pytest.approx(p(i))
            assert scores[i]["mispricing_perf"] == pytest.approx((2 * p(i) + 3 * p(11 - i)) / 5)
            assert scores[i]["sample"] is True
        assert scores[1]["mispricing_perf"] == pytest.approx((2 * 11 + 3 * 100) / 5)
        # id 11: two management percentiles (below the minimum of 3) give no management
        # score; three performance percentiles (1, 100, 51) average to 152 / 3.
        assert scores[11]["mispricing_mgmt"] is None
        assert scores[11]["mispricing_perf"] == pytest.approx(152 / 3)
        assert scores[11]["sample"] is False
        assert scores[11]["mktcap"] is None
        # id 12 reaches the minimum in neither leg.
        assert 12 not in scores


def _scores(rows: list[tuple]) -> pl.DataFrame:
    """Rows (id, excntry, mgmt, perf, mktcap, nyse, sample), all in EOM."""
    return pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "excntry": [r[1] for r in rows],
            "eom": [EOM] * len(rows),
            "mispricing_mgmt": [float(r[2]) for r in rows],
            "mispricing_perf": [float(r[3]) for r in rows],
            "sample": [r[6] for r in rows],
            "mktcap": [float(r[4]) for r in rows],
            "nyse": [r[5] for r in rows],
        }
    )


class TestAssignPortfolios:
    def test_exus_splits_and_smb(self) -> None:
        # Ten stocks: mgmt score = id, perf score = 11 - id, mktcap = 10 * id. Breakpoints are
        # discrete quantiles: size median = 5th smallest = 50; score p20 = 2nd smallest,
        # p80 = 8th smallest. The nyse flag is ignored outside the US.
        rows = [(i, XX, i, 11 - i, 10 * i, False, True) for i in range(1, 11)]
        out = assign_sy_portfolios(_scores(rows))
        mgmt = out.filter(pl.col("leg") == "mgmt").sort("id")
        perf = out.filter(pl.col("leg") == "perf").sort("id")
        assert mgmt["port_size"].to_list() == [1] * 4 + [2] * 6
        assert mgmt["port_var"].to_list() == [1, 2, 2, 2, 2, 2, 2, 3, 3, 3]
        assert perf["port_var"].to_list() == [3, 3, 3, 2, 2, 2, 2, 2, 2, 1]
        # SMB: neutral in both legs (mgmt ids 2..7, perf ids 4..9) = ids 4..7, port_var 2.
        smb = out.filter(pl.col("leg") == "smb").sort("id")
        assert smb["id"].to_list() == [4, 5, 6, 7]
        assert smb["port_var"].to_list() == [2] * 4
        assert smb["port_size"].to_list() == [1, 2, 2, 2]
        assert out.columns == ["id", "excntry", "eom", "mktcap", "leg", "port_size", "port_var"]

    def test_us_size_median_uses_nyse_stocks_only(self) -> None:
        # NYSE mktcaps 100..400: median = 2nd smallest = 200. Non-NYSE stocks are placed
        # against that cut and the score splits use all sample stocks.
        rows = [(1, "USA", 1, 1, 100, True, True), (2, "USA", 2, 2, 200, True, True)]
        rows += [(3, "USA", 3, 3, 300, True, True), (4, "USA", 4, 4, 400, True, True)]
        rows += [(5, "USA", 5, 5, 5, False, True), (6, "USA", 6, 6, 6000, False, True)]
        out = assign_sy_portfolios(_scores(rows))
        mgmt = out.filter(pl.col("leg") == "mgmt").sort("id")
        assert mgmt["port_size"].to_list() == [1, 2, 2, 2, 1, 2]

    def test_us_month_without_nyse_stock_has_no_size_group(self) -> None:
        rows = [(i, "USA", i, i, 10 * i, False, True) for i in range(1, 7)]
        out = assign_sy_portfolios(_scores(rows))
        assert out["port_size"].null_count() == out.height
        assert out["port_var"].null_count() == 0
        assert out.filter(pl.col("leg") == "smb").height == 0

    def test_non_sample_rows_are_dropped(self) -> None:
        rows = [(i, XX, i, i, 10 * i, False, i != 3) for i in range(1, 11)]
        out = assign_sy_portfolios(_scores(rows))
        assert 3 not in out["id"].to_list()
        assert out.filter(pl.col("leg") == "mgmt").height == 9


def _legs(
    excntry: str,
    eom: date,
    n: int | dict[tuple[str, int, int], int],
    first_id: int = 1,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Assignments and returns with n stocks in every portfolio of the three legs.

    Every stock has mktcap 1 and the return of its portfolio, so the VW return of a portfolio
    is that return: mgmt 0.01 * port_var + 0.001 * port_size, perf twice that, smb 0.05 for the
    small and 0.02 for the big group. n may map (leg, port_size, port_var) to a stock count.
    """
    ports = [(leg, s, v) for leg in ("mgmt", "perf") for s in (1, 2) for v in (1, 2, 3)] + [
        ("smb", 1, 2),
        ("smb", 2, 2),
    ]
    rows = []
    next_id = first_id
    for leg, s, v in ports:
        count = n[(leg, s, v)] if isinstance(n, dict) else n
        if leg == "smb":
            ret = 0.05 if s == 1 else 0.02
        else:
            ret = (0.01 * v + 0.001 * s) * (2 if leg == "perf" else 1)
        for _ in range(count):
            rows.append((next_id, excntry, eom, 1.0, leg, s, v, ret))
            next_id += 1
    df = pl.DataFrame(
        rows,
        schema=["id", "excntry", "eom", "mktcap", "leg", "port_size", "port_var", "ret"],
        orient="row",
    )
    return df.drop("ret"), df.select("id", "eom", "ret")


def _full(n: int | dict, excntry: str = XX, eom: date = date(2000, 1, 31)) -> pl.DataFrame:
    assignments, returns = _legs(excntry, eom, n)
    return compute_sy_factor_returns(assignments, returns.lazy(), "monthly")


class TestFactorReturns:
    def test_long_minus_short_per_leg(self) -> None:
        out = _full(SY_MIN_OBS_EXUS)
        assert out.columns == ["excntry", "eom", "smb_sy", "mgmt_sy", "perf_sy"]
        row = out.row(0, named=True)
        # mgmt: mean(0.011, 0.012) - mean(0.031, 0.032) = -0.02; perf is twice that;
        # smb: small 0.05 minus big 0.02.
        assert row["mgmt_sy"] == pytest.approx(-0.02)
        assert row["perf_sy"] == pytest.approx(-0.04)
        assert row["smb_sy"] == pytest.approx(0.03)

    def test_returns_are_value_weighted(self) -> None:
        assignments, returns = _legs(XX, EOM, SY_MIN_OBS_EXUS)
        # Replace the stocks of portfolio (mgmt, 1, 1) by three with caps 1, 1, 2.
        port = assignments.filter(
            (pl.col("leg") == "mgmt") & (pl.col("port_size") == 1) & (pl.col("port_var") == 1)
        )
        assert port.height == 3
        caps = pl.DataFrame({"id": port["id"], "cap": [1.0, 1.0, 2.0]})
        rets = pl.DataFrame({"id": port["id"], "r": [0.0, 0.1, 0.2]})
        assignments = (
            assignments.join(caps, on="id", how="left")
            .with_columns(mktcap=pl.coalesce("cap", "mktcap"))
            .drop("cap")
        )
        returns = (
            returns.join(rets, on="id", how="left")
            .with_columns(ret=pl.coalesce("r", "ret"))
            .drop("r")
        )
        out = compute_sy_factor_returns(assignments, returns.lazy(), "monthly")
        vw = (0.0 * 1 + 0.1 * 1 + 0.2 * 2) / 4  # 0.125
        long_mean = (vw + 0.012) / 2
        assert out["mgmt_sy"][0] == pytest.approx(long_mean - 0.0315)

    @pytest.mark.parametrize(
        ("excntry", "min_obs"), [("USA", SY_MIN_OBS_US), (XX, SY_MIN_OBS_EXUS)]
    )
    def test_thin_portfolio_voids_the_period(self, excntry: str, min_obs: int) -> None:
        assert len(_full(min_obs, excntry)) == 1
        thin = {(leg, s, v): min_obs for leg in ("mgmt", "perf") for s in (1, 2) for v in (1, 2, 3)}
        thin |= {("smb", 1, 2): min_obs, ("smb", 2, 2): min_obs}
        thin[("mgmt", 2, 3)] = min_obs - 1
        assert len(_full(thin, excntry)) == 0

    def test_exus_threshold_is_lower_than_us(self) -> None:
        # Three stocks per portfolio is enough ex US and too few in the US.
        assert len(_full(SY_MIN_OBS_EXUS, XX)) == 1
        assert len(_full(SY_MIN_OBS_EXUS, "USA")) == 0

    def test_all_three_factors_are_required(self) -> None:
        # Only the SMB portfolio of big stocks is thin: mgmt and perf exist but smb does not.
        n = {(leg, s, v): 3 for leg in ("mgmt", "perf") for s in (1, 2) for v in (1, 2, 3)} | {
            ("smb", 1, 2): 3,
            ("smb", 2, 2): 2,
        }
        assert len(_full(n)) == 0

    def test_first_factor_month(self) -> None:
        before = _full(3, eom=date(1962, 12, 31))
        assert before.height == 0
        assert _full(3, eom=date(1963, 1, 31))["eom"].to_list() == [date(1963, 1, 31)]

    def test_countries_are_independent(self) -> None:
        a, ra = _legs("AAA", EOM, 3)
        b, rb = _legs("BBB", EOM, 2, first_id=1000)  # thin everywhere
        out = compute_sy_factor_returns(pl.concat([a, b]), pl.concat([ra, rb]).lazy(), "monthly")
        assert out["excntry"].to_list() == ["AAA"]

    def test_null_returns_do_not_count_toward_the_minimum(self) -> None:
        assignments, returns = _legs(XX, EOM, SY_MIN_OBS_EXUS)
        first = assignments.filter(pl.col("leg") == "mgmt")["id"][0]
        returns = returns.with_columns(
            ret=pl.when(pl.col("id") == first).then(None).otherwise(pl.col("ret"))
        )
        out = compute_sy_factor_returns(assignments, returns.lazy(), "monthly")
        assert out.height == 0

    def test_daily_uses_the_days_of_each_month(self) -> None:
        assignments, returns = _legs(XX, EOM, SY_MIN_OBS_EXUS)
        days = [date(2000, 1, 3), date(2000, 1, 4)]
        daily = pl.concat(
            [
                returns.with_columns(date=d, ret=pl.col("ret") * k)
                for d, k in zip(days, (1, 2), strict=True)
            ]
        )
        out = compute_sy_factor_returns(assignments, daily.lazy(), "daily")
        assert out.columns == ["excntry", "date", "smb_sy", "mgmt_sy", "perf_sy"]
        assert out["date"].to_list() == days
        assert out["mgmt_sy"].to_list() == pytest.approx([-0.02, -0.04])


class TestBuildPanel:
    @staticmethod
    def _universe(rows: list[tuple]) -> pl.LazyFrame:
        return pl.DataFrame(
            rows,
            schema=["id", "excntry", "eom", "ret", "me", "prc", "size_grp", "sy_univ"],
            orient="row",
        ).lazy()

    @staticmethod
    def _anomalies(failed: tuple = ()) -> pl.DataFrame:
        return pl.DataFrame(
            [(i, eom, True) for i, eom in failed],
            schema={"id": pl.Int64, "eom": pl.Date, "screen_fail": pl.Boolean},
            orient="row",
        )

    def test_screen_failure_leaves_the_sample(self) -> None:
        jan, feb = date(2000, 1, 31), date(2000, 2, 29)
        u = self._universe(
            [(i, "USA", m, 0.01, 100.0, 10.0, None, True) for i in (1, 2) for m in (jan, feb)]
        )
        out = build_sy_panel(u, self._anomalies(((2, feb),))).filter(pl.col("eom") == feb)
        assert out.sort("id")["sample"].to_list() == [True, False]
        assert "screen_fail" not in out.columns

    def test_lags_skip_months_outside_the_universe(self) -> None:
        jan, feb, mar, apr = (date(2000, m, 28) for m in (1, 2, 3, 4))
        u = self._universe(
            [
                (1, "USA", jan, 0.01, 100.0, 10.0, None, True),
                (1, "USA", feb, 0.01, 200.0, 4.0, None, True),
                (1, "USA", mar, 0.01, 999.0, 50.0, None, False),  # outside the universe
                (1, "USA", apr, 0.01, 300.0, 8.0, None, True),
            ]
        )
        out = build_sy_panel(u, self._anomalies()).sort("eom")
        # Jan has no earlier universe month; Feb lags Jan (price 10 > 5); Mar is outside the
        # universe; Apr lags Feb across the gap (price 4 fails the $5 screen).
        assert out["mktcap"].to_list() == [None, 100.0, None, 200.0]
        assert out["lag_prc"].to_list() == [None, 10.0, None, 4.0]
        assert out["sample"].to_list() == [False, True, False, False]

    def test_us_price_screen_is_strictly_above_five(self) -> None:
        jan, feb = date(2000, 1, 31), date(2000, 2, 29)
        u = self._universe(
            [
                (1, "USA", jan, 0.0, 100.0, 5.0, None, True),
                (1, "USA", feb, 0.0, 100.0, 5.0, None, True),
                (2, "USA", jan, 0.0, 100.0, 5.01, None, True),
                (2, "USA", feb, 0.0, 100.0, 5.01, None, True),
            ]
        )
        out = build_sy_panel(u, self._anomalies()).filter(pl.col("eom") == feb).sort("id")
        assert out["sample"].to_list() == [False, True]

    def test_exus_screens_nano_caps_and_needs_positive_return_and_cap(self) -> None:
        jan, feb = date(2000, 1, 31), date(2000, 2, 29)
        u = self._universe(
            [
                (1, XX, jan, 0.0, 100.0, 1.0, "nano", True),
                (1, XX, feb, 0.0, 100.0, 1.0, "nano", True),
                (2, XX, jan, 0.0, 100.0, 1.0, "small", True),
                (2, XX, feb, 0.0, 100.0, 1.0, "small", True),
                (3, XX, jan, 0.0, 0.0, 1.0, "small", True),  # zero ME at t-1
                (3, XX, feb, 0.0, 100.0, 1.0, "small", True),
                (4, XX, jan, 0.0, 100.0, 1.0, "small", True),
                (4, XX, feb, None, 100.0, 1.0, "small", True),  # no return
            ]
        )
        out = build_sy_panel(u, self._anomalies()).filter(pl.col("eom") == feb).sort("id")
        assert out["sample"].to_list() == [False, True, False, False]
        assert out["lag_size_grp"].to_list() == ["nano", "small", "small", "small"]


def test_next_quarter_end() -> None:
    days = [
        date(2020, 2, 15),
        date(2020, 3, 31),
        date(2020, 4, 1),
        date(2020, 11, 30),
        date(2020, 12, 31),
    ]
    out = pl.DataFrame({"d": days}).select(q=_sy_next_quarter_end("d"))
    expected = pl.DataFrame(
        {
            "q": [
                date(2020, 6, 30),
                date(2020, 6, 30),
                date(2020, 9, 30),
                date(2021, 3, 31),
                date(2021, 3, 31),
            ]
        }
    )
    assert_frame_equal(out, expected)
