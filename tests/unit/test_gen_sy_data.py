"""Unit tests for the Stambaugh-Yuan (SY) mispricing builder in ``aux_functions``.

Covers the frame-in/frame-out stages: ``build_sy_panel``, ``compute_sy_percentiles``,
``compute_sy_scores``, ``assign_sy_portfolios``, ``build_sy_return_data``,
``compute_sy_factor_returns`` and
``compute_sy_market_anomalies``. Inputs are small hand-built frames with hand-checked expected values.
``load_sy_universe`` is not covered. The announcement-window, ROA and annual/market/announced
anomaly stages are tested on small parquet inputs written to the ``test_paths`` directories.
"""

from __future__ import annotations

from datetime import date

import duckdb
import polars as pl
import pytest

from jkp.data import aux_functions as af
from jkp.data.aux_functions import (
    _report_windows_by_rule,
    assign_sy_portfolios,
    build_sy_panel,
    build_sy_return_data,
    compute_sy_announced_anomalies,
    compute_sy_annual_anomalies,
    compute_sy_factor_returns,
    compute_sy_market_anomalies,
    compute_sy_percentiles,
    compute_sy_roa,
    compute_sy_scores,
    compute_sy_us_quarterly_roa,
)
from jkp.data.config import (
    QTR_TO_ANNUAL_SCALE,
    REPORT_STALE_EXTRA_MONTHS,
    SY_ANNUAL_JKP_CHAR,
    SY_ANOMALIES,
    SY_MGMT_ANOMALIES,
    SY_MIN_OBS_EXUS,
    SY_MIN_OBS_US,
    SY_MIN_STKS_EXUS,
    SY_MIN_STKS_US,
    SY_POSITIVE_ANOMALIES,
)
from jkp.data.paths import DataPaths

EOM = date(2000, 1, 31)
PREV = date(1999, 12, 31)  # the month before EOM, at whose end a score for EOM is known
XX = "XXX"  # a non-US country


def _anomalies(rows: list[dict]) -> pl.DataFrame:
    """Anomaly frame from rows with id, excntry, eom and any subset of the 11 anomalies."""
    schema = {"id": pl.Int64, "excntry": pl.Utf8, "eom": pl.Date}
    schema |= dict.fromkeys(SY_ANOMALIES, pl.Float64)
    return pl.DataFrame(rows, schema=schema)


def _panel(ids: list[int], eom: date, sample: bool = True) -> pl.DataFrame:
    return pl.DataFrame({"id": ids, "date": [eom] * len(ids), "ranked": [sample] * len(ids)})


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
    panel = pl.DataFrame({"id": ids, "date": [EOM] * n, "ranked": sample})
    out = compute_sy_percentiles(panel, anomalies).collect()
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
        out = compute_sy_percentiles(_panel(list(range(10)), EOM), anomalies).collect()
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
            {"id": list(range(1, 12)), "date": [EOM] * 11, "ranked": [True] * 10 + [False]}
        )
        out = compute_sy_percentiles(panel, _anomalies(sample_rows + extra)).collect()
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
        out = compute_sy_percentiles(panel, _anomalies(rows)).collect()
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
        # Anomalies sort EOM's returns, so they are ranked among the rank sample of PREV.
        panel = pl.DataFrame({"id": list(range(1, 11)), "date": [PREV] * 10, "ranked": [True] * 10})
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
        assert scores[1]["mispricing_perf"] == pytest.approx((2 * 11 + 3 * 100) / 5)
        # id 11: two management percentiles (below the minimum of 3) give no management
        # score; three performance percentiles (1, 100, 51) average to 152 / 3.
        assert scores[11]["mispricing_mgmt"] is None
        assert scores[11]["mispricing_perf"] == pytest.approx(152 / 3)
        assert out["eom"].unique().to_list() == [PREV]
        assert out.columns == ["id", "excntry", "eom", "mispricing_mgmt", "mispricing_perf"]
        # id 12 reaches the minimum in neither leg.
        assert 12 not in scores


def _scores(rows: list[tuple]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rows (id, excntry, mgmt, perf, me_lag1, nyse, sample): scores dated PREV and the
    panel of EOM, whose portfolios sort on them."""
    scores = pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "excntry": [r[1] for r in rows],
            "eom": [PREV] * len(rows),
            "mispricing_mgmt": [float(r[2]) for r in rows],
            "mispricing_perf": [float(r[3]) for r in rows],
        }
    )
    panel = pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "date": [EOM] * len(rows),
            "held": [r[6] for r in rows],
            "me_lag1": [float(r[4]) for r in rows],
            "nyse_lag1": [r[5] for r in rows],
            "size_grp_lag1": ["small"] * len(rows),
        }
    )
    return scores, panel


class TestAssignPortfolios:
    def test_exus_splits_and_smb(self) -> None:
        # Ten stocks: mgmt score = id, perf score = 11 - id, me_lag1 = 10 * id. Breakpoints are
        # discrete quantiles: size median = 5th smallest = 50; score p20 = 2nd smallest,
        # p80 = 8th smallest. The nyse flag is ignored outside the US.
        rows = [(i, XX, i, 11 - i, 10 * i, False, True) for i in range(1, 11)]
        out = assign_sy_portfolios(*_scores(rows))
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
        assert out.columns == ["id", "excntry", "date", "leg", "port_size", "port_var"]

    def test_exus_breakpoints_use_small_large_and_mega_caps(self) -> None:
        # me_lag1 10 * id, score id; ids 1-4 were micro caps, so the pool is ids 5-10. Size
        # median = 3rd smallest me_lag1, 70: ids 1-6 small, 7-10 big. Score p20 = 2nd
        # smallest pool score, 6; p80 = 5th, 9. The micro caps are still sorted.
        scores, panel = _scores([(i, XX, i, i, 10 * i, False, True) for i in range(1, 11)])
        panel = panel.with_columns(
            size_grp_lag1=pl.when(pl.col("id") <= 4)
            .then(pl.lit("micro"))
            .otherwise(pl.lit("small"))
        )
        mgmt = assign_sy_portfolios(scores, panel).filter(pl.col("leg") == "mgmt").sort("id")
        assert mgmt["port_size"].to_list() == [1] * 6 + [2] * 4
        assert mgmt["port_var"].to_list() == [1] * 5 + [2] * 3 + [3] * 2

    def test_us_size_median_uses_nyse_stocks_only(self) -> None:
        # NYSE mktcaps 100..400: median = 2nd smallest = 200. Non-NYSE stocks are placed
        # against that cut and the score splits use all sample stocks.
        rows = [(1, "USA", 1, 1, 100, True, True), (2, "USA", 2, 2, 200, True, True)]
        rows += [(3, "USA", 3, 3, 300, True, True), (4, "USA", 4, 4, 400, True, True)]
        rows += [(5, "USA", 5, 5, 5, False, True), (6, "USA", 6, 6, 6000, False, True)]
        out = assign_sy_portfolios(*_scores(rows))
        mgmt = out.filter(pl.col("leg") == "mgmt").sort("id")
        assert mgmt["port_size"].to_list() == [1, 2, 2, 2, 1, 2]

    def test_us_month_without_nyse_stock_has_no_size_group(self) -> None:
        rows = [(i, "USA", i, i, 10 * i, False, True) for i in range(1, 7)]
        out = assign_sy_portfolios(*_scores(rows))
        assert out["port_size"].null_count() == out.height
        assert out["port_var"].null_count() == 0
        assert out.filter(pl.col("leg") == "smb").height == 0

    def test_non_sample_rows_are_dropped(self) -> None:
        rows = [(i, XX, i, i, 10 * i, False, i != 3) for i in range(1, 11)]
        out = assign_sy_portfolios(*_scores(rows))
        assert 3 not in out["id"].to_list()
        assert out.filter(pl.col("leg") == "mgmt").height == 9


def _legs(
    excntry: str,
    eom: date,
    n: int | dict[tuple[str, int, int], int],
    first_id: int = 1,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Assignments and returns with n stocks in every portfolio of the three legs.

    Every stock has me_lag1 1 and the return of its portfolio, so the VW return of a portfolio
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
        schema=["id", "excntry", "date", "me_lag1", "leg", "port_size", "port_var", "ret"],
        orient="row",
    )
    return df.drop("ret", "me_lag1"), df.select("id", "date", "ret", w="me_lag1")


def _return_data(assignments: pl.DataFrame, returns: pl.DataFrame) -> pl.DataFrame:
    """build_sy_return_data on a panel whose sample rows are the returns rows."""
    panel = returns.select(
        "id", "date", "ret", me_lag1="w", held=pl.lit(True), in_sample_at_start=pl.lit(True)
    )
    return build_sy_return_data(assignments, panel)


def test_return_not_held_without_sample_at_start() -> None:
    """A held month whose stock was out of the sample at the previous month end has
    no weight; the row stays."""
    eom = date(2000, 1, 31)
    assignments = pl.DataFrame(
        {
            "id": [1, 2],
            "excntry": [XX, XX],
            "date": [eom, eom],
            "leg": ["mgmt", "mgmt"],
            "port_size": [1, 1],
            "port_var": [1, 1],
        }
    )
    panel = pl.DataFrame(
        {
            "id": [1, 2],
            "date": [eom, eom],
            "ret": [0.01, 0.02],
            "me_lag1": [10.0, 20.0],
            "held": [True, True],
            "in_sample_at_start": [True, False],
        }
    )
    out = build_sy_return_data(assignments, panel)
    assert dict(out.select("id", "w").iter_rows()) == {1: 10.0, 2: None}


def _monthly(assignments: pl.DataFrame, returns: pl.DataFrame) -> pl.DataFrame:
    return compute_sy_factor_returns(_return_data(assignments, returns)).rename({"date": "eom"})


def _full(n: int | dict, excntry: str = XX, eom: date = date(2000, 1, 31)) -> pl.DataFrame:
    return _monthly(*_legs(excntry, eom, n))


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
        caps = pl.DataFrame({"id": port["id"], "cap": [1.0, 1.0, 2.0], "r": [0.0, 0.1, 0.2]})
        returns = (
            returns.join(caps, on="id", how="left")
            .with_columns(ret=pl.coalesce("r", "ret"), w=pl.coalesce("cap", "w"))
            .drop("r", "cap")
        )
        out = _monthly(assignments, returns)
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
        out = _monthly(pl.concat([a, b]), pl.concat([ra, rb]))
        assert out["excntry"].to_list() == ["AAA"]

    def test_null_returns_do_not_count_toward_the_minimum(self) -> None:
        assignments, returns = _legs(XX, EOM, SY_MIN_OBS_EXUS)
        first = assignments.filter(pl.col("leg") == "mgmt")["id"][0]
        returns = returns.with_columns(
            ret=pl.when(pl.col("id") == first).then(None).otherwise(pl.col("ret"))
        )
        out = _monthly(assignments, returns)
        assert out.height == 0

    def test_daily_uses_the_days_of_each_month(self) -> None:
        monthly = _return_data(*_legs(XX, EOM, SY_MIN_OBS_EXUS))
        days = [date(2000, 1, 3), date(2000, 1, 4)]
        daily = pl.concat(
            [
                monthly.with_columns(date=d, ret=pl.col("ret") * k)
                for d, k in zip(days, (1, 2), strict=True)
            ]
        )
        out = compute_sy_factor_returns(daily)
        assert out.columns == ["excntry", "date", "smb_sy", "mgmt_sy", "perf_sy"]
        assert out["date"].to_list() == days
        assert out["mgmt_sy"].to_list() == pytest.approx([-0.02, -0.04])


class TestBuildPanel:
    @staticmethod
    def _universe(rows: list[tuple]) -> pl.LazyFrame:
        return (
            pl.DataFrame(
                rows,
                schema=["id", "excntry", "eom", "ret", "me", "prc", "size_grp", "sy_univ"],
                orient="row",
            )
            .lazy()
            .with_columns(
                nyse=pl.lit(False), us=pl.col("excntry") == "USA", in_sample_at_start=pl.lit(True)
            )
        )

    def test_lags_need_the_previous_calendar_month(self) -> None:
        jan, feb, mar, apr = (
            date(2000, 1, 31),
            date(2000, 2, 29),
            date(2000, 3, 31),
            date(2000, 4, 30),
        )
        u = self._universe(
            [
                (1, "USA", jan, 0.01, 100.0, 10.0, None, True),
                (1, "USA", feb, 0.01, 200.0, 4.0, None, True),
                (1, "USA", mar, 0.01, 999.0, 50.0, None, False),  # outside the universe
                (1, "USA", apr, 0.01, 300.0, 8.0, None, True),
            ]
        )
        out = build_sy_panel(u).sort("date")
        # Jan has no earlier universe month; Feb lags Jan (price 10 > 5); Mar is outside the
        # universe but lags Feb (price 4, not held); Apr's previous month, March, is outside
        # the universe, so it has no lags.
        assert out["me_lag1"].to_list() == [None, 100.0, 200.0, None]
        assert out["prc_lag1"].to_list() == [None, 10.0, 4.0, None]
        assert out["held"].to_list() == [False, True, False, False]

    def test_held_is_judged_at_formation(self) -> None:
        """A US stock in the universe at the end of January is held in February with
        its February return even though it fails the universe's month-end screens then
        (here: it delists, with no ME or price at the end of February)."""
        jan, feb = date(2000, 1, 31), date(2000, 2, 29)
        u = self._universe(
            [
                (1, "USA", jan, 0.01, 100.0, 10.0, None, True),
                (1, "USA", feb, -0.3, None, None, None, False),
            ]
        )
        out = build_sy_panel(u).filter(pl.col("date") == feb)
        assert out.select("held", "ret", "me_lag1").row(0) == (True, -0.3, 100.0)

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
        out = build_sy_panel(u).filter(pl.col("date") == feb).sort("id")
        assert out["held"].to_list() == [False, True]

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
                (4, XX, feb, None, 100.0, 1.0, "small", True),  # no return: held, earns none
            ]
        )
        out = build_sy_panel(u).filter(pl.col("date") == feb).sort("id")
        assert out["held"].to_list() == [False, True, False, True]
        assert out["size_grp_lag1"].to_list() == ["nano", "small", "small", "small"]


# ---------------------------------------------------------------------------
# File-reading anomaly stages. Timing below assumes REPORT_FALLBACK_MONTHS == 3 and
# ANNOUNCEMENT_MAX_LAG_MONTHS == 12: a report for the quarter ending 2000-03-31 with no
# announcement date is first used in July 2000.
# ---------------------------------------------------------------------------

USA = "USA"
D = date
T = pl.Date


def _month_ends(first: date, last: date) -> list[date]:
    """Month-end dates from the month of ``first`` to the month of ``last``."""
    out, y, m = [], first.year, first.month
    while (y, m) <= (last.year, last.month):
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        out.append(date.fromordinal(nxt.toordinal() - 1))
        y, m = nxt.year, nxt.month
    return out


def _write(paths: DataPaths, name: str, df: pl.DataFrame, raw: bool = False) -> None:
    df.write_parquet((paths.raw_tables_dir if raw else paths.interim_dir) / name)


def _link_msf(rows: list[tuple]) -> pl.DataFrame:
    """world_msf link rows (gvkey, eom, excntry[, common, exch_main]); a common share on a
    main exchange unless given."""
    return pl.DataFrame(
        [(*r, 1, 1)[:5] if len(r) == 3 else r for r in rows],
        schema={
            "gvkey": pl.Utf8,
            "eom": T,
            "excntry": pl.Utf8,
            "common": pl.Int64,
            "exch_main": pl.Int64,
        },
        orient="row",
    )


def _windows_inputs(
    paths: DataPaths, msf: list[tuple], rdq: list[tuple] = (), ann: list[tuple] = ()
) -> None:
    """Files _report_windows_by_rule reads. rdq: (gvkey, datadate, rdq) for acc_std_qtr;
    ann: (gvkey, datadate, rdq) for announcement_dates."""
    _write(paths, "world_msf.parquet", _link_msf(msf))
    sch = {"gvkey": pl.Utf8, "datadate": T, "rdq": T}
    _write(
        paths,
        "acc_std_qtr.parquet",
        pl.DataFrame(list(rdq), schema=sch, orient="row").with_columns(
            source=pl.lit("NA"), at=pl.lit(1.0)
        ),
    )
    _write(paths, "announcement_dates.parquet", pl.DataFrame(list(ann), schema=sch, orient="row"))


def _reports(rows: list[tuple]) -> pl.LazyFrame:
    """Reports (gvkey, datadate, quarterly[, source]) with value 1.0; source defaults to "NA"."""
    return pl.DataFrame(
        [(g, d, d, r[3] if len(r) > 3 else "NA", q, 1.0) for r in rows for g, d, q in [r[:3]]],
        schema={
            "gvkey": pl.Utf8,
            "datadate": T,
            "public_date": T,
            "source": pl.Utf8,
            "quarterly": pl.Boolean,
            "val": pl.Float64,
        },
        orient="row",
    ).lazy()


class TestAnnouncementWindows:
    Q1 = D(2000, 3, 31)

    def _first_month(self, paths: DataPaths, reports: list[tuple], us: bool = False) -> date:
        out = _report_windows_by_rule(paths, _reports(reports), ["val"]).collect()
        return out.filter(pl.col("us_rule") == us)["eom"].min()

    def test_us_rule_uses_only_na_quarterly_reports_and_na_rdq(self, test_paths: DataPaths) -> None:
        _windows_inputs(
            test_paths,
            [("G1", self.Q1, USA), ("G1", D(2000, 6, 30), USA)],
            rdq=[("G1", self.Q1, D(2000, 5, 10))],
            ann=[("G1", self.Q1, D(2000, 4, 15))],
        )
        # A GLOBAL quarterly report and an annual report are dropped; the NA one is used.
        reports = [
            ("G1", self.Q1, True, "GLOBAL"),
            ("G1", self.Q1, False, "NA"),
            ("G1", D(2000, 6, 30), True, "NA"),
        ]
        out = _report_windows_by_rule(test_paths, _reports(reports), ["val"]).collect()
        out = out.filter(pl.col("us_rule"))
        assert out["datadate"].unique().to_list() == [D(2000, 6, 30)]
        # With the March NA quarterly report present, its NA rdq (May) is the announcement,
        # so it sorts from June (not April, the shared announcement date).
        reports = [("G1", self.Q1, True, "NA"), ("G1", D(2000, 6, 30), True, "NA")]
        out = _report_windows_by_rule(test_paths, _reports(reports), ["val"]).collect()
        out = out.filter(pl.col("us_rule"))
        assert out.filter(pl.col("datadate") == self.Q1)["eom"].min() == D(2000, 6, 30)

    def test_last_report_is_held_until_its_staleness_cap(self, test_paths: DataPaths) -> None:
        _windows_inputs(test_paths, [("G1", self.Q1, XX)])
        out = (
            _report_windows_by_rule(test_paths, _reports([("G1", self.Q1, True)]), ["val"])
            .filter(~pl.col("us_rule"))
            .collect()
        )
        # Fallback announcement (July) starts the window; a quarterly first report is held to
        # datadate + 3 + REPORT_STALE_EXTRA_MONTHS months (September) and not produced after that.
        assert out["eom"].sort().to_list() == _month_ends(
            D(2000, 7, 1), D(2000, 6 + REPORT_STALE_EXTRA_MONTHS, 1)
        )
        assert not out["stale"].any()

    def test_both_rules_are_produced_and_differ(self, test_paths: DataPaths) -> None:
        _windows_inputs(
            test_paths,
            [("G1", self.Q1, USA)],
            rdq=[("G1", self.Q1, D(2000, 5, 10))],
            ann=[("G1", self.Q1, D(2000, 4, 15))],
        )
        reports = [
            ("G1", self.Q1, True, "GLOBAL"),
            ("G1", self.Q1, False, "NA"),
            ("G1", D(2000, 6, 30), True, "NA"),
        ]
        out = _report_windows_by_rule(test_paths, _reports(reports), ["val"]).collect()
        assert set(out["us_rule"].to_list()) == {True, False}
        # US rule: GLOBAL quarterly and annual reports are ignored.
        us = out.filter(pl.col("us_rule"))
        assert us["datadate"].unique().to_list() == [D(2000, 6, 30)]
        # Ex-US rule: the March quarterly (GLOBAL) report is kept, announced April 15.
        exus = out.filter(~pl.col("us_rule"))
        assert exus["datadate"].min() == self.Q1
        assert exus.filter(pl.col("datadate") == self.Q1)["eom"].min() == D(2000, 5, 31)
        # Same firm and report with an NA quarterly report: NA rdq (May) -> June vs April -> May.
        reports = [("G1", self.Q1, True, "NA"), ("G1", D(2000, 6, 30), True, "NA")]
        out = _report_windows_by_rule(test_paths, _reports(reports), ["val"]).collect()
        first = (
            out.filter(pl.col("datadate") == self.Q1).group_by("us_rule").agg(pl.col("eom").min())
        )
        assert dict(first.iter_rows()) == {True: D(2000, 6, 30), False: D(2000, 5, 31)}

    @pytest.mark.parametrize(
        ("announced", "first_month"),
        [
            pytest.param(D(2000, 4, 15), D(2000, 5, 31), id="after_period_end_used"),
            pytest.param(D(2000, 3, 15), D(2000, 7, 31), id="before_period_end_falls_back"),
            pytest.param(D(2001, 3, 15), D(2001, 4, 30), id="at_the_12_month_cap_used"),
            pytest.param(D(2001, 4, 15), D(2000, 7, 31), id="beyond_the_cap_falls_back"),
        ],
    )
    def test_exus_announcement_date_window_and_fallback(
        self, test_paths: DataPaths, announced: date, first_month: date
    ) -> None:
        # The date comes from announcement_dates; acc_std_qtr's rdq (May) is not used ex US.
        _windows_inputs(
            test_paths,
            [("G1", self.Q1, XX)],
            rdq=[("G1", self.Q1, D(2000, 5, 10))],
            ann=[("G1", self.Q1, announced)],
        )
        # A later report keeps this one from being the last (which is held only to its cap).
        reports = [("G1", self.Q1, True), ("G1", D(2001, 3, 31), True)]
        out = _report_windows_by_rule(test_paths, _reports(reports), ["val"]).collect()
        out = out.filter(~pl.col("us_rule"))
        assert out.filter(pl.col("datadate") == self.Q1)["eom"].min() == first_month

    def test_exus_without_any_date_uses_fallback_months(self, test_paths: DataPaths) -> None:
        _windows_inputs(test_paths, [("G1", self.Q1, XX)])
        assert self._first_month(test_paths, [("G1", self.Q1, True)]) == D(2000, 7, 31)


_ROA_SCH_Q = {
    "gvkey": pl.Utf8,
    "datadate": T,
    "public_date": T,
    "source": pl.Utf8,
    "niq_at_qitem": pl.Float64,
}
_ROA_SCH_A = {
    "gvkey": pl.Utf8,
    "datadate": T,
    "public_date": T,
    "source": pl.Utf8,
    "ni_atl1": pl.Float64,
}


def _rows(spec: list[tuple]) -> pl.DataFrame:
    """Security-month rows from (id, gvkey, excntry, first_eom, last_eom)."""
    out = [
        (i, g, c, e) for i, g, c, a, b in spec for e in _month_ends(a, b)
    ]  # fmt: skip
    return pl.DataFrame(
        out, schema={"id": pl.Int64, "gvkey": pl.Utf8, "excntry": pl.Utf8, "eom": T}, orient="row"
    )


def _roa_inputs(
    paths: DataPaths, rows: pl.DataFrame, quarterly: list[tuple] = (), annual: list[tuple] = ()
) -> None:
    """quarterly: (gvkey, datadate, niq_at_qitem); annual: (gvkey, datadate, ni_atl1)."""
    _windows_inputs(paths, [(g, e, c) for _, g, c, e, *_ in rows.iter_rows() if g is not None])
    # world_msf with the security ids, for load_security_gvkeys.
    _write(
        paths,
        "world_msf.parquet",
        rows.with_columns(
            common=pl.lit(1),
            exch_main=pl.lit(1),
            source_crsp=pl.col("source_crsp") if "source_crsp" in rows.columns else pl.lit(0),
        ),
    )
    _write(
        paths,
        "qchars_world.parquet",
        pl.DataFrame(
            [(g, d, d, "NA", v) for g, d, v in quarterly], schema=_ROA_SCH_Q, orient="row"
        ),
    )
    _write(
        paths,
        "achars_world.parquet",
        pl.DataFrame([(g, d, d, "NA", v) for g, d, v in annual], schema=_ROA_SCH_A, orient="row"),
    )
    _write(
        paths,
        "comp_fundq.parquet",
        pl.DataFrame(
            schema={
                "gvkey": pl.Utf8,
                "datadate": T,
                "fyearq": pl.Int64,
                "fqtr": pl.Int64,
                "rdq": T,
                "indfmt": pl.Utf8,
                "datafmt": pl.Utf8,
                "popsrc": pl.Utf8,
                "consol": pl.Utf8,
            }
        ),
        raw=True,
    )


def _roa(paths: DataPaths, rows: pl.DataFrame) -> dict[tuple[int, date], float]:
    if "source_crsp" not in rows.columns:
        rows = rows.with_columns(source_crsp=pl.lit(0))
    out = compute_sy_roa(paths, rows, compute_sy_us_quarterly_roa(paths)).collect()
    assert out.select("id", "eom").is_unique().all(), "duplicate (id, eom)"
    return {(i, e): r for i, e, r in out.iter_rows()}


class TestComputeSyRoaExUs:
    Q1 = D(2000, 3, 31)

    def test_quarterly_scaled_and_annual_share_windows_latest_announced_in_force(
        self, test_paths: DataPaths
    ) -> None:
        rows = _rows([(1, "G1", XX, D(1999, 12, 31), D(2000, 12, 31))])
        _roa_inputs(
            test_paths,
            rows,
            quarterly=[("G1", self.Q1, 0.02)],
            annual=[("G1", D(1999, 12, 31), 0.10)],
        )
        out = _roa(test_paths, rows)
        quarterly = 0.02 * QTR_TO_ANNUAL_SCALE
        # Annual (Dec 1999, fallback -> April) until the quarter (fallback -> July) takes over;
        # the quarterly value is dropped once stale (Oct onward).
        assert {e.month: v for (_, e), v in out.items()} == {
            4: 0.10,
            5: 0.10,
            6: 0.10,
            7: quarterly,
            8: quarterly,
            9: quarterly,
        }

    def test_same_datadate_quarterly_beats_annual(self, test_paths: DataPaths) -> None:
        rows = _rows([(1, "G1", XX, D(2000, 3, 31), D(2000, 12, 31))])
        _roa_inputs(
            test_paths, rows, quarterly=[("G1", self.Q1, 0.02)], annual=[("G1", self.Q1, 0.10)]
        )
        assert _roa(test_paths, rows)[(1, D(2000, 7, 31))] == 0.02 * QTR_TO_ANNUAL_SCALE

    def test_null_report_is_skipped_so_previous_value_stays_in_force(
        self, test_paths: DataPaths
    ) -> None:
        rows = _rows([(1, "G1", XX, D(1999, 12, 31), D(2000, 12, 31))])
        _roa_inputs(
            test_paths,
            rows,
            quarterly=[("G1", self.Q1, None)],
            annual=[("G1", D(1999, 12, 31), 0.10)],
        )
        out = _roa(test_paths, rows)
        # July is inside the null quarter's window; the annual value is still in force.
        assert out[(1, D(2000, 7, 31))] == 0.10

    def test_report_reaches_only_securities_carrying_the_gvkey_at_its_datadate(
        self, test_paths: DataPaths
    ) -> None:
        rows = _rows(
            [
                (1, "G1", XX, D(2000, 3, 31), D(2000, 12, 31)),
                (2, "G1", XX, D(2000, 6, 30), D(2000, 12, 31)),  # joins G1 after datadate
            ]
        )
        _roa_inputs(test_paths, rows, quarterly=[("G1", self.Q1, 0.02)])
        out = _roa(test_paths, rows)
        assert (1, D(2000, 7, 31)) in out
        assert not any(i == 2 for i, _ in out)

    def test_relinked_security_takes_only_its_current_firms_report(
        self, test_paths: DataPaths
    ) -> None:
        # Security 1 carries G2 in Feb and G1 from March. G2's Feb report would be in force
        # from June, but in June the security carries G1, whose March report starts in July.
        rows = pl.concat(
            [
                _rows([(1, "G2", XX, D(2000, 2, 29), D(2000, 2, 29))]),
                _rows([(1, "G1", XX, D(2000, 3, 31), D(2000, 12, 31))]),
            ]
        )
        _roa_inputs(
            test_paths,
            rows,
            quarterly=[("G2", D(2000, 2, 29), 0.01), ("G1", self.Q1, 0.02)],
        )
        out = _roa(test_paths, rows)  # also asserts (id, eom) is unique
        assert (1, D(2000, 6, 30)) not in out
        for m in (D(2000, 7, 31), D(2000, 8, 31), D(2000, 9, 30)):
            assert out[(1, m)] == 0.02 * QTR_TO_ANNUAL_SCALE

    def test_us_rows_never_take_the_exus_value(self, test_paths: DataPaths) -> None:
        # G1 is carried by a non-US and a US security; the US one has no comp_fundq rows.
        rows = _rows(
            [
                (1, "G1", XX, D(2000, 3, 31), D(2000, 12, 31)),
                (4, "G1", USA, D(2000, 3, 31), D(2000, 12, 31)),
            ]
        )
        _roa_inputs(test_paths, rows, quarterly=[("G1", self.Q1, 0.02)])
        out = _roa(test_paths, rows)
        assert (1, D(2000, 7, 31)) in out
        assert not any(i == 4 for i, _ in out)


def _annual_inputs(paths: DataPaths, ann: list[tuple] = ()) -> None:
    """Four firms with one annual report (FYE 1999-12-31, NOA 0.5, GP_ADJ 0.3) each:
    G1 US CRSP (id 1), G2 US Compustat (id 2), G3 ex US (id 3), G4 US CRSP with SY's
    linked screen met (id 4: linked acc_std_ann reports at FYE and 12 months earlier).
    ann: (gvkey, datadate, rdq) for announcement_dates."""
    msf = []
    for i, c, src in [(1, USA, 1), (2, USA, 0), (3, XX, 0), (4, USA, 1)]:
        for e in (D(1998, 12, 31), D(1999, 12, 31), D(2000, 6, 30)):
            msf.append((i, f"G{i}", e, c, src, 0.01, 1))
    _write(
        paths,
        "world_msf.parquet",
        pl.DataFrame(
            msf,
            schema={
                "id": pl.Int64,
                "gvkey": pl.Utf8,
                "eom": T,
                "excntry": pl.Utf8,
                "source_crsp": pl.Int64,
                "ret": pl.Float64,
                "ret_lag_dif": pl.Int64,
            },
            orient="row",
        ),
    )
    ach = {
        "gvkey": [f"G{i}" for i in (1, 2, 3, 4)],
        "datadate": [D(1999, 12, 31)] * 4,
        "public_date": [D(1999, 12, 31)] * 4,
        **{c: [None] * 4 for c in SY_ANNUAL_JKP_CHAR.values()},
    }
    ach["noai_at"] = [0.5] * 4
    ach["gp_at"] = [0.3] * 4
    _write(
        paths,
        "achars_world.parquet",
        pl.DataFrame(
            ach,
            schema={"gvkey": pl.Utf8, "datadate": T, "public_date": T}
            | dict.fromkeys(SY_ANNUAL_JKP_CHAR.values(), pl.Float64),
        ),
    )
    items = dict.fromkeys(["act", "che", "lct", "dlc", "txp", "dp", "at"], 1.0)
    _write(
        paths,
        "acc_std_ann.parquet",
        pl.DataFrame(
            [
                {"gvkey": "G4", "curcd": "USD", "datadate": d, "source": "c", **items}
                for d in (D(1998, 12, 31), D(1999, 12, 31))
            ]
        ),
    )
    _write(
        paths,
        "announcement_dates.parquet",
        pl.DataFrame(list(ann), schema={"gvkey": pl.Utf8, "datadate": T, "rdq": T}, orient="row"),
    )
    _write(
        paths,
        "market_chars_m.parquet",
        pl.DataFrame(
            {"id": [1], "eom": [D(2000, 6, 30)], "ret_12_1": [None], "eqnpo_12m": [None]},
            schema={"id": pl.Int64, "eom": T, "ret_12_1": pl.Float64, "eqnpo_12m": pl.Float64},
        ),
    )


def _msf_universe(paths: DataPaths) -> pl.LazyFrame:
    """The universe columns the anomaly stages read, from the staged world_msf rows."""
    return pl.scan_parquet(paths.interim_dir / "world_msf.parquet").select(
        "id",
        "gvkey",
        "eom",
        ret=pl.when(pl.col("ret_lag_dif") == 1).then("ret"),
        us=pl.col("excntry") == USA,
        crsp=pl.col("source_crsp") == 1,
    )


class TestComputeSyAnnualAnomalies:
    def test_report_screens_null_values_only_for_us_crsp_securities(
        self, test_paths: DataPaths
    ) -> None:
        _annual_inputs(test_paths)
        universe = _msf_universe(test_paths)
        out = compute_sy_annual_anomalies(test_paths, universe).sort("id")
        # id 1 (US CRSP, linked screen fails): NOA nulled, GP_ADJ (no screen) kept.
        # id 2 (US Compustat), id 3 (ex US): JKP's NOA kept. id 4 (US CRSP, screen met): kept.
        assert out["id"].to_list() == [1, 2, 3, 4]
        assert out["NOA"].to_list() == [None, 0.5, 0.5, 0.5]
        assert out["GP_ADJ"].to_list() == [0.3] * 4

    def test_report_links_to_securities_carrying_the_gvkey_at_fiscal_year_end(
        self, test_paths: DataPaths
    ) -> None:
        _annual_inputs(test_paths)
        # id 5 carries G3 in June 2000 only, not in the fiscal year-end month (Dec 1999).
        msf = pl.read_parquet(test_paths.interim_dir / "world_msf.parquet")
        late = msf.filter(pl.col("id") == 3, pl.col("eom") == D(2000, 6, 30)).with_columns(
            id=pl.lit(5, pl.Int64)
        )
        _write(test_paths, "world_msf.parquet", pl.concat([msf, late]))
        universe = _msf_universe(test_paths).filter(pl.col("id").is_in([3, 5]))
        out = compute_sy_annual_anomalies(test_paths, universe)
        assert out["id"].to_list() == [3]

    @pytest.mark.parametrize(
        ("rdq", "ex_us_sorts"), [(D(2000, 3, 15), True), (D(2000, 6, 1), False)]
    )
    def test_ex_us_report_sorts_from_the_month_after_its_announcement(
        self, test_paths: DataPaths, rdq: date, ex_us_sorts: bool
    ) -> None:
        """The FYE 1999 reports sort from May 2000. Announced in March, the ex-US report
        (id 3) sorts in June 2000; announced in June, it first sorts in July. The US
        report of G2 (id 2), announced in June, keeps SY's fixed lag."""
        fye = D(1999, 12, 31)
        _annual_inputs(test_paths, ann=[("G2", fye, rdq), ("G3", fye, rdq)])
        out = compute_sy_annual_anomalies(test_paths, _msf_universe(test_paths))
        assert out["id"].sort().to_list() == ([1, 2, 3, 4] if ex_us_sorts else [1, 2, 4])


class TestSyMarketAnomalies:
    def test_momentum_needs_full_window_only_for_us_crsp(self, test_paths: DataPaths) -> None:
        # Source month Nov 2000 needs a return in each of the 11 months before it. Every
        # security lacks one (Feb 2000) except id 2.
        months = _month_ends(D(1999, 12, 31), D(2000, 12, 31))
        spec = [(1, USA, 1), (2, USA, 1), (3, XX, 0), (4, USA, 0)]
        msf = [
            (i, f"G{i}", e, c, s, 0.01, 2 if (e == D(2000, 2, 29) and i != 2) else 1)
            for i, c, s in spec
            for e in months
        ]
        _write(
            test_paths,
            "world_msf.parquet",
            pl.DataFrame(
                msf,
                schema={
                    "id": pl.Int64,
                    "gvkey": pl.Utf8,
                    "eom": T,
                    "excntry": pl.Utf8,
                    "source_crsp": pl.Int64,
                    "ret": pl.Float64,
                    "ret_lag_dif": pl.Int64,
                },
                orient="row",
            ),
        )
        _write(
            test_paths,
            "market_chars_m.parquet",
            pl.DataFrame(
                [(i, e, 0.1 * i, 0.0) for i, _, _ in spec for e in months],
                schema={
                    "id": pl.Int64,
                    "eom": T,
                    "ret_12_1": pl.Float64,
                    "eqnpo_12m": pl.Float64,
                },
                orient="row",
            ),
        )
        universe = _msf_universe(test_paths)
        out = (
            compute_sy_market_anomalies(test_paths, universe)
            .filter(pl.col("eom") == D(2000, 12, 31))
            .sort("id")
        )
        # US CRSP without the full window (id 1): null. Full window (id 2), US Compustat
        # (id 4) and ex US (id 3): JKP's ret_12_1 at t-1.
        assert out["MOMENTUM"].to_list() == [
            None,
            pytest.approx(0.2),
            pytest.approx(0.3),
            pytest.approx(0.4),
        ]


class TestComputeSyAnnouncedAnomalies:
    def test_distress_reaches_only_securities_carrying_the_gvkey_at_the_report_period_end(
        self, test_paths: DataPaths, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        jun = D(2000, 6, 30)
        mar = D(2000, 3, 31)
        pl.DataFrame(
            {
                "id": [1, 2],
                "eom": [jun, jun],
                "distress": [1.5, 1.5],
                "distress_datadate": [mar, mar],
                "distress_market_id": [1, 2],
            },
            schema={
                "id": pl.Int64,
                "eom": T,
                "distress": pl.Float64,
                "distress_datadate": T,
                "distress_market_id": pl.Int64,
            },
        ).write_parquet(test_paths.interim_dir / "distress.parquet")
        monkeypatch.setattr(
            af,
            "compute_sy_roa",
            lambda paths, security_months, us_quarterly_roa: pl.LazyFrame(
                schema={"id": pl.Int64, "eom": T, "ROA": pl.Float64}
            ),
        )
        monkeypatch.setattr(af, "compute_sy_us_quarterly_roa", lambda paths: None)
        # Both securities carry G1 in June, each with 12 months of history; only id 1
        # carried it in the period-end month (id 2 carried G2 before June).
        months = (
            pl.date_range(D(1999, 7, 1), D(2000, 6, 1), "1mo", eager=True).dt.month_end().to_list()
        )
        spec = [(1, "G1", e) for e in months] + [(2, "G1" if e == jun else "G2", e) for e in months]
        universe = pl.DataFrame(
            [(i, g, XX, e, 0, True, False, True) for i, g, e in spec],
            schema={
                "id": pl.Int64,
                "gvkey": pl.Utf8,
                "excntry": pl.Utf8,
                "eom": T,
                "source_crsp": pl.Int64,
                "scored": pl.Boolean,
                "sy_univ": pl.Boolean,
                "main_sample": pl.Boolean,
            },
            orient="row",
        )
        _write(
            test_paths,
            "world_msf.parquet",
            universe.select("id", "gvkey", "excntry", "eom", "source_crsp"),
        )
        out = compute_sy_announced_anomalies(test_paths, universe.lazy())
        assert out.filter(pl.col("DISTRESS").is_not_null()).select("id", "eom").rows() == [(1, jun)]
