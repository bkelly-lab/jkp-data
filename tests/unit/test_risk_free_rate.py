"""
Tests for carry_risk_free_rate_forward.

CRSP's T-bill return ends with the CRSP data and the Fama-French rate is published after
a month ends, so the newest months have neither. They get the last known rate (#407).
"""

from datetime import date
from decimal import Decimal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jkp.data.aux_functions import (
    add_rf_and_exchange_data_to_temporary_sf,
    carry_risk_free_rate_forward,
    gen_raw_data_dfs,
)
from jkp.data.config import RF_MAX_CARRY_MONTHS


def _ff(rows):
    return pl.LazyFrame(rows, schema={"date": pl.Date, "rf": pl.Float64}, orient="row")


def _mcti(rows):
    return pl.LazyFrame(rows, schema={"caldt": pl.Date, "t30ret": pl.Float64}, orient="row")


FF = [(date(2026, month, 1), 0.0031) for month in range(1, 10)] + [(date(2026, 10, 1), 0.0032)]
MCTI = [(date(2025, 11, 28), 0.0041), (date(2025, 12, 31), 0.0042)]


@pytest.mark.unit
class TestCarryRiskFreeRateForward:
    def test_missing_months_get_the_last_rate(self):
        out = carry_risk_free_rate_forward(_ff(FF), _mcti(MCTI), date(2026, 12, 24)).collect()
        assert out.rows() == [
            *FF,
            (date(2026, 11, 30), 0.0032),
            (date(2026, 12, 31), 0.0032),
        ]

    @pytest.mark.parametrize(
        "end_date", [date(2025, 12, 31), date(2026, 10, 1), date(2026, 10, 31)]
    )
    def test_nothing_changes_when_every_month_has_a_rate(self, end_date):
        out = carry_risk_free_rate_forward(_ff(FF), _mcti(MCTI), end_date).collect()
        assert_frame_equal(out, _ff(FF).collect())

    def test_a_fama_french_row_without_a_rate_is_kept_when_no_month_is_missing(self, capsys):
        ff = _ff([(date(2025, 11, 1), 0.0039), (date(2025, 12, 1), None)])
        out = carry_risk_free_rate_forward(ff, _mcti(MCTI), date(2025, 12, 31)).collect()
        assert_frame_equal(out, ff.collect())
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize(
        ("rf_type", "t30ret_type"),
        [(pl.Decimal(10, 4), pl.Float64), (pl.Float64, pl.Decimal(10, 4))],
    )
    def test_numeric_types_can_differ(self, rf_type, t30ret_type):
        ff = pl.LazyFrame({"date": [date(2025, 11, 1)], "rf": [Decimal("0.0039")]})
        mcti = pl.LazyFrame({"caldt": [date(2025, 12, 31)], "t30ret": [Decimal("0.0042")]})
        out = carry_risk_free_rate_forward(
            ff.cast({"rf": rf_type}), mcti.cast({"t30ret": t30ret_type}), date(2026, 1, 31)
        ).collect()
        assert out.rows() == [(date(2025, 11, 1), 0.0039), (date(2026, 1, 31), 0.0042)]

    def test_crsp_rate_is_carried_when_it_is_the_newest(self):
        ff = [(date(2025, 11, 1), 0.0039)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti(MCTI), date(2026, 1, 15)).collect()
        assert out.rows() == [*ff, (date(2026, 1, 31), 0.0042)]

    def test_crsp_rate_wins_when_both_have_the_last_month(self):
        ff = [(date(2025, 12, 1), 0.0039)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti(MCTI), date(2026, 1, 31)).collect()
        assert out.rows() == [*ff, (date(2026, 1, 31), 0.0042)]

    def test_crsp_rate_wins_over_two_years_of_both(self):
        """With 24 months in both tables, a sort by month alone puts Fama-French first."""
        months = pl.date_range(date(2024, 1, 1), date(2025, 12, 1), "1mo", eager=True)
        ff = pl.LazyFrame({"date": months, "rf": 0.003})
        mcti = pl.LazyFrame({"caldt": months.dt.month_end(), "t30ret": 0.004})
        out = carry_risk_free_rate_forward(ff, mcti, date(2026, 1, 31)).collect()
        assert out.row(-1) == (date(2026, 1, 31), 0.004)

    def test_rows_without_a_rate_do_not_count_as_known(self):
        ff = [*FF, (date(2026, 11, 1), None)]
        mcti = [*MCTI, (date(2026, 11, 30), None)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti(mcti), date(2026, 11, 30)).collect()
        assert out.rows() == [*FF, (date(2026, 11, 30), 0.0032)]

    def test_carry_from_a_short_month_keeps_month_ends(self):
        ff = [(date(2027, 2, 1), 0.003)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti([]), date(2027, 4, 5)).collect()
        assert out["date"].to_list()[1:] == [date(2027, 3, 31), date(2027, 4, 30)]

    def test_limit(self):
        """October is the last rate: three months later still works, four does not."""
        assert RF_MAX_CARRY_MONTHS == 3
        out = carry_risk_free_rate_forward(_ff(FF), _mcti(MCTI), date(2027, 1, 31)).collect()
        assert out.height == len(FF) + 3
        with pytest.raises(ValueError, match="2026-10, 4 months before"):
            carry_risk_free_rate_forward(_ff(FF), _mcti(MCTI), date(2027, 2, 1))

    def test_rates_after_the_end_date_are_not_used(self):
        """Nothing is known for December 2025, so it gets November's rate, not January's."""
        ff = [(date(2025, 11, 1), 0.003), (date(2026, 1, 1), 0.004)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti([]), date(2025, 12, 15)).collect()
        assert out.rows() == [*ff, (date(2025, 12, 31), 0.003)]

    @pytest.mark.parametrize("ff_rows", [[], [(date(2026, 2, 1), 0.003)]])
    def test_no_rate_at_all(self, ff_rows):
        with pytest.raises(ValueError, match="No risk-free rate through 2026-01"):
            carry_risk_free_rate_forward(_ff(ff_rows), _mcti([]), date(2026, 1, 31))

    @pytest.mark.parametrize("end_date", [date(2025, 6, 30), date(2025, 7, 31)])
    def test_gap_between_known_months_stops_the_build(self, end_date):
        """Each table has a gap; only the months missing from both are reported."""
        ff = [(date(2025, 1, 1), 0.003), (date(2025, 3, 1), None), (date(2025, 6, 1), 0.003)]
        mcti = [(date(2025, 2, 28), 0.004), (date(2025, 5, 30), 0.004)]
        with pytest.raises(ValueError, match="rate for 2025-03, 2025-04$"):
            carry_risk_free_rate_forward(_ff(ff), _mcti(mcti), end_date)

    def test_gap_after_the_end_date_is_ignored(self):
        ff = [(date(2025, 12, 1), 0.003), (date(2026, 2, 1), 0.003)]
        out = carry_risk_free_rate_forward(_ff(ff), _mcti([]), date(2025, 12, 31)).collect()
        assert out.rows() == ff


@pytest.mark.unit
def test_gen_raw_data_dfs_carries_the_rate_to_the_end_date(test_paths, monkeypatch):
    """The pipeline step writes the extended table, using END_DATE and the CRSP T-bill rate."""
    aux = "jkp.data.aux_functions."
    raw, out_dir = test_paths.raw_tables_dir, test_paths.interim_dir / "raw_data_dfs"
    out_dir.mkdir(parents=True, exist_ok=True)
    empty = pl.LazyFrame({"x": []})
    for name in ("sic_naics_aux", "comp_hgics_aux", "sec_info_aux", "ex_country_aux"):
        monkeypatch.setattr(aux + name, lambda path: empty)
    for name in (
        "gen_firmshares",
        "header_aux",
        "gen_prihist_files",
        "gen_fx1",
        "aug_msf_v2",
        "gen_crsp_sf",
    ):
        monkeypatch.setattr(aux + name, lambda *args: None)
    monkeypatch.setattr(aux + "END_DATE", date(2026, 2, 28))

    def write(name, columns):
        pl.DataFrame(schema=dict.fromkeys(columns.split(), pl.String)).write_parquet(raw / name)

    write(
        "crsp_stksecurityinfohist.parquet",
        "permno permco secinfostartdt secinfoenddt siccd naics",
    )
    write(
        "crsp_stkdelists.parquet",
        "delret delactiontype delstatustype delreasontype delpaymenttype permno delistingdt",
    )
    write("comp_r_ex_codes.parquet", "exchgdesc exchgcd")
    pl.DataFrame(
        {
            "indno": [1000708, 1000708],
            "mthcaldt": [d for d, _ in MCTI],
            "mthtotret": [r for _, r in MCTI],
            "mthtotind": [1.0, 1.0],
        }
    ).write_parquet(raw / "crsp_indmthseriesdata_ind.parquet")
    pl.DataFrame({"indno": [1000708], "indnm": ["T30"]}).write_parquet(
        raw / "crsp_indseriesinfohdr_ind.parquet"
    )
    ff = [(date(2025, 11, 1), 0.0039), (date(2025, 12, 1), 0.0038)]
    _ff(ff).collect().write_parquet(raw / "ff_factors_monthly.parquet")

    gen_raw_data_dfs(test_paths)

    assert pl.read_parquet(out_dir / "ff_factors_monthly.parquet").rows() == [
        *ff,
        (date(2026, 1, 31), 0.0042),
        (date(2026, 2, 28), 0.0042),
    ]
    assert pl.read_parquet(out_dir / "crsp_mcti_t30ret.parquet").rows() == MCTI


@pytest.mark.unit
@pytest.mark.parametrize(("freq", "scale"), [("m", 1), ("d", 21)])
def test_excess_returns_exist_in_a_month_without_a_published_rate(
    test_paths, monkeypatch, freq, scale
):
    raw = test_paths.interim_dir / "raw_data_dfs"
    raw.mkdir(parents=True, exist_ok=True)
    _mcti(MCTI).collect().write_parquet(raw / "crsp_mcti_t30ret.parquet")
    carry_risk_free_rate_forward(_ff(FF), _mcti(MCTI), date(2026, 12, 24)).collect().write_parquet(
        raw / "ff_factors_monthly.parquet"
    )
    monkeypatch.setattr(
        "jkp.data.aux_functions.comp_exchanges",
        lambda paths: pl.DataFrame(
            {"exchg": [11], "excntry": ["USA"]}, schema_overrides={"exchg": pl.Int64}
        ),
    )
    sf = pl.LazyFrame(
        {
            "datadate": [date(2025, 12, 31), date(2026, 10, 30), date(2026, 12, 24)],
            "ret": [0.01, 0.01, 0.01],
            "exchg": [11, 11, 11],
        }
    )
    out = add_rf_and_exchange_data_to_temporary_sf(test_paths, freq, sf).collect()
    assert out.sort("datadate")["ret_exc"].to_list() == pytest.approx(
        [0.01 - 0.0042 / scale, 0.01 - 0.0032 / scale, 0.01 - 0.0032 / scale]
    )
