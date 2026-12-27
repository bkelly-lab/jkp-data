"""
Tests for the risk-free rate of months that neither CRSP nor Fama-French covers yet (#407).

CRSP's T-bill return ends with the CRSP data and the Fama-French rate is published after a
month ends, so the newest months have neither. They get one from the Treasury's 4-week bill.
"""

import http.client
import io
import urllib.error
from datetime import date, timedelta
from decimal import Decimal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jkp.data import treasury
from jkp.data.aux_functions import (
    add_rf_and_exchange_data_to_temporary_sf,
    fill_missing_risk_free_rates,
    gen_raw_data_dfs,
)
from jkp.data.config import TREASURY_MAX_QUOTE_AGE_DAYS
from jkp.data.treasury import treasury_risk_free_rates


def _ff(rows):
    return pl.LazyFrame(rows, schema={"date": pl.Date, "rf": pl.Float64}, orient="row")


def _mcti(rows):
    return pl.LazyFrame(rows, schema={"caldt": pl.Date, "t30ret": pl.Float64}, orient="row")


FF = [(date(2026, month, 1), 0.0031) for month in range(1, 10)] + [(date(2026, 10, 1), 0.0032)]
MCTI = [(date(2025, 11, 28), 0.0041), (date(2025, 12, 31), 0.0042)]
# Treasury 4-week coupon equivalent yields on the last business day of a month
QUOTES = {
    date(2025, 12, 31): 3.65,
    date(2026, 1, 30): 3.70,
    date(2026, 10, 30): 3.98,
    date(2026, 11, 30): 4.19,
}


def _feed(quotes):
    """The parts of the Treasury's XML that matter. The discount rate must not be read."""
    rows = "".join(
        "<entry><content><m:properties>"
        f'<d:INDEX_DATE m:type="Edm.DateTime">{day}T00:00:00</d:INDEX_DATE>'
        '<d:ROUND_B1_CLOSE_4WK_2 m:type="Edm.Double">9.99</d:ROUND_B1_CLOSE_4WK_2>'
        + (
            '<d:ROUND_B1_YIELD_4WK_2 m:null="true" />'
            if value is None
            else f'<d:ROUND_B1_YIELD_4WK_2 m:type="Edm.Double">{value}</d:ROUND_B1_YIELD_4WK_2>'
        )
        + "</m:properties></content></entry>"
        for day, value in quotes.items()
    )
    return (
        '<?xml version="1.0" encoding="utf-8"?><feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:d="http://schemas.microsoft.com/ado/2007/08/dataservices" '
        'xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata">'
        f"{rows}</feed>"
    ).encode()


class FakeTreasury:
    """Stands in for the Treasury site and time.sleep. No test touches the network."""

    def __init__(self):
        self.quotes = dict(QUOTES)
        self.failures = []  # one per request: an exception to raise or bytes to return
        self.urls, self.timeouts, self.waits = [], [], []

    def urlopen(self, url, timeout=None):
        self.urls.append(url)
        self.timeouts.append(timeout)
        if self.failures:
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return io.BytesIO(failure)
        year = int(url.rsplit("=", 1)[1])
        return io.BytesIO(_feed({d: v for d, v in self.quotes.items() if d.year == year}))


@pytest.fixture(autouse=True)
def site(monkeypatch):
    fake = FakeTreasury()
    monkeypatch.setattr(treasury.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setattr(treasury.time, "sleep", fake.waits.append)
    return fake


@pytest.mark.unit
class TestTreasuryRiskFreeRates:
    def test_last_quote_of_the_month_before_times_the_days_in_the_month(self, site):
        """November has 30 days and December 31. Earlier and later quotes are not used."""
        site.quotes |= {date(2026, 10, 29): 5.0, date(2026, 11, 2): 6.0, date(2026, 12, 1): 7.0}
        rates = treasury_risk_free_rates([date(2026, 11, 30), date(2026, 12, 31)])
        assert rates == pytest.approx([0.0398 * 30 / 365, 0.0419 * 31 / 365], rel=1e-12)

    def test_any_day_of_the_month_and_any_order(self):
        rates = treasury_risk_free_rates([date(2026, 12, 1), date(2026, 11, 15)])
        assert rates == pytest.approx([0.0419 * 31 / 365, 0.0398 * 30 / 365], rel=1e-12)

    def test_january_uses_the_december_quote_of_the_year_before(self, site):
        rates = treasury_risk_free_rates([date(2026, 1, 31)])
        assert rates == pytest.approx([0.0365 * 31 / 365], rel=1e-12)
        assert [url.rsplit("=", 1)[1] for url in site.urls] == ["2025"]

    def test_leap_february(self, site):
        site.quotes = {date(2028, 1, 31): 3.0}
        assert treasury_risk_free_rates([date(2028, 2, 29)]) == pytest.approx([0.03 * 29 / 365])

    def test_each_year_is_downloaded_once_with_a_timeout(self, site):
        treasury_risk_free_rates(
            [date(2026, 1, 31), date(2026, 2, 28), date(2026, 11, 30), date(2026, 12, 31)]
        )
        base = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
            "?data=daily_treasury_bill_rates&field_tdr_date_value="
        )
        assert site.urls == [base + "2025", base + "2026"]
        assert all(site.timeouts)

    def test_a_day_without_a_yield_is_skipped(self, site):
        """The feed has such days, e.g. 2009-12-21."""
        site.quotes = {date(2026, 11, 27): 4.0, date(2026, 11, 30): None}
        assert treasury_risk_free_rates([date(2026, 12, 31)]) == pytest.approx([0.04 * 31 / 365])

    @pytest.mark.parametrize("value", [0.0, -0.04])
    def test_zero_and_negative_yields_are_rates(self, site, value):
        """The 4-week yield was -0.04 on 2020-03-25."""
        site.quotes = {date(2020, 3, 31): value}
        rates = treasury_risk_free_rates([date(2020, 4, 30)])
        assert rates == pytest.approx([value / 100 * 30 / 365])

    def test_oldest_quote_that_counts(self, site):
        assert TREASURY_MAX_QUOTE_AGE_DAYS == 5
        month_end = date(2026, 11, 30)
        site.quotes = {month_end - timedelta(days=5): 4.0}
        assert treasury_risk_free_rates([date(2026, 12, 31)]) == pytest.approx([0.04 * 31 / 365])
        site.quotes = {month_end - timedelta(days=6): 4.0, date(2026, 12, 1): 4.0}
        with pytest.raises(ValueError, match="No risk-free rate for 2026-12.*through 2026-11-30"):
            treasury_risk_free_rates([date(2026, 12, 31)])

    @pytest.mark.parametrize(
        "failure",
        [
            urllib.error.URLError("down"),
            TimeoutError("slow"),
            http.client.IncompleteRead(b""),
            b"<html><p>Maintenance</html>",
            b"<html><p>Maintenance</p></html>",
            _feed({date(2026, 11, 30): None}),
            _feed({date(2026, 11, 30): "N/A"}),
            _feed({"": 4.19}),
        ],
    )
    def test_a_failed_download_is_tried_again(self, site, failure):
        site.failures = [failure] * 3
        assert treasury_risk_free_rates([date(2026, 12, 31)]) == pytest.approx([0.0419 * 31 / 365])
        assert site.waits == [10, 60, 240]
        assert len(site.urls) == 4

    def test_four_failures_stop_the_build(self, site):
        site.failures = [urllib.error.URLError("down")] * 5
        with pytest.raises(RuntimeError, match="2026 Treasury bill rates.*down"):
            treasury_risk_free_rates([date(2026, 12, 31)])
        assert len(site.urls) == 4

    def test_a_file_without_rates_stops_the_build(self, site):
        """The error names the file, not the month: the Treasury may have changed its format."""
        site.failures = [_feed({})] * 4
        with pytest.raises(RuntimeError, match="2026 Treasury bill rates.*no 4-week rates.*URL"):
            treasury_risk_free_rates([date(2026, 12, 31)])


NOV, DEC = 0.0398 * 30 / 365, 0.0419 * 31 / 365
JAN, FEB = 0.0365 * 31 / 365, 0.0370 * 28 / 365


def _assert_rows(out, expected):
    assert out["date"].to_list() == [day for day, _ in expected]
    assert out["rf"].to_list() == pytest.approx([rate for _, rate in expected], rel=1e-12)


@pytest.mark.unit
class TestFillMissingRiskFreeRates:
    def test_missing_months_get_the_treasury_rate(self, capsys):
        out = fill_missing_risk_free_rates(_ff(FF), _mcti(MCTI), date(2026, 12, 24)).collect()
        _assert_rows(out, [*FF, (date(2026, 11, 30), NOV), (date(2026, 12, 31), DEC)])
        assert "2026-11 0.003271, 2026-12 0.003559" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "end_date", [date(2025, 12, 31), date(2026, 10, 1), date(2026, 10, 31)]
    )
    def test_no_download_and_no_change_when_every_month_has_a_rate(self, site, end_date):
        out = fill_missing_risk_free_rates(_ff(FF), _mcti(MCTI), end_date).collect()
        assert_frame_equal(out, _ff(FF).collect())
        assert site.urls == []

    def test_an_end_date_on_the_first_of_a_month_includes_that_month(self):
        out = fill_missing_risk_free_rates(_ff(FF), _mcti(MCTI), date(2026, 11, 1)).collect()
        _assert_rows(out, [*FF, (date(2026, 11, 30), NOV)])

    def test_a_fama_french_row_without_a_rate_is_kept_when_no_month_is_missing(self, capsys):
        ff = _ff([(date(2025, 11, 1), 0.0039), (date(2025, 12, 1), None)])
        out = fill_missing_risk_free_rates(ff, _mcti(MCTI), date(2025, 12, 31)).collect()
        assert_frame_equal(out, ff.collect())
        assert capsys.readouterr().out == ""

    @pytest.mark.parametrize("rf_type", [pl.Decimal(10, 4), pl.Float64])
    def test_numeric_types_can_differ(self, rf_type):
        ff = pl.LazyFrame({"date": [date(2025, 12, 1)], "rf": [Decimal("0.0039")]})
        out = fill_missing_risk_free_rates(
            ff.cast({"rf": rf_type}), _mcti([]), date(2026, 1, 31)
        ).collect()
        _assert_rows(out, [(date(2025, 12, 1), 0.0039), (date(2026, 1, 31), JAN)])

    def test_month_with_only_a_crsp_rate_is_not_filled(self):
        ff = [(date(2025, 11, 1), 0.0039)]
        out = fill_missing_risk_free_rates(_ff(ff), _mcti(MCTI), date(2026, 1, 15)).collect()
        _assert_rows(out, [*ff, (date(2026, 1, 31), JAN)])

    def test_rows_without_a_rate_do_not_count_as_known(self):
        ff = [*FF, (date(2026, 11, 1), None)]
        mcti = [*MCTI, (date(2026, 11, 30), None)]
        out = fill_missing_risk_free_rates(_ff(ff), _mcti(mcti), date(2026, 11, 30)).collect()
        _assert_rows(out, [*FF, (date(2026, 11, 30), NOV)])

    def test_a_gap_between_known_months_is_filled(self):
        """Each table has a gap; only the month missing from both is filled."""
        ff = [(date(2025, 11, 1), 0.003), (date(2026, 1, 1), None), (date(2026, 2, 1), 0.003)]
        mcti = [(date(2025, 12, 31), 0.004)]
        out = fill_missing_risk_free_rates(_ff(ff), _mcti(mcti), date(2026, 2, 28)).collect()
        _assert_rows(out, [ff[0], ff[2], (date(2026, 1, 31), JAN)])

    def test_months_after_the_end_date_do_not_matter(self, site):
        ff = [(date(2025, 12, 1), 0.003), (date(2026, 2, 1), 0.003)]
        out = fill_missing_risk_free_rates(_ff(ff), _mcti([]), date(2025, 12, 15)).collect()
        assert out.rows() == ff
        assert site.urls == []

    def test_months_before_the_first_rate_are_left_alone(self, site):
        ff = [(date(2025, 12, 1), 0.003)]
        out = fill_missing_risk_free_rates(_ff(ff), _mcti([]), date(2025, 12, 31)).collect()
        assert out.rows() == ff
        assert site.urls == []

    def test_a_month_that_no_source_covers_stops_the_build(self, site):
        site.quotes = {date(2026, 10, 30): 3.98}
        with pytest.raises(ValueError, match="No risk-free rate for 2026-12"):
            fill_missing_risk_free_rates(_ff(FF), _mcti(MCTI), date(2026, 12, 24))

    @pytest.mark.parametrize("ff_rows", [[], [(date(2026, 2, 1), 0.003)]])
    def test_no_rate_at_all(self, ff_rows):
        with pytest.raises(ValueError, match="No risk-free rate through 2026-01"):
            fill_missing_risk_free_rates(_ff(ff_rows), _mcti([]), date(2026, 1, 31))


@pytest.mark.unit
def test_gen_raw_data_dfs_fills_the_rate_through_the_end_date(test_paths, monkeypatch):
    """The pipeline step writes the filled table, using END_DATE and the CRSP T-bill months."""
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
    ff = [(date(2025, 11, 1), 0.0039)]
    _ff(ff).collect().write_parquet(raw / "ff_factors_monthly.parquet")

    gen_raw_data_dfs(test_paths)

    _assert_rows(
        pl.read_parquet(out_dir / "ff_factors_monthly.parquet"),
        [*ff, (date(2026, 1, 31), JAN), (date(2026, 2, 28), FEB)],
    )
    assert pl.read_parquet(out_dir / "crsp_mcti_t30ret.parquet").rows() == MCTI


@pytest.mark.unit
@pytest.mark.parametrize(("freq", "scale"), [("m", 1), ("d", 21)])
def test_excess_returns_exist_in_a_month_without_a_published_rate(
    test_paths, monkeypatch, freq, scale
):
    raw = test_paths.interim_dir / "raw_data_dfs"
    raw.mkdir(parents=True, exist_ok=True)
    _mcti(MCTI).collect().write_parquet(raw / "crsp_mcti_t30ret.parquet")
    fill_missing_risk_free_rates(_ff(FF), _mcti(MCTI), date(2026, 12, 24)).collect().write_parquet(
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
        [0.01 - 0.0042 / scale, 0.01 - 0.0032 / scale, 0.01 - DEC / scale]
    )
