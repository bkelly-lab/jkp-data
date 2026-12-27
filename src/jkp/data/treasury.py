"""Risk-free rates from the US Treasury's daily bill rates.

Used for the newest months, which neither CRSP nor Fama-French covers yet.
Feed: https://home.treasury.gov/treasury-daily-interest-rate-xml-feed (no API key needed).
"""

from __future__ import annotations

import calendar
import http.client
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from datetime import date, timedelta

from .config import TREASURY_MAX_QUOTE_AGE_DAYS

_FEED_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_bill_rates&field_tdr_date_value={year}"
)
_ROW = "{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties"
_COLUMN = "{http://schemas.microsoft.com/ado/2007/08/dataservices}"
_TIMEOUT_SECONDS = 60
# Waits before each new attempt. The feed is read after the long WRDS download, so be patient.
_RETRY_WAITS_SECONDS = (10, 60, 240)


def _parse_feed(xml: bytes) -> dict[date, float]:
    """Return {day: 4-week coupon equivalent yield, in percent a year}; days without one are left out.

    Raises ValueError when there are none at all: the site sent another page or changed the format.
    """
    yields = {}
    for row in ET.fromstring(xml).iter(_ROW):
        value = row.findtext(f"{_COLUMN}ROUND_B1_YIELD_4WK_2")
        if value:
            day = date.fromisoformat(row.findtext(f"{_COLUMN}INDEX_DATE", "")[:10])
            yields[day] = float(value)
    if not yields:
        raise ValueError("the file has no 4-week rates")
    return yields


def _download_year(year: int) -> dict[date, float]:
    """Download one year of 4-week yields. Raises RuntimeError when every attempt fails."""
    url = _FEED_URL.format(year=year)
    for wait in (*_RETRY_WAITS_SECONDS, None):
        try:
            with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
                return _parse_feed(response.read())
        except (OSError, http.client.HTTPException, ET.ParseError, ValueError) as error:
            if wait is None:
                raise RuntimeError(
                    f"Could not download the {year} Treasury bill rates, which are needed for months "
                    f"without a CRSP or Fama-French risk-free rate: {error}. URL: {url}"
                ) from error
            print(f"Treasury bill rates for {year}: {error}. Retrying in {wait} s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def treasury_risk_free_rates(months: Iterable[date]) -> list[float]:
    """
    Description:
        Monthly risk-free rates, as decimals, from the Treasury's 4-week bill.

    Steps:
        1) For each month (any day in it), take the last 4-week coupon equivalent yield quoted in
           the month before: the rate an investor could lock in at the start of the month.
        2) Raise ValueError if that quote is missing or more than TREASURY_MAX_QUOTE_AGE_DAYS days
           before the end of that month.
        3) Convert percent a year to a monthly rate: yield / 100 * days in the month / 365.

    Output:
        One rate per month, in the order given.
    """
    months = list(months)
    previous_month_ends = [month.replace(day=1) - timedelta(days=1) for month in months]
    yields = {}
    for year in sorted({day.year for day in previous_month_ends}):
        yields.update(_download_year(year))

    rates = []
    for month, month_end in zip(months, previous_month_ends, strict=True):
        quote_days = [
            day
            for day in yields
            if month_end - timedelta(days=TREASURY_MAX_QUOTE_AGE_DAYS) <= day <= month_end
        ]
        if not quote_days:
            raise ValueError(
                f"No risk-free rate for {month:%Y-%m}: CRSP and Fama-French have none, and the "
                f"Treasury has no 4-week bill rate for the last {TREASURY_MAX_QUOTE_AGE_DAYS} days "
                f"through {month_end}"
            )
        days_in_month = calendar.monthrange(month.year, month.month)[1]
        rates.append(yields[max(quote_days)] / 100 * days_in_month / 365)
    return rates
