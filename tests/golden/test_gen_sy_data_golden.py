"""Golden-fixture regression test for ``gen_sy_data``.

Mirrors ``test_gen_ff_data_golden`` for the SY builder. Compares
``sy_factors_monthly.parquet``, ``sy_factors_daily.parquet`` and ``sy_scores.parquet``
against the committed golden parquets. The
synthetic inputs are generated once per session by the ``synthetic_wrds_dir``
fixture (``conftest.py``); nothing is committed.

Regenerate with:
    pytest tests/golden/test_gen_sy_data_golden.py --regen-golden -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jkp.data.aux_functions import (
    build_announcement_dates,
    build_trading_day_returns,
    compute_distress,
    gen_sy_data,
)
from jkp.data.paths import DataPaths
from tests.golden._golden_helpers import (
    regen_or_compare,
    stage_synthetic_slices,
)

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "sy"

OUTPUTS = {
    "sy_factors_monthly.parquet": ["excntry", "eom"],
    "sy_factors_daily.parquet": ["excntry", "date"],
    "sy_scores.parquet": ["id", "eom"],
}


@pytest.mark.regression
def test_gen_sy_data_golden(
    test_paths: DataPaths, synthetic_wrds_dir: Path, request: pytest.FixtureRequest
) -> None:
    stage_synthetic_slices(test_paths, synthetic_wrds_dir)
    build_announcement_dates(test_paths)
    compute_distress(test_paths)
    build_trading_day_returns(test_paths)
    gen_sy_data(test_paths, *(test_paths.interim_dir / name for name in OUTPUTS))

    regen = request.config.getoption("--regen-golden")
    failures: list[str] = []
    for name, keys in OUTPUTS.items():
        failures.extend(
            regen_or_compare(
                actual=test_paths.interim_dir / name,
                golden=GOLDEN_DIR / name,
                key_cols=keys,
                regen=regen,
            )
        )
    if regen:
        pytest.skip("regenerated golden parquets")
    assert not failures, "\n".join(failures)
