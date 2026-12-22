"""Golden-fixture regression test for ``gen_ff_data``.

Runs the real builder against the generated synthetic slices and
compares ``ff_factors_monthly.parquet`` and ``ff_factors_daily.parquet``
against the committed golden parquets
within ``rtol=1e-6, atol=1e-10`` (key columns matched exactly).

The synthetic inputs are generated once per session by the ``synthetic_wrds_dir``
fixture (``conftest.py``); nothing is committed and no real WRDS data is used
(see ``generate_synthetic_wrds.py``).

Regenerate goldens with:
    pytest tests/golden/test_gen_ff_data_golden.py --regen-golden -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jkp.data.aux_functions import (
    build_announcement_dates,
    build_trading_day_returns,
    gen_ff_data,
)
from jkp.data.paths import DataPaths
from tests.golden._golden_helpers import (
    regen_or_compare,
    stage_synthetic_slices,
)

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "ff"

OUTPUTS = {
    "ff_factors_monthly.parquet": ["excntry", "eom"],
    "ff_factors_daily.parquet": ["excntry", "date"],
}


@pytest.mark.regression
def test_gen_ff_data_golden(
    test_paths: DataPaths, synthetic_wrds_dir: Path, request: pytest.FixtureRequest
) -> None:
    stage_synthetic_slices(test_paths, synthetic_wrds_dir)
    build_announcement_dates(test_paths)
    build_trading_day_returns(test_paths)
    gen_ff_data(
        test_paths,
        monthly_factors_path=test_paths.interim_dir / "ff_factors_monthly.parquet",
        daily_factors_path=test_paths.interim_dir / "ff_factors_daily.parquet",
    )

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
