"""Regenerate the DHS golden parquets.

Mirrors ``generate_hxz_golden.py`` for ``gen_dhs_data``: generates the synthetic
WRDS slices into a temporary directory, builds the announcement dates and returns,
runs the builder on them, and writes the results under ``tests/golden/fixtures/dhs/``.

Usage:
    uv run python -m tests.golden.generate_dhs_golden \\
        [--out tests/golden/fixtures/dhs]
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from jkp.data.aux_functions import (
    build_announcement_dates,
    build_trading_day_returns,
    compute_announcement_returns,
    gen_dhs_data,
)
from jkp.data.paths import DataPaths
from tests.golden._golden_helpers import stage_synthetic_slices
from tests.golden.generate_synthetic_wrds import write_synthetic_wrds

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "dhs"
OUTPUTS = (
    "dhs_factors_monthly.parquet",
    "dhs_factors_daily.parquet",
)


def regenerate(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        paths = DataPaths(base_dir=Path(tmp))
        paths.raw_tables_dir.mkdir(parents=True, exist_ok=True)
        paths.interim_dir.mkdir(parents=True, exist_ok=True)
        slices_dir = Path(tmp) / "synthetic_wrds"
        write_synthetic_wrds(slices_dir)
        stage_synthetic_slices(paths, slices_dir)
        build_announcement_dates(paths)
        compute_announcement_returns(paths)
        build_trading_day_returns(paths)
        gen_dhs_data(paths, *(paths.interim_dir / name for name in OUTPUTS))
        for name in OUTPUTS:
            shutil.copy2(paths.interim_dir / name, out_dir / name)
            print(f"wrote {out_dir / name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=GOLDEN_DIR, type=Path)
    args = ap.parse_args()
    regenerate(args.out)


if __name__ == "__main__":
    main()
