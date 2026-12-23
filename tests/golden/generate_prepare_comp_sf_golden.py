"""Generate golden fixtures for prepare_comp_sf().

Run with:
    uv run python -m tests.golden.generate_prepare_comp_sf_golden

Writes:
    tests/golden/fixtures/prepare_comp_sf/comp_dsf.parquet
    tests/golden/fixtures/prepare_comp_sf/comp_msf.parquet
and the same two files without the Compustat correction (suffix _uncorrected).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import polars as pl

from jkp.data.aux_functions import prepare_comp_sf
from jkp.data.paths import DataPaths
from tests.golden.prepare_comp_sf_inputs import write_all_inputs

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "prepare_comp_sf"


def main() -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for apply_correction, suffix in ((True, ""), (False, "_uncorrected")):
        with tempfile.TemporaryDirectory() as td:
            paths = DataPaths(base_dir=Path(td))
            write_all_inputs(paths)
            prepare_comp_sf(paths, "both", apply_correction=apply_correction)
            for name in ("comp_dsf", "comp_msf"):
                df = pl.read_parquet(paths.interim_dir / f"{name}.parquet")
                df.write_parquet(GOLDEN_DIR / f"{name}{suffix}.parquet")
                print(f"{name}{suffix}.parquet: {df.height} rows")


if __name__ == "__main__":
    main()
