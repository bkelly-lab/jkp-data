"""
Tests for deterministic deduplication in the Compustat stock file pipeline.

Verifies that drop_duplicate_security_dates() resolves rows sharing {gvkey, iid, datadate}
with economically meaningful tie-breaking rules (issue #69): keep a valid price, then the
highest prcstd, a main exchange, the highest dolvol, and finally the first in the order of
all columns.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest


class TestDropDuplicateSecurityDates:
    """Test that drop_duplicate_security_dates() keeps one row per security-date by its
    rule and leaves a file without duplicates untouched."""

    @pytest.fixture()
    def exchanges(self, monkeypatch) -> None:
        """exchg 1 is a main exchange, exchg 2 is not."""
        import jkp.data.aux_functions as af

        monkeypatch.setattr(
            af,
            "comp_exchanges",
            lambda paths: pl.DataFrame({"exchg": [1, 2], "exch_main": [1, 0]}),
        )

    def test_keeps_one_row_by_rule(self, test_paths, exchanges) -> None:
        """Rows sharing (gvkey, iid, datadate) collapse to one: a valid price, then the
        highest prcstd, a main exchange, the highest dolvol, then the first in the order
        of all columns, whatever the input order. In each gvkey the kept row (prc_local 2)
        loses on every later step and on column order, so only the named step picks it."""
        from jkp.data.aux_functions import drop_duplicate_security_dates

        # gvkey, prc_local, curcdd, prcstd, exchg, dolvol
        rows = [
            ("valid", 2.0, "USD", 3, 2, 1.0),
            ("valid", 1.0, "USD", 5, 1, 9.0),
            ("prcstd", 2.0, "USD", 10, 2, 1.0),
            ("prcstd", 1.0, "USD", 3, 1, 9.0),
            ("exch_main", 2.0, "USD", 4, 1, 1.0),
            ("exch_main", 1.0, "USD", 4, 2, 9.0),
            ("dolvol", 2.0, "USD", 4, 1, 9.0),
            ("dolvol", 1.0, "USD", 4, 1, 1.0),
            ("columns", 2.0, "USD", 4, 1, 1.0),
            ("columns", 2.0, "USD", 4, 1, 1.0),
            ("columns", 3.0, "USD", 4, 1, 1.0),
            ("unique", 1.0, "USD", 4, 1, 1.0),
        ]
        df = pl.DataFrame(
            rows,
            schema=["gvkey", "prc_local", "curcdd", "prcstd", "exchg", "dolvol"],
            orient="row",
        ).with_columns(iid=pl.lit("01"), datadate=pl.lit(date(2024, 1, 31)))
        results = []
        for i, data in enumerate([df, df.reverse()]):
            path = test_paths.interim_dir / f"merged_{i}.parquet"
            data.write_parquet(path)
            drop_duplicate_security_dates(test_paths, path)
            # row order is not part of the contract
            results.append(pl.read_parquet(path).sort(["gvkey", "iid", "datadate"]))

        assert results[0].equals(results[1]), "Kept rows should not depend on input order"
        assert results[0].columns == df.columns
        assert results[0]["gvkey"].to_list() == sorted(set(df["gvkey"]))
        assert results[0].filter(pl.col("gvkey") != "unique")["prc_local"].to_list() == [2.0] * 5

    def test_no_duplicates_leaves_file_untouched(self, test_paths, exchanges) -> None:
        """Without a repeated key the file is not rewritten."""
        from jkp.data.aux_functions import drop_duplicate_security_dates

        path = test_paths.interim_dir / "merged.parquet"
        pl.DataFrame(
            {
                "gvkey": ["001", "001", "002"],
                "iid": ["01", "01", "01"],
                "datadate": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 1, 31)],
                "prc_local": [1.0, 2.0, 3.0],
            }
        ).write_parquet(path)
        before = path.read_bytes()
        drop_duplicate_security_dates(test_paths, path)
        assert path.read_bytes() == before
