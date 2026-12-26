"""Old against new code for rmax and capm_ext.

The ``_legacy_*`` functions are copies of the versions that took the top
five returns with ``top_k`` and recomputed the CAPM residual in every statistic.
"""

import numpy as np
import polars as pl
import pytest
from polars import col
from polars.testing import assert_frame_equal

from jkp.data.aux_functions import _guard_constant, capm_ext, rmax
from jkp.data.config import RET_MIN_STD


def _legacy_rmax(df: pl.DataFrame, sfx: str) -> pl.DataFrame:
    df = df.group_by(["id_int", "group_number"]).agg(
        [
            _guard_constant("ret", col("ret").top_k(5).mean(), min_std=RET_MIN_STD).alias(
                f"rmax5{sfx}"
            ),
            _guard_constant("ret", col("ret").max(), min_std=RET_MIN_STD).alias(f"rmax1{sfx}"),
        ]
    )
    return df


def _legacy_capm_ext(df: pl.DataFrame, sfx: str) -> pl.DataFrame:
    beta_col = pl.cov("ret_exc", "mktrf") / pl.var("mktrf")
    alpha_col = pl.mean("ret_exc") - beta_col * pl.mean("mktrf")
    residual_col = col("ret_exc") - (alpha_col + col("mktrf") * beta_col)
    exp_mkt = col("mktrf") - col("mktrf").mean()
    exp_coskew1 = (residual_col * (exp_mkt**2)).mean()
    exp_coskew2 = (residual_col**2).mean() ** 0.5 * (exp_mkt**2).mean()

    df = df.group_by(["id_int", "group_number"]).agg(
        [
            _guard_constant("ret", beta_col.cast(pl.Float64), min_std=RET_MIN_STD).alias(
                f"beta{sfx}"
            ),
            _guard_constant("ret", residual_col.std(), min_std=RET_MIN_STD).alias(
                f"ivol_capm{sfx}"
            ),
            _guard_constant("ret", residual_col.skew(bias=False), min_std=RET_MIN_STD).alias(
                f"iskew_capm{sfx}"
            ),
            _guard_constant("ret", exp_coskew1 / exp_coskew2, min_std=RET_MIN_STD).alias(
                f"coskew{sfx}"
            ),
        ]
    )
    return df


@pytest.fixture
def daily_returns() -> pl.DataFrame:
    """Shuffled stock-months with ties, missing returns, fewer than five days and a constant return."""
    rng = np.random.default_rng(0)
    frames = []
    for stock in range(40):
        n = 3 if stock == 0 else int(rng.integers(15, 24))
        mktrf = rng.normal(0, 0.01, n)
        ret = np.round(0.8 * mktrf + rng.normal(0, 0.02, n), 2 if stock % 4 == 1 else 6)
        if stock == 2:
            ret = np.zeros(n)
        frames.append(
            pl.DataFrame(
                {
                    "id_int": [stock] * n,
                    "group_number": [stock % 3] * n,
                    "ret": ret,
                    "ret_exc": ret - 0.0001,
                    "mktrf": mktrf,
                }
            )
        )
    missing = (pl.int_range(pl.len()) % 17 == 0) & (col("id_int") % 5 == 3)
    return (
        pl.concat(frames)
        .with_columns(pl.when(~missing).then(col("ret", "ret_exc")))
        .sample(fraction=1, shuffle=True, seed=1)
    )


@pytest.mark.unit
@pytest.mark.parametrize(("new", "legacy"), [(rmax, _legacy_rmax), (capm_ext, _legacy_capm_ext)])
def test_matches_legacy(daily_returns, new, legacy):
    keys = ["id_int", "group_number"]
    expected = legacy(daily_returns, "_21d").sort(keys)
    assert_frame_equal(new(daily_returns, "_21d", 15).sort(keys), expected, rel_tol=1e-10)
