import numpy as np
import pandas as pd
from scipy import stats

from src.evaluation import pp_qq_data, quantile_table


def test_pp_qq_data_matches_standard_normal_sample():
    rng = np.random.default_rng(0)
    sample = rng.standard_normal(50_000)
    out = pp_qq_data(sample, stats.norm.cdf, stats.norm.ppf, grid_points=99)

    assert out["pp_x"].shape == (99,)
    assert out["pp_y"].shape == (99,)
    assert out["qq_x"].shape == (99,)
    assert out["qq_y"].shape == (99,)
    # A standard-normal sample compared with N(0, 1) should show small P-P/Q-Q
    # deviations everywhere.
    assert out["max_abs_pp_diff"] < 0.02
    assert out["max_abs_qq_diff"] < 0.1


def test_pp_qq_data_detects_distribution_mismatch():
    rng = np.random.default_rng(0)
    sample = rng.standard_normal(20_000) * 3.0 + 5.0
    out = pp_qq_data(sample, stats.norm.cdf, stats.norm.ppf, grid_points=99)
    assert out["max_abs_pp_diff"] > 0.1
    assert out["max_abs_qq_diff"] > 1.0


def test_quantile_table_layout_and_values():
    samples = {
        "a": np.arange(1, 10_001, dtype=float),
        "b": np.arange(1, 10_001, dtype=float) * 2.0,
    }
    table = quantile_table(samples, (0.5, 0.9, 0.995))
    assert isinstance(table, pd.DataFrame)
    assert list(table.index) == ["a", "b"]
    assert {"q_0.5", "q_0.9", "q_0.995", "q_0.9_minus_median", "q_0.995_minus_median"} <= set(table.columns)
    # case "b" is exactly twice case "a": every quantile and quantile gap must scale by 2.
    assert table.loc["b", "q_0.5"] == 2 * table.loc["a", "q_0.5"]
    assert table.loc["b", "q_0.9_minus_median"] == 2 * table.loc["a", "q_0.9_minus_median"]


def test_quantile_table_monotone_in_quantile_level():
    rng = np.random.default_rng(1)
    samples = {"x": rng.gamma(2.0, 2.0, size=20_000)}
    table = quantile_table(samples, (0.5, 0.9, 0.95, 0.995))
    assert table.loc["x", "q_0.995_minus_median"] > table.loc["x", "q_0.95_minus_median"] > table.loc["x", "q_0.9_minus_median"] > 0
