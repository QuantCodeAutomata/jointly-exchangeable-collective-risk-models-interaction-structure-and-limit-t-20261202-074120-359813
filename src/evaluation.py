"""P-P/Q-Q comparison data and quantile tables used by every experiment.

P-P and Q-Q pairs follow Figures 3-5 of the paper: the Monte Carlo estimate
of the finite-sample (empirical) distribution is plotted on the abscissa and
the asymptotic distribution on the ordinate (Sec. 5.2, p. 16).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def pp_qq_data(
    sample: np.ndarray,
    asymptotic_cdf: Callable[[np.ndarray], np.ndarray],
    asymptotic_ppf: Callable[[np.ndarray], np.ndarray],
    grid_points: int = 199,
) -> dict:
    """Build P-P and Q-Q comparison arrays for ``sample`` against the given
    asymptotic distribution.

    P-P pair: (p, asymptotic_cdf(empirical_quantile(p))) for p on a regular
    grid; by construction the empirical cdf at its own quantile equals p, so
    the abscissa is exactly the probability grid (finite distribution) and
    the ordinate is the asymptotic distribution evaluated at the same point.
    Q-Q pair: (empirical_quantile(p), asymptotic_ppf(p)).
    """
    grid_p = np.linspace(1.0 / (grid_points + 1), grid_points / (grid_points + 1), grid_points)
    emp_quantiles = np.quantile(sample, grid_p)
    pp_y = asymptotic_cdf(emp_quantiles)
    qq_y = asymptotic_ppf(grid_p)
    max_abs_pp_diff = float(np.max(np.abs(pp_y - grid_p)))
    max_abs_qq_diff = float(np.max(np.abs(qq_y - emp_quantiles)))
    return {
        "grid_p": grid_p,
        "pp_x": grid_p,
        "pp_y": pp_y,
        "qq_x": emp_quantiles,
        "qq_y": qq_y,
        "max_abs_pp_diff": max_abs_pp_diff,
        "max_abs_qq_diff": max_abs_qq_diff,
    }


def quantile_table(samples: dict[str, np.ndarray], levels: tuple[float, ...]) -> pd.DataFrame:
    """One row per case in ``samples`` with quantiles at ``levels`` and the
    quantile differences from the median, as in Tables 1 and 2 (Sec. 5.3)."""
    rows = []
    for case, values in samples.items():
        quantiles = np.quantile(values, levels)
        row = {"case": case}
        for level, q in zip(levels, quantiles):
            row[f"q_{level}"] = round(float(q), 1)
        median = row[f"q_{levels[0]}"]
        for level, q in zip(levels[1:], quantiles[1:]):
            row[f"q_{level}_minus_median"] = round(float(q) - median, 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("case")
