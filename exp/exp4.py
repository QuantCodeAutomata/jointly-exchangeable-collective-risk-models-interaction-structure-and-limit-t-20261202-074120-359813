"""Experiment 4: impact of interaction effects on total-loss quantiles
across five dependence cases (time-dependent, systemic, dependent,
independent, standard), conditioning on exactly N(t) = 2 loss events, for
n = 25, 50, 75 and both network models (Sec. 5.3, Tables 1 and 2).

Run: python -m exp.exp4
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from data.generate_synthetic import generate_S_fixed_events, generate_S_time_dependent
from src import config
from src.evaluation import quantile_table
from src.plotting import plot_quantile_bars


def _model_for_case(network_model: str, case: str) -> str:
    """Example 4 a) (standard, no transmissions) replaces the network model
    only for the "standard" case (Sec. 5.3); every other case keeps the
    network model under study (Erdos-Renyi with infections or contagion)."""
    return "standard" if case == "standard" else network_model


def simulate_case(network_model: str, case: str, n: int, rng: np.random.Generator) -> np.ndarray:
    n_mc = config.N_MC_RUN
    num_events = config.EXP4_N_EVENTS
    model = _model_for_case(network_model, case)

    if case == "time-dependent":
        return generate_S_time_dependent(
            n=n, num_events=num_events, n_mc=n_mc, model=model,
            p_J=config.P_J, p_K=config.P_K, nu=config.NU, kappa=config.KAPPA, sigma=config.SIGMA,
            rng=rng, max_elems_per_chunk=config.MAX_ELEMS_PER_CHUNK,
        )

    z_case = "standard" if case == "standard" else case
    return generate_S_fixed_events(
        n=n, num_events=num_events, n_mc=n_mc, model=model, z_case=z_case,
        p_J=config.P_J, p_K=config.P_K, nu=config.NU, kappa=config.KAPPA, sigma=config.SIGMA,
        rng=rng, max_elems_per_chunk=config.MAX_ELEMS_PER_CHUNK,
    )


def main() -> None:
    rng = np.random.default_rng(config.RANDOM_SEED)
    t0 = time.time()
    all_tables: dict[str, pd.DataFrame] = {}
    for network_model in config.NETWORK_MODELS:
        for n in config.EXP4_N_VALUES:
            samples = {}
            for case in config.EXP4_CASES:
                case_t0 = time.time()
                samples[case] = simulate_case(network_model, case, n, rng)
                elapsed = time.time() - case_t0
                print(f"[exp4] model={network_model} n={n} case={case} "
                      f"n_mc={config.N_MC_RUN} mean={samples[case].mean():.2f} ({elapsed:.1f}s)")
            table = quantile_table(samples, config.EXP4_QUANTILE_LEVELS)
            table = table.reindex(config.EXP4_CASES)
            key = f"{network_model}_n{n}"
            all_tables[key] = table
            table.to_csv(f"results/exp4_quantiles_{key}.csv")
            plot_quantile_bars(
                table, config.EXP4_QUANTILE_LEVELS,
                title=f"Quantile - median, {network_model}, n={n}",
                out_path=f"results/exp4_quantiles_{key}.png",
            )
    total_elapsed = time.time() - t0
    print(f"[exp4] total runtime: {total_elapsed:.1f}s")

    combined = pd.concat(all_tables, names=["scenario", "case"])
    combined.to_csv("results/exp4_quantiles_all.csv")
    with open("results/exp4_summary.json", "w") as f:
        json.dump({"runtime_seconds": total_elapsed, "n_mc": config.N_MC_RUN,
                    "n_events": config.EXP4_N_EVENTS}, f, indent=2)


if __name__ == "__main__":
    main()
