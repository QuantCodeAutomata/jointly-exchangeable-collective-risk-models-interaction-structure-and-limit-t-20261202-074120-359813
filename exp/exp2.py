"""Experiment 2: accuracy of the joint large-portfolio and long-time CLT
approximation (Theorem 9 / its Section 3.2 special case) for the (n, t)
pairs (15, 15), (50, 25), (200, 80) (Sec. 5.2 of the paper).

The (n, t) = (200, 80) pair is the most expensive scenario of the whole
study (O(n^2) pairwise draws per event, O(lambda t) events per replication).
Its executed Monte Carlo count is reduced from the paper's 100,000 to
config.EXP2_N_MC_RUN_HEAVY; pass --full to use the paper's value for every
pair (see src/config.py).

Run: python -m exp.exp2 [--full]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from data.generate_synthetic import generate_S_poisson
from src import config
from src.asymptotics import theorem9_standardize
from src.evaluation import pp_qq_data
from src.moments import moments
from src.plotting import plot_pp_qq
from scipy import stats


def run_scenario(n: int, t: float, model: str, n_mc: int, rng: np.random.Generator) -> dict:
    mu_L, sigma_L2 = moments(n, model, config.P_J, config.P_K, config.NU, config.KAPPA, config.SIGMA)

    S, N_t = generate_S_poisson(
        n=n, t=t, n_mc=n_mc, model=model,
        p_J=config.P_J, p_K=config.P_K, nu=config.NU, kappa=config.KAPPA, sigma=config.SIGMA,
        lam=config.LAMBDA, rng=rng, max_elems_per_chunk=config.MAX_ELEMS_PER_CHUNK,
    )
    z = theorem9_standardize(S, N_t, mu_L, sigma_L2)
    # Exclude the negligible-probability N(t) = 0 replications, for which the
    # Theorem 9 standardization in Section 3.2 is degenerate (0/0).
    z = z[N_t > 0]

    pp_qq = pp_qq_data(z, stats.norm.cdf, stats.norm.ppf, grid_points=config.PP_QQ_GRID_POINTS)
    return {
        "n": n, "t": t, "model": model, "mu_L": mu_L, "sigma_L2": sigma_L2, "n_mc": n_mc,
        "max_abs_pp_diff": pp_qq["max_abs_pp_diff"],
        "max_abs_qq_diff": pp_qq["max_abs_qq_diff"],
        "z_mean": float(z.mean()), "z_std": float(z.std()),
        "pp_qq": pp_qq,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                         help="use the paper's N_MC_PAPER replications for the (200, 80) pair as well")
    args = parser.parse_args()

    rng = np.random.default_rng(config.RANDOM_SEED)
    summary_rows = []
    t0 = time.time()
    for model in config.NETWORK_MODELS:
        for n, t in config.EXP2_NT_PAIRS:
            n_mc = config.N_MC_RUN
            if (n, t) == config.EXP2_HEAVY_PAIR and not args.full:
                n_mc = config.EXP2_N_MC_RUN_HEAVY
            scenario_t0 = time.time()
            result = run_scenario(n, t, model, n_mc, rng)
            elapsed = time.time() - scenario_t0
            print(f"[exp2] model={model} n={n} t={t} n_mc={n_mc} "
                  f"max|PP diff|={result['max_abs_pp_diff']:.4f} "
                  f"max|QQ diff|={result['max_abs_qq_diff']:.4f} ({elapsed:.1f}s)")
            plot_pp_qq(
                result["pp_qq"],
                title=f"Theorem 9: {model}, n={n}, t={t}",
                out_path=f"results/exp2_ppqq_{model}_n{n}_t{t}.png",
            )
            summary_rows.append({
                "model": model, "n": n, "t": t, "n_mc": n_mc,
                "mu_L": result["mu_L"], "sigma_L2": result["sigma_L2"],
                "z_mean": result["z_mean"], "z_std": result["z_std"],
                "max_abs_pp_diff": result["max_abs_pp_diff"],
                "max_abs_qq_diff": result["max_abs_qq_diff"],
            })
    total_elapsed = time.time() - t0
    print(f"[exp2] total runtime: {total_elapsed:.1f}s")

    with open("results/exp2_summary.json", "w") as f:
        json.dump({"runtime_seconds": total_elapsed, "full": args.full, "scenarios": summary_rows}, f, indent=2)


if __name__ == "__main__":
    main()
