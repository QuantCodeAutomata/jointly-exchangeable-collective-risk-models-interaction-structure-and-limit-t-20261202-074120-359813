"""Experiment 3: accuracy of the long-time CLT approximation for a fixed
portfolio (Theorem 13 a)) for n = 10 and t = 15, 25, 80 (Sec. 5.2).

Run: python -m exp.exp3
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy import stats

from data.generate_synthetic import generate_S_poisson
from src import config
from src.asymptotics import theorem13a_standardize
from src.evaluation import pp_qq_data
from src.moments import moments
from src.plotting import plot_pp_qq


def run_scenario(t: float, model: str, rng: np.random.Generator) -> dict:
    n = config.EXP3_N
    mu_L, sigma_L2 = moments(n, model, config.P_J, config.P_K, config.NU, config.KAPPA, config.SIGMA)

    S, N_t = generate_S_poisson(
        n=n, t=t, n_mc=config.N_MC_RUN, model=model,
        p_J=config.P_J, p_K=config.P_K, nu=config.NU, kappa=config.KAPPA, sigma=config.SIGMA,
        lam=config.LAMBDA, rng=rng, max_elems_per_chunk=config.MAX_ELEMS_PER_CHUNK,
    )
    z = theorem13a_standardize(S, mu_L, sigma_L2, config.LAMBDA, t)

    pp_qq = pp_qq_data(z, stats.norm.cdf, stats.norm.ppf, grid_points=config.PP_QQ_GRID_POINTS)
    return {
        "n": n, "t": t, "model": model, "mu_L": mu_L, "sigma_L2": sigma_L2, "n_mc": config.N_MC_RUN,
        "max_abs_pp_diff": pp_qq["max_abs_pp_diff"],
        "max_abs_qq_diff": pp_qq["max_abs_qq_diff"],
        "z_mean": float(z.mean()), "z_std": float(z.std()),
        "pp_qq": pp_qq,
    }


def main() -> None:
    rng = np.random.default_rng(config.RANDOM_SEED)
    summary_rows = []
    t0 = time.time()
    for model in config.NETWORK_MODELS:
        for t in config.EXP3_T_VALUES:
            scenario_t0 = time.time()
            result = run_scenario(t, model, rng)
            elapsed = time.time() - scenario_t0
            print(f"[exp3] model={model} n={config.EXP3_N} t={t} n_mc={result['n_mc']} "
                  f"max|PP diff|={result['max_abs_pp_diff']:.4f} "
                  f"max|QQ diff|={result['max_abs_qq_diff']:.4f} ({elapsed:.1f}s)")
            plot_pp_qq(
                result["pp_qq"],
                title=f"Theorem 13a: {model}, n={config.EXP3_N}, t={t}",
                out_path=f"results/exp3_ppqq_{model}_t{t}.png",
            )
            summary_rows.append({
                "model": model, "n": config.EXP3_N, "t": t, "n_mc": result["n_mc"],
                "mu_L": result["mu_L"], "sigma_L2": result["sigma_L2"],
                "z_mean": result["z_mean"], "z_std": result["z_std"],
                "max_abs_pp_diff": result["max_abs_pp_diff"],
                "max_abs_qq_diff": result["max_abs_qq_diff"],
            })
    total_elapsed = time.time() - t0
    print(f"[exp3] total runtime: {total_elapsed:.1f}s")

    with open("results/exp3_summary.json", "w") as f:
        json.dump({"runtime_seconds": total_elapsed, "scenarios": summary_rows}, f, indent=2)


if __name__ == "__main__":
    main()
