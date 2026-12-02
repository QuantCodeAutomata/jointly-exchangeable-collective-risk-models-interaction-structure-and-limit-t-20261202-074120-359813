"""Experiment 1: accuracy of the large-portfolio CLT approximation
(Theorem 8, via its Section 3.2 special-case mixture) for fixed t = 1,
n = 15, 50, 200 (Sec. 5.2 of the paper).

Run: python -m exp.exp1
"""

from __future__ import annotations

import json
import time

import numpy as np

from data.generate_synthetic import generate_S_poisson
from src import config
from src.asymptotics import theorem8_mixture_cdf, theorem8_mixture_ppf, theorem8_standardize
from src.evaluation import pp_qq_data
from src.moments import moments
from src.plotting import plot_pp_qq


def run_scenario(n: int, model: str, rng: np.random.Generator) -> dict:
    mu_L, sigma_L2 = moments(n, model, config.P_J, config.P_K, config.NU, config.KAPPA, config.SIGMA)
    sigma_L = float(np.sqrt(sigma_L2))

    S, N_t = generate_S_poisson(
        n=n, t=config.EXP1_T, n_mc=config.N_MC_RUN, model=model,
        p_J=config.P_J, p_K=config.P_K, nu=config.NU, kappa=config.KAPPA, sigma=config.SIGMA,
        lam=config.LAMBDA, rng=rng, max_elems_per_chunk=config.MAX_ELEMS_PER_CHUNK,
    )
    tau = theorem8_standardize(S, N_t, mu_L, sigma_L)

    max_m = max(int(N_t.max()) + 50, 50)
    cdf = lambda s: theorem8_mixture_cdf(s, config.LAMBDA, config.EXP1_T, max_m)
    ppf = lambda p: theorem8_mixture_ppf(p, config.LAMBDA, config.EXP1_T, max_m)

    pp_qq = pp_qq_data(tau, cdf, ppf, grid_points=config.PP_QQ_GRID_POINTS)
    return {
        "n": n,
        "model": model,
        "mu_L": mu_L,
        "sigma_L2": sigma_L2,
        "n_mc": config.N_MC_RUN,
        "max_abs_pp_diff": pp_qq["max_abs_pp_diff"],
        "max_abs_qq_diff": pp_qq["max_abs_qq_diff"],
        "tau_mean": float(tau.mean()),
        "tau_std": float(tau.std()),
        "pp_qq": pp_qq,
    }


def main() -> None:
    rng = np.random.default_rng(config.RANDOM_SEED)
    summary_rows = []
    t0 = time.time()
    for model in config.NETWORK_MODELS:
        for n in config.EXP1_N_VALUES:
            scenario_t0 = time.time()
            result = run_scenario(n, model, rng)
            elapsed = time.time() - scenario_t0
            print(f"[exp1] model={model} n={n} n_mc={result['n_mc']} "
                  f"max|PP diff|={result['max_abs_pp_diff']:.4f} "
                  f"max|QQ diff|={result['max_abs_qq_diff']:.4f} ({elapsed:.1f}s)")
            plot_pp_qq(
                result["pp_qq"],
                title=f"Theorem 8: {model}, n={n}, t={config.EXP1_T}",
                out_path=f"results/exp1_ppqq_{model}_n{n}.png",
            )
            summary_rows.append({
                "model": model, "n": n, "t": config.EXP1_T, "n_mc": result["n_mc"],
                "mu_L": result["mu_L"], "sigma_L2": result["sigma_L2"],
                "tau_mean": result["tau_mean"], "tau_std": result["tau_std"],
                "max_abs_pp_diff": result["max_abs_pp_diff"],
                "max_abs_qq_diff": result["max_abs_qq_diff"],
            })
    total_elapsed = time.time() - t0
    print(f"[exp1] total runtime: {total_elapsed:.1f}s")

    with open("results/exp1_summary.json", "w") as f:
        json.dump({"runtime_seconds": total_elapsed, "scenarios": summary_rows}, f, indent=2)


if __name__ == "__main__":
    main()
