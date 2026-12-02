# Jointly Exchangeable Collective Risk Models: Interaction, Structure, and Limit Theorems

Reproduction of the Monte Carlo case studies of Section 5 of *Jointly
Exchangeable Collective Risk Models: Interaction, Structure, and Limit
Theorems*. All experiments use simulated data only; no market data is
involved.

Implemented experiments:

1. **Theorem 8** — accuracy of the large-portfolio central limit
   approximation for the total portfolio loss `S(n, t)` as the number of
   insurance contracts `n` grows, at fixed time `t = 1`, for the Erdős-Rényi
   model with infections (Example 4 d)) and the contagion model
   (Example 4 e)).
2. **Theorem 9** — accuracy of the joint large-portfolio and long-time
   central limit approximation as both `n` and `t` grow simultaneously.
3. **Theorem 13 a)** — accuracy of the long-time central limit approximation
   for a fixed portfolio size `n = 10` as `t` grows.
4. **Section 5.3** — impact of five dependence structures (time-dependent,
   systemic, dependent, independent, standard) on the quantiles of the total
   loss conditional on exactly two loss events, for both network models and
   portfolio sizes `n = 25, 50, 75`.

## Repository layout

```
src/            moments, asymptotic standardizations, P-P/Q-Q and quantile
                evaluation, plotting (library code only)
exp/            one script per experiment (exp1.py .. exp4.py)
data/           data/generate_synthetic.py: Monte Carlo generators for the
                total loss S(n, t) under every model variant of Section 5
tests/          pytest unit tests for src/ and data/
results/        RESULTS.md, summary tables (.json/.csv) and static P-P/Q-Q
                and quantile-bar plots (.png) produced by the experiments
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No API keys or external data are required: every experiment simulates its
own data from the model of Section 5.1 of the paper.

## Running the tests

```bash
python -m pytest
```

## Running the experiments

```bash
python -m exp.exp1
python -m exp.exp2            # reduced Monte Carlo count for the (200, 80) pair; see below
python -m exp.exp2 --full      # paper's 100,000 replications for every (n, t) pair
python -m exp.exp3
python -m exp.exp4
```

Each script prints progress to the console, writes a summary file
(`results/exp<k>_summary.json`, plus `results/exp4_quantiles_*.csv` for
Experiment 4) and static P-P/Q-Q or quantile-bar plots
(`results/exp<k>_*.png`) to `results/`. Rerunning an experiment overwrites
its files in `results/`.

`reproduce.sh` at the repository root runs the test suite and every
experiment with the commands above.

## Model and parameters

All experiments share the model of Section 5.1: infections/transmissions `I`
follow the Erdős-Rényi model with infections (Example 4 d)) or the contagion
model (Example 4 e)); conditional loss expenditures combine a gamma-distributed
contagious component `Z_tilde ~ G(nu, kappa)` and an independent half-normal
shock `epsilon ~ HN(sigma^2)`; the loss-event counting process `N` is a
homogeneous Poisson process with intensity `lambda`. Parameter values
(`p_J = 0.25`, `p_K = 0.35`, `nu = 0.75`, `kappa = 1.75`, `sigma = 1.5`,
`lambda = 1`) and the Monte Carlo replication count (100,000 per scenario)
are fixed in Section 5.1/5.2 of the paper and set as module-level constants
in `src/config.py`.

See `results/RESULTS.md` for the comparison against the paper's reported
findings, the deviations from the paper, and anything not reproduced.
