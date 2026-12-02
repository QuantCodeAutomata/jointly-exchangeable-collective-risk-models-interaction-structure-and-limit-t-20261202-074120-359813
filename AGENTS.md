# Repository guide for coding agents

This repository reproduces the Monte Carlo case studies of Section 5 of
*Jointly Exchangeable Collective Risk Models: Interaction, Structure, and
Limit Theorems*: the accuracy of the central limit approximations of
Theorem 8 (large portfolio, fixed time), Theorem 9 (joint large portfolio and
long time) and Theorem 13 a) (long time, fixed portfolio), and the impact of
five dependence structures on total-loss quantiles (Section 5.3). All data is
simulated from the model of Section 5.1; no market data, external API, or API
key is used anywhere in this repository.

## Layout

```
src/        moments (mu_L(n), sigma_L^2(n)), asymptotic standardizations,
            P-P/Q-Q and quantile evaluation, plotting — library code only
exp/        one script per experiment: exp1.py (Theorem 8), exp2.py
            (Theorem 9), exp3.py (Theorem 13 a)), exp4.py (Section 5.3)
data/       generate_synthetic.py: Monte Carlo generators for S(n, t) under
            every model variant and dependence case of Section 5
tests/      pytest unit tests for src/ and data/
results/    RESULTS.md plus the summary tables (.json/.csv) and static
            P-P/Q-Q and quantile-bar plots (.png) the experiments write
```

`src/`, `exp/` and `data/` each contain an empty `__init__.py`. Every
experiment parameter lives in `src/config.py` as a module-level, UPPER_CASE
constant with a comment citing the paper section or stating that the paper
does not specify it; nothing elsewhere in `src/` or `exp/` hardcodes a
parameter value.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                    # full test suite
python -m pytest -m "not market_data"  # no market-data tests exist in this
                                        # repository, so this is equivalent

python -m exp.exp1
python -m exp.exp2                  # reduced Monte Carlo count for (n,t)=(200,80)
python -m exp.exp2 --full           # paper's 100,000 replications throughout
python -m exp.exp3
python -m exp.exp4

./reproduce.sh                      # tests + exp1..exp4 in one call
```

Each experiment script prints progress, then writes its summary
(`results/exp<k>_summary.json`, plus `results/exp4_quantiles_*.csv`) and
static plots (`results/exp<k>_*.png`) to `results/`, overwriting any earlier
run's files. After a rerun, re-check the numbers and verdicts written by hand
in `results/RESULTS.md` against the new files; the script does not update
that file itself.

## Conventions

- All experiment parameters are module-level constants in `src/config.py`;
  no classes or parameter dictionaries.
- `data/generate_synthetic.py` is the only place that draws the random
  variables of Section 5.1 (infections/transmissions `I`, gamma and
  half-normal loss components, the Poisson counting process); `src/` and
  `exp/` call it rather than sampling independently.
- Since this repository uses no market data, there is no `data/data_loader.py`
  and no `.env`/API-key handling; `DATALOADER_API_KEY` and `MASSIVE_API_KEY`
  are not referenced anywhere.
- `tests/` covers moment formulas, asymptotic standardizations, P-P/Q-Q and
  quantile evaluation, and the Monte Carlo generators, on small synthetic
  configurations (small `n`, small Monte Carlo counts); it checks signs,
  monotonicity, and the absence of look-ahead in the standardizations rather
  than reproducing the paper's exact figures.
- Run the full suite (`python -m pytest`) after any change to `src/` or
  `data/generate_synthetic.py`, and before every push.
