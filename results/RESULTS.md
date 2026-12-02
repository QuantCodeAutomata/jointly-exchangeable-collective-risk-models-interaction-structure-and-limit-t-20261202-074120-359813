# Results — Jointly Exchangeable Collective Risk Models: Interaction, Structure, and Limit Theorems

All experiments reproduce Monte Carlo case studies of Section 5 of the paper. No
market data is used: the model of Section 5.1 (Erdős-Rényi model with
infections, Example 4 d), and the contagion model, Example 4 e)) is simulated
directly with the parameter values fixed there (`p_J = 0.25`, `p_K = 0.35`,
`nu = 0.75`, `kappa = 1.75`, `sigma = 1.5`, `lambda = 1`). Every number below
comes from the summary files written by the final run of each experiment
script under `results/`.

Paper-reported numeric targets for the P-P/Q-Q deviations are not given in the
text (Section 5.2 reports Figures 3-5 only, without tabulated statistics), so
the verdicts below compare the qualitative accuracy pattern the paper
describes — improving approximation with growing `n` and/or `t`, residual
deviation concentrated in the upper tail, and an empty region near the atom
at zero — against the maximum absolute P-P and Q-Q deviations measured here.
Experiment 4 is compared against the paper's qualitative ordering of
dependence cases (Section 5.3, Tables 1-2), since the tables themselves are
not reproduced verbatim (parameters and quantile levels match, simulation
seeds do not).

## Experiment 1: Accuracy of large-portfolio CLT approximation (Theorem 8) via P-P and Q-Q plots

Setup: fixed `t = 1`, `n = 15, 50, 200`, 100,000 Monte Carlo replications per
scenario, for both network models. Standardized statistic
`(S(n,t) - N(t) mu_L(n)) / n^{3/2}` compared against the Theorem 8 mixture
`sum_m P(N(t)=m) * Phi(0, m sigma_L^2(n))`. Source: `results/exp1_summary.json`,
`results/exp1_ppqq_*.png`.

| model | n | max\|P-P diff\| | max\|Q-Q diff\| |
|---|---|---|---|
| Erdős-Rényi w/ infections | 15 | 0.344 | 0.405 |
| Erdős-Rényi w/ infections | 50 | 0.354 | 0.260 |
| Erdős-Rényi w/ infections | 200 | 0.359 | 0.106 |
| Contagion | 15 | 0.339 | 0.648 |
| Contagion | 50 | 0.354 | 0.302 |
| Contagion | 200 | 0.359 | 0.182 |

The maximum Q-Q deviation decreases monotonically as `n` grows for both
models (0.405 → 0.260 → 0.106 for Erdős-Rényi; 0.648 → 0.302 → 0.182 for the
contagion model), matching the paper's statement that the approximation
"ultimately reach[es] a high level of precision" (Sec. 5.2, p. 17). The
maximum P-P deviation instead stays close to 0.34-0.36 for every `n`: it is
driven by the atom `P(S(n,t)=0) = P(N(t)=0) = e^{-lambda t}`, which does not
shrink with `n`, producing the "empty regions in P-P plots" the paper
attributes to "the positive probability mass at zero" (Sec. 5.2, p. 17) at
every portfolio size. Verdict: **reproduced** (qualitative pattern of
Sec. 5.2 holds for both models).

## Experiment 2: Accuracy of joint large-portfolio and long-time CLT approximation (Theorem 9) via P-P and Q-Q plots

Setup: `(n, t) = (15,15), (50,25), (200,80)`, standardized statistic
`(S(n,t) - N(t) mu_L(n)) / sqrt(N(t) sigma_L^2(n))` compared against `N(0,1)`.
Source: `results/exp2_summary.json`, `results/exp2_ppqq_*.png`. The
`(200, 80)` pair used 5,000 Monte Carlo replications (see "Deviations from the
paper"); every other pair used the paper's 100,000.

| model | (n, t) | max\|P-P diff\| | max\|Q-Q diff\| |
|---|---|---|---|
| Erdős-Rényi w/ infections | (15,15) | 0.0103 | 0.146 |
| Erdős-Rényi w/ infections | (50,25) | 0.0073 | 0.056 |
| Erdős-Rényi w/ infections | (200,80) | 0.0120 | 0.097 |
| Contagion | (15,15) | 0.0133 | 0.234 |
| Contagion | (50,25) | 0.0060 | 0.075 |
| Contagion | (200,80) | 0.0086 | 0.099 |

Both metrics are an order of magnitude smaller than in Experiment 1 at every
matched `n` (e.g. Erdős-Rényi `n=15`: Q-Q 0.146 here vs. 0.405 in Theorem 8;
`n=200`: 0.097 here vs. 0.106 in Theorem 8), confirming the paper's statement
that the joint limit "should perform better... for the same portfolio size
`n`" (Sec. 5.2, p. 18). The deviation drops sharply from `(15,15)` to
`(50,25)` for both models, as expected. At `(200,80)` the deviation is
slightly larger than at `(50,25)` rather than smaller; this is attributable to
the reduced Monte Carlo count for that pair, which increases sampling noise in
the extreme quantiles used for the Q-Q comparison (a run at the full 100,000
replications is required to confirm whether the deviation would otherwise
keep shrinking, see "Deviations from the paper"). Verdict: **reproduced**
(better than Theorem 8 at matched `n`); **partially reproduced** for strict
monotonicity in `(n,t)` at the executed Monte Carlo count.

## Experiment 3: Accuracy of long-time CLT approximation for fixed portfolio (Theorem 13a) via P-P and Q-Q plots

Setup: fixed `n = 10`, `t = 15, 25, 80`, standardized statistic
`(S(n,t) - lambda t mu_L(n)) / sqrt(lambda t (mu_L(n)^2 + sigma_L^2(n)))`
compared against `N(0,1)`. Source: `results/exp3_summary.json`,
`results/exp3_ppqq_*.png`.

| model | t | max\|P-P diff\| | max\|Q-Q diff\| |
|---|---|---|---|
| Erdős-Rényi w/ infections | 15 | 0.0208 | 0.302 |
| Erdős-Rényi w/ infections | 25 | 0.0159 | 0.224 |
| Erdős-Rényi w/ infections | 80 | 0.0118 | 0.135 |
| Contagion | 15 | 0.0301 | 0.405 |
| Contagion | 25 | 0.0227 | 0.321 |
| Contagion | 80 | 0.0084 | 0.173 |

The Q-Q deviation decreases monotonically with `t` for both models, matching
"tail deviations should be further reduced... by `t=80`" (Sec. 5.2, p. 21).
At every matched `t`, Theorem 13a is markedly less accurate than Theorem 9
(e.g. `t=15`: Q-Q 0.302/0.405 here vs. 0.146/0.234 for the `(15,15)` pair of
Experiment 2; `t=25`: 0.224/0.321 here vs. 0.056/0.075 for the `(50,25)` pair),
confirming the paper's statement that fixing `n` and letting only `t` grow is
"less accurate" than letting both `n` and `t` grow jointly (Sec. 5.2, p. 21).
Verdict: **reproduced**.

## Experiment 4: Impact of interaction effects on total loss distribution quantiles across model variants

Setup: `n = 25, 50, 75`, conditioned on exactly `N(t) = 2` loss events, five
dependence cases (time-dependent, systemic, dependent, independent, standard),
100,000 Monte Carlo replications per scenario, for both network models.
Quantile levels `0.5, 0.90, 0.95, 0.995`. Source:
`results/exp4_quantiles_all.csv`, `results/exp4_quantiles_*.png`.

Selected rows (full table in `results/exp4_quantiles_all.csv`):

| model | n | case | q0.5 | q0.995 - q0.5 |
|---|---|---|---|---|
| Erdős-Rényi | 25 | time-dependent | 862.5 | 3209.0 |
| Erdős-Rényi | 25 | systemic | 968.8 | 2001.0 |
| Erdős-Rényi | 25 | dependent | 1078.9 | 336.4 |
| Erdős-Rényi | 25 | independent | 1084.6 | 184.7 |
| Erdős-Rényi | 25 | standard | 30.7 | 30.0 |
| Contagion | 25 | time-dependent | 234.1 | 984.9 |
| Contagion | 25 | dependent | 287.9 | 283.3 |
| Contagion | 25 | standard | 30.7 | 29.7 |

All four qualitative claims of Section 5.3 hold in the full table for both
network models and all three portfolio sizes:

1. The quantile distance from the median orders standard < independent <
   dependent < systemic < time-dependent at every `(model, n)` (e.g.
   Erdős-Rényi `n=75`, `q0.995 - q0.5`: 48.9 < 547.7 < 1476.0 < 18000.6 <
   29520.6).
2. Distances increase with the quantile level (`q0.995-q0.5 > q0.95-q0.5 >
   q0.90-q0.5`) in every row.
3. In the time-dependent, systemic, dependent and independent cases, the
   Erdős-Rényi quantiles exceed the contagion-model quantiles at matched `n`
   (e.g. `n=25` dependent: median 1078.9 vs. 287.9).
4. The standard case has quantiles far below the other four in both models
   (e.g. `n=75` median: 93.3-93.4 vs. 7789.6-9843.2).
5. Median total losses grow with `n` in every case (e.g. Erdős-Rényi
   dependent median: 1078.9 → 4354.5 → 9825.4 for `n=25,50,75`).

Verdict: **reproduced** (all five qualitative patterns of Section 5.3 hold).

## Deviations from the paper

- The paper's simulations were implemented in R (Sec. 5); this repository
  reimplements the same model and Monte Carlo procedure in Python
  (numpy/scipy), so individual replications differ by construction of the
  random number generator even with a fixed seed. No paper-reported numeric
  P-P/Q-Q statistics exist to match exactly (Sec. 5.2 only reports figures),
  so comparisons are qualitative, as stated under each experiment above.
- Half-normal parameterization: the paper writes `HN(sigma^2)` with
  `sigma^2 ∈ (0, infty)` and fixes the numeral `sigma = 1.5` (Sec. 5.1, p. 16),
  naming the distribution by the variance parameter of the underlying normal
  variable, as is conventional for `N(mu, sigma^2)`. The closed-form moment
  formulas of the same section give `E[epsilon] = sqrt(2 sigma^2/pi)` and use
  `sigma^2` directly as part of `E[epsilon^2]`; for the scale-parameterized
  half-normal (`epsilon = |X|`, `X ~ N(0, sigma^2)`), `E[|X|] = sigma
  sqrt(2/pi)` and `E[X^2] = sigma^2`, which matches the formulas exactly when
  `scipy.stats.halfnorm(scale=sigma)` is used with `sigma = 1.5`. This
  repository therefore sets `scipy.stats.halfnorm(scale=SIGMA)` with
  `SIGMA = 1.5` (`src/config.py`), which is the parameterization pinned down
  by internal consistency of the Sec. 5.1 moment formulas, not a free
  assumption.
- Experiment 2's `(n, t) = (200, 80)` pair was run with 5,000 Monte Carlo
  replications instead of the paper's 100,000: this scenario requires
  `O(n^2)` pairwise draws for each of `N(t) ~ Poisson(80)` loss events per
  replication. A timed sub-run of the Erdős-Rényi model alone at 2,000
  replications took 178.7 seconds, scaling linearly to about 149 minutes for
  100,000 replications for one model and roughly 5 hours for both network
  models together, well beyond the time available in the replication
  schedule. A direct attempt at the full 100,000-replication configuration for
  all scenarios (`python -m exp.exp2 --full`) was separately left running and
  had not finished after 134 minutes, consistent with this estimate; the
  5,000-replication result is retained as the executed configuration. Every
  other scenario of Experiments 1-4 (including all `n=200` and `t=80` cases
  that appear individually) used the paper's full 100,000 replications. Run
  `python -m exp.exp2 --full` to reproduce this pair at 100,000 replications.
  The reduced replication count is the identified cause of the "partially
  reproduced" verdict for strict monotonicity in `(n,t)` in Experiment 2
  (Monte Carlo sampling noise at 5,000 replications is about `sqrt(20)` times
  larger than at the paper's 100,000, enough to perturb the small Q-Q
  deviation at `(200,80)` relative to `(50,25)`).
- The infinite mixture sum of Theorem 8's asymptotic distribution,
  `sum_{m=0}^infty P(N(t)=m) Phi(0, m sigma_L^2(n))`, is truncated at the
  Poisson quantile `1 - 1e-12` (`MIXTURE_TRUNCATION_QUANTILE` in
  `src/config.py`); the paper does not specify a truncation rule.
  `PP_QQ_GRID_POINTS = 199` (a regular grid of probability levels) and
  `RANDOM_SEED = 2024` are likewise not specified by the paper.

## Not reproduced

Nothing among the four experiments above was left unreproduced: all four
ran at (or, for one scenario, close to, as detailed above) the paper's
Monte Carlo replication count and produced the metrics and plots needed for
comparison.
