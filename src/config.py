"""Module-level configuration for the Monte Carlo case studies of Section 5.

All parameter values are the ones fixed in Section 5.1 of the paper
(Jointly Exchangeable Collective Risk Models: Interaction, Structure, and
Limit Theorems) unless stated otherwise.
"""

# ---------------------------------------------------------------------------
# Common model parameters (Section 5.1, paragraph fixing p_J, p_K, nu, kappa,
# sigma, lambda)
# ---------------------------------------------------------------------------
P_J = 0.25          # Bernoulli probability of an individual infection, dimensionless (Sec. 5.1)
P_K = 0.35          # Bernoulli probability of a transmission between two contracts, dimensionless (Sec. 5.1)
NU = 0.75           # shape parameter of the gamma distribution G(nu, kappa) for contagious loss components (Sec. 5.1)
KAPPA = 1.75        # scale parameter of the gamma distribution G(nu, kappa) for contagious loss components (Sec. 5.1)
SIGMA = 1.5         # scale parameter of the half-normal shocks HN(sigma^2); scipy halfnorm(scale=sigma) (Sec. 5.1)
LAMBDA = 1.0        # intensity of the homogeneous Poisson counting process N, per unit time (Sec. 5.1)

# ---------------------------------------------------------------------------
# Monte Carlo replications
# ---------------------------------------------------------------------------
N_MC_PAPER = 100_000   # Monte Carlo replications per scenario used in the paper (Sec. 5.2, Sec. 5.3)
N_MC_RUN = 100_000     # replications executed for every scenario except the heavy pair below
RANDOM_SEED = 2024     # seed for numpy's default Generator, for reproducibility (not specified in the paper)

# The (n, t) = (200, 80) pair of Experiment 2 requires O(n^2 * lambda * t)
# pairwise draws per replication; at the measured simulation throughput the
# full 100,000 replications would take on the order of hours for this pair
# alone. Its Monte Carlo count is reduced for the executed run; every other
# scenario in Experiments 1-4 uses N_MC_PAPER in full. Pass --full on exp2 to
# use N_MC_PAPER for this pair as well.
EXP2_HEAVY_PAIR = (200, 80)
EXP2_N_MC_RUN_HEAVY = 5_000

MAX_ELEMS_PER_CHUNK = 20_000_000  # bounds peak memory of one simulation chunk (not specified in the paper)

# Truncation of the infinite mixture sum in Remark 12 / Theorem 8's asymptotic
# distribution: P(N(t)=m) is negligible beyond this many Poisson quantiles.
MIXTURE_TRUNCATION_QUANTILE = 1 - 1e-12  # not specified in the paper; a numerically safe truncation

# Grid of probability levels used to draw P-P and Q-Q plots (not specified in
# the paper beyond "P-P and Q-Q plots"; a dense regular grid is used).
PP_QQ_GRID_POINTS = 199  # number of probability levels in (0, 1) used per plot

# ---------------------------------------------------------------------------
# Experiment 1: Theorem 8 (large-portfolio CLT), fixed t = 1
# ---------------------------------------------------------------------------
EXP1_T = 1.0                       # fixed time horizon, Sec. 5.2
EXP1_N_VALUES = (15, 50, 200)      # portfolio sizes n, Sec. 5.2

# ---------------------------------------------------------------------------
# Experiment 2: Theorem 9 (joint large-portfolio and long-time CLT)
# ---------------------------------------------------------------------------
EXP2_NT_PAIRS = ((15, 15), (50, 25), (200, 80))  # (n, t) pairs, Sec. 5.2

# ---------------------------------------------------------------------------
# Experiment 3: Theorem 13 a) (long-time CLT, fixed portfolio)
# ---------------------------------------------------------------------------
EXP3_N = 10                     # fixed number of insurance contracts, Sec. 5.2
EXP3_T_VALUES = (15, 25, 80)    # time horizons t, Sec. 5.2

# ---------------------------------------------------------------------------
# Experiment 4: impact of interaction on quantiles, Section 5.3
# ---------------------------------------------------------------------------
EXP4_N_VALUES = (25, 50, 75)    # portfolio sizes n, Sec. 5.3
EXP4_N_EVENTS = 2               # condition on exactly N(t) = 2 loss events, Sec. 5.3
EXP4_CASES = (
    "time-dependent",
    "systemic",
    "dependent",
    "independent",
    "standard",
)  # the five dependence cases compared in Table 1 / Table 2, Sec. 5.3
EXP4_QUANTILE_LEVELS = (0.5, 0.90, 0.95, 0.995)  # quantile levels reported, Sec. 5.3 (0.995 motivated by Solvency II)

# ---------------------------------------------------------------------------
# Network models
# ---------------------------------------------------------------------------
NETWORK_MODELS = ("erdos_renyi", "contagion")  # Example 4 d) and Example 4 e)
