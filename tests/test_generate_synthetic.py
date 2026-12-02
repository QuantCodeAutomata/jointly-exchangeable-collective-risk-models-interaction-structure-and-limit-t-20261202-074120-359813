import numpy as np
import pytest

from data.generate_synthetic import (
    generate_S_fixed_events,
    generate_S_poisson,
    generate_S_time_dependent,
    simulate_L,
)

P_J, P_K, NU, KAPPA, SIGMA, LAM = 0.25, 0.35, 0.75, 1.75, 1.5, 1.0


@pytest.mark.parametrize("model", ["standard", "erdos_renyi", "contagion"])
def test_simulate_L_nonnegative_and_correct_shape(model):
    rng = np.random.default_rng(0)
    L = simulate_L(8, 500, model, "dependent" if model != "standard" else "standard",
                    P_J, P_K, NU, KAPPA, SIGMA, rng)
    assert L.shape == (500,)
    assert np.all(L >= 0.0)
    assert np.all(np.isfinite(L))


def test_simulate_L_standard_has_no_transmission_contribution():
    """Example 4 a): I_{i,j} = 0 for i != j, so losses come only from the n
    diagonal infections, never from pairwise transmissions."""
    rng = np.random.default_rng(1)
    n = 10
    L_standard = simulate_L(n, 5_000, "standard", "standard", P_J, P_K, NU, KAPPA, SIGMA, rng)
    L_er = simulate_L(n, 5_000, "erdos_renyi", "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)
    assert L_standard.mean() < L_er.mean()


def test_simulate_L_time_dependent_not_supported():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        simulate_L(5, 10, "erdos_renyi", "time-dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)


def test_generate_S_poisson_shapes_and_nonnegativity():
    rng = np.random.default_rng(2)
    S, N_t = generate_S_poisson(n=10, t=1.0, n_mc=2_000, model="erdos_renyi",
                                 p_J=P_J, p_K=P_K, nu=NU, kappa=KAPPA, sigma=SIGMA, lam=LAM, rng=rng)
    assert S.shape == (2_000,)
    assert N_t.shape == (2_000,)
    assert np.all(S >= 0.0)
    assert np.all(N_t >= 0)
    # replications with N(t) = 0 must have zero total loss (no look-ahead event injected)
    assert np.all(S[N_t == 0] == 0.0)


def test_generate_S_poisson_mean_count_matches_poisson_intensity():
    rng = np.random.default_rng(3)
    _, N_t = generate_S_poisson(n=5, t=4.0, n_mc=50_000, model="erdos_renyi",
                                 p_J=P_J, p_K=P_K, nu=NU, kappa=KAPPA, sigma=SIGMA, lam=LAM, rng=rng)
    assert abs(N_t.mean() - 4.0) < 0.1


def test_generate_S_fixed_events_matches_sum_of_two_iid_events():
    rng = np.random.default_rng(4)
    n = 10
    S2 = generate_S_fixed_events(n, 2, 20_000, "erdos_renyi", "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)
    L1 = simulate_L(n, 20_000, "erdos_renyi", "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)
    # E[S2] = 2 * E[L1] since S2 is the sum of two i.i.d. copies of L1.
    assert abs(S2.mean() - 2 * L1.mean()) < 0.1 * L1.mean()


def test_generate_S_time_dependent_induces_higher_variance_than_independent_events():
    """Sharing a single contagious component across both events (Sec. 5.3,
    time-dependent case) must induce positive correlation between events,
    so Var(S) exceeds that of two i.i.d. events with the same marginal."""
    rng = np.random.default_rng(5)
    n = 10
    S_time_dep = generate_S_time_dependent(n, 2, 20_000, "erdos_renyi", P_J, P_K, NU, KAPPA, SIGMA, rng)
    S_iid = generate_S_fixed_events(n, 2, 20_000, "erdos_renyi", "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)
    assert S_time_dep.var() > S_iid.var()


def test_generate_S_fixed_events_standard_case_smaller_than_dependent():
    rng = np.random.default_rng(6)
    n = 15
    S_standard = generate_S_fixed_events(n, 2, 10_000, "standard", "standard", P_J, P_K, NU, KAPPA, SIGMA, rng)
    S_dependent = generate_S_fixed_events(n, 2, 10_000, "erdos_renyi", "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)
    assert S_standard.mean() < S_dependent.mean()
