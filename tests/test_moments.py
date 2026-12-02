import numpy as np
import pytest

from src.moments import contagion_moments, erdos_renyi_moments, moments

P_J, P_K, NU, KAPPA, SIGMA = 0.25, 0.35, 0.75, 1.75, 1.5


@pytest.mark.parametrize("model", ["erdos_renyi", "contagion"])
def test_moments_positive(model):
    for n in (2, 10, 50):
        mu_L, sigma_L2 = moments(n, model, P_J, P_K, NU, KAPPA, SIGMA)
        assert mu_L > 0
        assert sigma_L2 > 0


def test_moments_dispatch_matches_direct_calls():
    for n in (5, 20):
        assert moments(n, "erdos_renyi", P_J, P_K, NU, KAPPA, SIGMA) == erdos_renyi_moments(n, P_J, P_K, NU, KAPPA, SIGMA)
        assert moments(n, "contagion", P_J, P_K, NU, KAPPA, SIGMA) == contagion_moments(n, P_J, P_K, NU, KAPPA, SIGMA)


def test_moments_unknown_model_raises():
    with pytest.raises(ValueError):
        moments(5, "not_a_model", P_J, P_K, NU, KAPPA, SIGMA)


@pytest.mark.parametrize("model", ["erdos_renyi", "contagion"])
def test_moments_match_simulation(model):
    """mu_L(n) and sigma_L^2(n) (Sec. 5.1) must match a direct Monte Carlo
    simulation of L_1(n) within a generous Monte Carlo error margin."""
    from data.generate_synthetic import simulate_L

    rng = np.random.default_rng(123)
    n = 15
    mu_L, sigma_L2 = moments(n, model, P_J, P_K, NU, KAPPA, SIGMA)
    L = simulate_L(n, 200_000, model, "dependent", P_J, P_K, NU, KAPPA, SIGMA, rng)

    se_mean = np.sqrt(sigma_L2 / L.size)
    assert abs(L.mean() - mu_L) < 6 * se_mean
    assert abs(L.var() - sigma_L2) / sigma_L2 < 0.05


def test_erdos_renyi_mu_L_increases_with_n():
    mus = [erdos_renyi_moments(n, P_J, P_K, NU, KAPPA, SIGMA)[0] for n in (5, 10, 20, 40)]
    assert all(b > a for a, b in zip(mus, mus[1:]))


def test_contagion_quantities_smaller_than_erdos_renyi_for_shared_n():
    """Erdos-Renyi transmissions trigger losses directly (prob p_K), while
    contagion requires an infection at the target as well (prob p_J*p_K <
    p_K): the ER mean must exceed the contagion mean for n > 1."""
    for n in (5, 20, 50):
        mu_er, _ = erdos_renyi_moments(n, P_J, P_K, NU, KAPPA, SIGMA)
        mu_cont, _ = contagion_moments(n, P_J, P_K, NU, KAPPA, SIGMA)
        assert mu_er > mu_cont
