import numpy as np
from scipy import stats

from src.asymptotics import (
    theorem8_mixture_cdf,
    theorem8_mixture_ppf,
    theorem8_standardize,
    theorem9_standardize,
    theorem13a_standardize,
)


def test_theorem8_standardize_matches_definition():
    S = np.array([10.0, 20.0, 30.0])
    N_t = np.array([1, 2, 3])
    mu_L, sigma_L = 5.0, 2.0
    expected = (S - N_t * mu_L) / sigma_L
    np.testing.assert_allclose(theorem8_standardize(S, N_t, mu_L, sigma_L), expected)


def test_theorem8_mixture_cdf_is_monotonic_and_bounded():
    s_grid = np.linspace(-20, 20, 101)
    cdf = theorem8_mixture_cdf(s_grid, lam=1.0, t=1.0, max_m=60)
    assert np.all(np.diff(cdf) >= -1e-12)
    assert cdf.min() >= 0.0
    assert cdf.max() <= 1.0 + 1e-9


def test_theorem8_mixture_cdf_has_point_mass_at_zero():
    """P(N(t) = 0) > 0 induces P(tau <= 0^-) < P(tau <= 0) (paper, Sec. 5.2:
    'empty regions in P-P plots result from positive probability mass at 0')."""
    p0 = stats.poisson.pmf(0, 1.0)
    cdf_just_below = theorem8_mixture_cdf(np.array([-1e-9]), lam=1.0, t=1.0, max_m=60)[0]
    cdf_at_zero = theorem8_mixture_cdf(np.array([0.0]), lam=1.0, t=1.0, max_m=60)[0]
    assert cdf_at_zero - cdf_just_below >= p0 - 1e-6


def test_theorem8_mixture_ppf_inverts_cdf():
    """The mixture P(tau <= s) = sum_m P(N(t)=m) Phi_{0,m}(s) has a jump at
    s=0 of size P(N(t)=0) = e^{-lambda t} (the m=0 term is a point mass at 0,
    paper Sec. 5.2: "empty regions in P-P plots result from the positive
    probability mass at 0"). For lambda=t=1, P(N(t)=0) = e^-1 ~= 0.368, so the
    CDF jumps from ~0.316 to ~0.684 at s=0 and no s inverts a level strictly
    inside that gap; levels are chosen outside it so inversion is well posed.
    """
    levels = np.array([0.05, 0.2, 0.75, 0.9])
    s = theorem8_mixture_ppf(levels, lam=1.0, t=1.0, max_m=60)
    recovered = theorem8_mixture_cdf(s, lam=1.0, t=1.0, max_m=60)
    np.testing.assert_allclose(recovered, levels, atol=1e-4)


def test_theorem9_standardize_zero_denominator_is_handled():
    S = np.array([0.0, 5.0])
    N_t = np.array([0, 2])
    z = theorem9_standardize(S, N_t, mu_L=1.0, sigma_L2=4.0)
    assert np.isfinite(z).all()
    assert z[0] == 0.0


def test_theorem13a_standardize_matches_definition():
    S, mu_L, sigma_L2, lam, t = 100.0, 10.0, 4.0, 1.0, 20.0
    expected = (S - lam * t * mu_L) / np.sqrt(lam * t * (mu_L ** 2 + sigma_L2))
    assert theorem13a_standardize(np.array([S]), mu_L, sigma_L2, lam, t)[0] == expected
