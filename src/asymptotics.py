"""Standardizations and asymptotic distributions of Theorems 8, 9 and 13 a).

Section 3.2 (special case, pp. 15-16) shows that under the model of Section
5.1, mu(n, t) = N(t) mu_L(n) and sigma^2(n, t) = N(t) sigma_L^2(n), and that
Theorem 8 specializes to

    (S(n, t) - N(t) mu_L(n)) / sigma_L(n)  -->_d  tau,   n -> infinity,
    P(tau <= s) = sum_{m=0}^infty P(N(t) = m) Phi_{0, m}(s).

This is the standardization and mixture distribution actually used for the
Theorem 8 case study of Section 5.2 (the sqrt(2 sigma_L(n)^2 / pi)-free
n^{3/2}-normalization stated in Theorem 8 itself requires the generally
unknown conditional covariance sigma^2(t) and is not the quantity evaluated
in the simulation study).

Theorem 9 / Theorem 10 specialize to
    (S(n, t) - N(t) mu_L(n)) / sqrt(N(t)) / sigma_L(n)  -->_d  N(0, 1).

Theorem 13 a) (homogeneous Poisson process, intensity lambda) gives
    (S(n, t) - lambda t mu_L(n)) / sqrt(lambda t (mu_L(n)^2 + sigma_L^2(n)))  -->_d  N(0, 1),
using sigma_S^2(n, t) = Var(N(t)) mu_L(n)^2 + E(N(t)) sigma_L^2(n) = lambda t (mu_L(n)^2 + sigma_L^2(n))
for a homogeneous Poisson process, where Var(N(t)) = E(N(t)) = lambda t (p. 16).
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def theorem8_standardize(S: np.ndarray, N_t: np.ndarray, mu_L: float, sigma_L: float) -> np.ndarray:
    return (S - N_t * mu_L) / sigma_L


def theorem9_standardize(S: np.ndarray, N_t: np.ndarray, mu_L: float, sigma_L2: float) -> np.ndarray:
    denom = np.sqrt(N_t * sigma_L2)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(denom > 0, (S - N_t * mu_L) / denom, 0.0)
    return z


def theorem13a_standardize(S: np.ndarray, mu_L: float, sigma_L2: float, lam: float, t: float) -> np.ndarray:
    denom = np.sqrt(lam * t * (mu_L ** 2 + sigma_L2))
    return (S - lam * t * mu_L) / denom


def _poisson_support(lam: float, t: float, max_m: int) -> tuple[np.ndarray, np.ndarray]:
    mu = lam * t
    m_values = np.arange(0, max_m + 1)
    pmf = stats.poisson.pmf(m_values, mu)
    pmf[-1] += max(0.0, 1.0 - pmf.sum())  # fold negligible tail mass into the last bin
    return m_values, pmf


def theorem8_mixture_cdf(s: np.ndarray, lam: float, t: float, max_m: int) -> np.ndarray:
    """P(tau <= s) = sum_m P(N(t)=m) Phi_{0,m}(s), with the convention that
    N(0, 0) is the point mass at 0 (Sec. 3, notational convention)."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    m_values, pmf = _poisson_support(lam, t, max_m)
    cdf = np.zeros_like(s)
    for m, p in zip(m_values, pmf):
        if p == 0.0:
            continue
        if m == 0:
            cdf += p * (s >= 0.0)
        else:
            cdf += p * stats.norm.cdf(s, loc=0.0, scale=np.sqrt(m))
    return cdf


def theorem8_mixture_ppf(p: np.ndarray, lam: float, t: float, max_m: int,
                          bracket: tuple[float, float] | None = None) -> np.ndarray:
    """Numerically invert :func:`theorem8_mixture_cdf` for each probability
    level in ``p`` via bisection (the mixture has no closed-form quantile)."""
    p = np.atleast_1d(np.asarray(p, dtype=float))
    if bracket is None:
        m_values, pmf = _poisson_support(lam, t, max_m)
        m_max = max(int(m_values[pmf > 0].max()), 1)
        scale = np.sqrt(m_max) * 10.0 + 10.0
        bracket = (-scale, scale)

    def cdf_scalar(s: float) -> float:
        return float(theorem8_mixture_cdf(np.array([s]), lam, t, max_m)[0])

    out = np.empty_like(p)
    lo, hi = bracket
    for i, level in enumerate(p):
        level = min(max(level, 1e-10), 1 - 1e-10)
        out[i] = optimize.brentq(lambda s: cdf_scalar(s) - level, lo, hi, xtol=1e-6)
    return out
