"""Closed-form first and second moments of the per-event loss L_1(n) for the
Erdos-Renyi model with infections (Example 4 d)) and the contagion model
(Example 4 e)), as given explicitly in Section 5.1 of the paper (pp. 16-17).

Both formulas use the moments of Z = Z_tilde + epsilon, with Z_tilde ~
Gamma(nu, kappa) and epsilon ~ HN(sigma^2):
  E(Z)   = nu*kappa + sqrt(2*sigma^2/pi)
  E(Z^2) = nu*kappa^2 + nu^2*kappa^2 + 2*nu*kappa*sqrt(2*sigma^2/pi) + sigma^2
and the "cross" second moment that appears when two terms share Z_tilde but
have independent epsilon shocks (contagion model only):
  E(Z)_cross2 = nu*kappa^2 + nu^2*kappa^2 + 2*nu*kappa*sqrt(2*sigma^2/pi) + 2*sigma^2/pi
"""

from __future__ import annotations

import numpy as np


def _z_moments(nu: float, kappa: float, sigma: float) -> tuple[float, float, float]:
    e_eps = np.sqrt(2.0 * sigma ** 2 / np.pi)
    e_z = nu * kappa + e_eps
    e_z2 = nu * kappa ** 2 + nu ** 2 * kappa ** 2 + 2.0 * nu * kappa * e_eps + sigma ** 2
    e_z2_cross = nu * kappa ** 2 + nu ** 2 * kappa ** 2 + 2.0 * nu * kappa * e_eps + 2.0 * sigma ** 2 / np.pi
    return e_z, e_z2, e_z2_cross


def erdos_renyi_moments(n: int, p_J: float, p_K: float, nu: float, kappa: float, sigma: float) -> tuple[float, float]:
    """mu_L(n), sigma_L^2(n) for the Erdos-Renyi model with infections (p. 16)."""
    e_z, e_z2, _ = _z_moments(nu, kappa, sigma)

    mu_L = n * p_J * e_z + n * (n - 1) * p_K * e_z

    term1 = n * (p_J * e_z2 - p_J ** 2 * e_z ** 2)
    term2 = n * (n - 1) * (
        p_K * e_z2 - p_K ** 2 * e_z ** 2
        + 2.0 * p_J * p_K * nu * kappa ** 2
        + (p_K - p_K ** 2) * e_z ** 2
    )
    term3 = n * (n - 1) * (n - 2) * p_K ** 2 * nu * kappa ** 2
    sigma_L2 = term1 + term2 + term3
    return mu_L, sigma_L2


def contagion_moments(n: int, p_J: float, p_K: float, nu: float, kappa: float, sigma: float) -> tuple[float, float]:
    """mu_L(n), sigma_L^2(n) for the contagion model (p. 17)."""
    e_z, e_z2, e_z2_cross = _z_moments(nu, kappa, sigma)

    mu_L = n * p_J * e_z + n * (n - 1) * p_J * p_K * e_z

    term1 = n * (p_J * e_z2 - p_J ** 2 * e_z ** 2)
    term2 = n * (n - 1) * (
        p_J * p_K * e_z2 - p_J ** 2 * p_K ** 2 * e_z ** 2
        + 2.0 * p_J * p_K * e_z2_cross
        - 2.0 * p_J ** 2 * p_K * e_z ** 2
    )
    term3 = n * (n - 1) * (n - 2) * (
        p_J * p_K ** 2 * e_z2_cross - p_J ** 2 * p_K ** 2 * e_z ** 2
    )
    sigma_L2 = term1 + term2 + term3
    return mu_L, sigma_L2


def moments(n: int, model: str, p_J: float, p_K: float, nu: float, kappa: float, sigma: float) -> tuple[float, float]:
    """Dispatch mu_L(n), sigma_L^2(n) by network model name."""
    if model == "erdos_renyi":
        return erdos_renyi_moments(n, p_J, p_K, nu, kappa, sigma)
    if model == "contagion":
        return contagion_moments(n, p_J, p_K, nu, kappa, sigma)
    raise ValueError(f"unknown network model: {model}")
