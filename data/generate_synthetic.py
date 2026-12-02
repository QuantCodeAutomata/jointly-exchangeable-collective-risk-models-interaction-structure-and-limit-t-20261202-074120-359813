"""Monte Carlo generation of the total portfolio loss S(n, t).

Implements the jointly exchangeable collective risk model of Section 2.4 and
Section 5.1 of the paper: the network/infection models of Example 4 a)
(standard), Example 4 d) (Erdos-Renyi with infections) and Example 4 e)
(contagion), combined with the conditional loss expenditures of equation
(5.1) and the four variants used in Section 5.3 (dependent, independent,
systemic, time-dependent).

All randomness is generated with numpy's vectorized routines and processed in
event (or replication) chunks bounded by ``max_elems_per_chunk`` so that no
single array exceeds a modest memory footprint, independent of the total
number of Monte Carlo replications or loss events.
"""

from __future__ import annotations

import numpy as np

NetworkModel = str   # "standard", "erdos_renyi", "contagion"
ZCase = str          # "dependent", "independent", "standard", "systemic"


def _pair_indices(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Ordered off-diagonal index pairs (i, j), i != j, built from the upper
    triangle so that the Erdos-Renyi symmetry I_{i,j} = I_{j,i} can be
    imposed by reusing one Bernoulli draw per unordered pair (Example 4 d)).
    """
    iu, ju = np.triu_indices(n, k=1)
    row_idx = np.concatenate([iu, ju])
    col_idx = np.concatenate([ju, iu])
    tri_map = np.concatenate([np.arange(iu.size), np.arange(iu.size)])
    return row_idx, col_idx, tri_map, iu.size


def _simulate_indicators(
    n: int,
    batch: int,
    model: NetworkModel,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    tri_map: np.ndarray,
    p_J: float,
    p_K: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw the infection/transmission indicators I for ``batch`` events.

    Returns (J, I_off): J has shape (batch, n) with J[:, i] = I_{i,i};
    I_off has shape (batch, M) with I_off[:, k] = I_{row_idx[k], col_idx[k]},
    M = n * (n - 1).
    """
    J = rng.random((batch, n)) < p_J
    if model == "standard":
        # Example 4 a): only diagonal infections, no transmissions.
        I_off = np.zeros((batch, row_idx.size), dtype=bool)
    elif model == "erdos_renyi":
        # Example 4 d): I_{i,j} = I_{j,i} ~ Bernoulli(p_K) for i != j.
        edge = rng.random((batch, tri_map.max() + 1)) < p_K
        I_off = edge[:, tri_map]
    elif model == "contagion":
        # Example 4 e): I_{i,j} = J_j * K_{i,j}, K_{i,j} ~ Bernoulli(p_K) iid.
        K = rng.random((batch, row_idx.size)) < p_K
        I_off = K & J[:, col_idx]
    else:
        raise ValueError(f"unknown network model: {model}")
    return J, I_off


def _half_normal(shape: tuple[int, ...], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Draw from HN(sigma^2) via scipy's convention scale=sigma, i.e. |N(0, sigma^2)|
    (Sec. 5.1: shocks follow a half-normal distribution HN(sigma^2))."""
    return np.abs(rng.standard_normal(shape)) * sigma


def simulate_L(
    n: int,
    num_events: int,
    model: NetworkModel,
    z_case: ZCase,
    p_J: float,
    p_K: float,
    nu: float,
    kappa: float,
    sigma: float,
    rng: np.random.Generator,
    max_elems_per_chunk: int = 20_000_000,
) -> np.ndarray:
    """Simulate ``num_events`` independent and identically distributed draws
    of the per-event total loss L_k(n) = sum_{i,j=1}^n G_{i,j,k}.

    ``z_case`` selects the structure of the conditional loss expenditures of
    Section 5.3: "dependent" (eq. 5.1), "independent", "standard" (same Z
    structure as "independent", paired with model="standard"), or "systemic".
    The "time-dependent" case requires sharing one random variable across
    several events of the same replication and is handled separately by
    :func:`generate_S_time_dependent`.
    """
    if z_case == "time-dependent":
        raise ValueError("'time-dependent' events are not i.i.d.; use generate_S_time_dependent")
    if num_events == 0:
        return np.empty(0, dtype=np.float64)

    row_idx, col_idx, tri_map, _ = _pair_indices(n)
    M = row_idx.size
    elems_per_event = max(n + M, 1)
    chunk = max(1, max_elems_per_chunk // elems_per_event)

    out = np.empty(num_events, dtype=np.float64)
    pos = 0
    while pos < num_events:
        batch = min(chunk, num_events - pos)
        J, I_off = _simulate_indicators(n, batch, model, row_idx, col_idx, tri_map, p_J, p_K, rng)

        eps_diag = _half_normal((batch, n), sigma, rng)
        diag_sum = J.astype(np.float64)
        if z_case == "dependent":
            z_col = rng.gamma(nu, kappa, size=(batch, n))     # Z_tilde_{j,k}, shared across i
            diag_sum *= z_col + eps_diag
        elif z_case in ("independent", "standard"):
            z_diag = rng.gamma(nu, kappa, size=(batch, n))    # fresh Z_tilde_{i,i,k}
            diag_sum *= z_diag + eps_diag
        elif z_case == "systemic":
            z_event = rng.gamma(nu, kappa, size=(batch, 1))   # Z_tilde_k, shared across i, j
            diag_sum *= z_event + eps_diag
        else:
            raise ValueError(f"unknown z_case: {z_case}")
        diag_sum = diag_sum.sum(axis=1)

        if model == "standard":
            off_sum = np.zeros(batch, dtype=np.float64)
        else:
            # Only draw the continuous components where a transmission is
            # actually active, since I_off masks out the rest of the sum.
            active_batch, active_col = np.nonzero(I_off)
            n_active = active_batch.size
            eps_active = _half_normal((n_active,), sigma, rng)
            if z_case == "dependent":
                z_active = z_col[active_batch, col_idx[active_col]]
            elif z_case == "systemic":
                z_active = z_event[active_batch, 0]
            else:  # independent / standard
                z_active = rng.gamma(nu, kappa, size=n_active)
            contrib = z_active + eps_active
            off_sum = np.bincount(active_batch, weights=contrib, minlength=batch)

        out[pos:pos + batch] = diag_sum + off_sum
        pos += batch
    return out


def generate_S_poisson(
    n: int,
    t: float,
    n_mc: int,
    model: NetworkModel,
    p_J: float,
    p_K: float,
    nu: float,
    kappa: float,
    sigma: float,
    lam: float,
    rng: np.random.Generator,
    max_elems_per_chunk: int = 20_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate S(n, t) = sum_{k=1}^{N(t)} L_k(n) for n_mc Monte Carlo
    replications, with N a homogeneous Poisson process of intensity ``lam``
    (Sec. 5.1) and the "dependent" (eq. 5.1) conditional loss expenditures
    used throughout Section 5.2.

    Returns (S, N_t), both of shape (n_mc,).
    """
    N_t = rng.poisson(lam * t, size=n_mc)
    total_events = int(N_t.sum())
    L_flat = simulate_L(n, total_events, model, "dependent", p_J, p_K, nu, kappa, sigma, rng, max_elems_per_chunk)
    rep_idx = np.repeat(np.arange(n_mc), N_t)
    S = np.bincount(rep_idx, weights=L_flat, minlength=n_mc)
    return S, N_t


def generate_S_fixed_events(
    n: int,
    num_events: int,
    n_mc: int,
    model: NetworkModel,
    z_case: ZCase,
    p_J: float,
    p_K: float,
    nu: float,
    kappa: float,
    sigma: float,
    rng: np.random.Generator,
    max_elems_per_chunk: int = 20_000_000,
) -> np.ndarray:
    """Simulate S(n, t) conditioned on exactly ``num_events`` i.i.d. loss
    events (Sec. 5.3 conditions on N(t) = 2), for z_case in
    {"dependent", "independent", "standard", "systemic"}.
    """
    total_events = n_mc * num_events
    L_flat = simulate_L(n, total_events, model, z_case, p_J, p_K, nu, kappa, sigma, rng, max_elems_per_chunk)
    return L_flat.reshape(n_mc, num_events).sum(axis=1)


def generate_S_time_dependent(
    n: int,
    num_events: int,
    n_mc: int,
    model: NetworkModel,
    p_J: float,
    p_K: float,
    nu: float,
    kappa: float,
    sigma: float,
    rng: np.random.Generator,
    max_elems_per_chunk: int = 20_000_000,
) -> np.ndarray:
    """Simulate S(n, t) for the "time-dependent" case of Section 5.3, where
    a single contagious component Z_tilde is shared across every event and
    every pair (i, j) of a given Monte Carlo replication, inducing
    dependence between the ``num_events`` loss events of each replication.
    """
    row_idx, col_idx, tri_map, _ = _pair_indices(n)
    M = row_idx.size
    elems_per_replication = max(num_events * (n + M), 1)
    chunk = max(1, max_elems_per_chunk // elems_per_replication)

    S = np.empty(n_mc, dtype=np.float64)
    pos = 0
    while pos < n_mc:
        batch = min(chunk, n_mc - pos)
        z_global = rng.gamma(nu, kappa, size=(batch, 1))  # single global Z_tilde per replication
        total = np.zeros(batch, dtype=np.float64)
        for _ in range(num_events):
            J, I_off = _simulate_indicators(n, batch, model, row_idx, col_idx, tri_map, p_J, p_K, rng)
            eps_diag = _half_normal((batch, n), sigma, rng)
            eps_off = _half_normal((batch, M), sigma, rng)
            diag_sum = (J * (z_global + eps_diag)).sum(axis=1)
            off_sum = (I_off * (z_global + eps_off)).sum(axis=1) if model != "standard" else 0.0
            total += diag_sum + off_sum
        S[pos:pos + batch] = total
        pos += batch
    return S
