"""Boys function F_n(t) for arbitrary order n >= 0.

Definition:

    F_n(t) = integral_0^1  u^(2n) exp(-t u^2)  du

It appears in every molecular integral involving Coulomb-like interactions
(nuclear attraction, ERI).

Numerical algorithm (achieves < 1e-14 relative error for all t >= 0 and
arbitrary n >= 0):

* For ``n_max == 0``:
    - Small t (t < 1e-2): 8-term Taylor series around t = 0.
    - Otherwise: closed form ``0.5 * sqrt(pi / t) * erf(sqrt(t))``.
* For ``n_max >= 1``:
    - Small / moderate t (t < T_cut): evaluate the highest order ``F_{n_max}(t)``
      via the strictly-positive Kummer series (zero subtractive cancellation):

          F_m(t) = exp(-t) * sum_{k>=0} (2 t)^k / ((2m+1)(2m+3)...(2m+2k+1))

      and apply the unconditionally stable *downward* recurrence:

          F_n(t) = (2 t F_{n+1}(t) + exp(-t)) / (2 n + 1).

    - Large t (t >= T_cut): evaluate ``F_0(t)`` via ``erf`` and apply the
      *upward* recurrence, which is well-conditioned once ``t >= T_cut``.

Automatic differentiation:

    d/dt F_n(t) = -F_{n+1}(t)

Implemented via a recursive ``@jax.custom_jvp`` on ``boys_fn_all``, so
arbitrary-order derivatives (``jax.grad``, ``jax.jvp``, ``jax.hessian``)
are exact to machine precision everywhere — including at ``t = 0`` without
NaN contamination from dead ``jnp.where`` branches.

FP: Pure functions, fully jit-, vmap-, and grad-compatible.
"""

from __future__ import annotations

import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

_SMALL_T_F0 = 1e-2  # Taylor cutoff for n_max == 0.
_TABLE_STEP = 0.1   # Grid spacing for F_n(t) lookup table (|delta| <= 0.05).
_TAYLOR_ORDER = 7   # 0.05^8 / 8! = 9.7e-16 -> machine precision in float64.


def _f0_series(t: jnp.ndarray) -> jnp.ndarray:
    """Taylor series for F_0(t) around t = 0 (relative error < 1e-15 for t <= 1e-2)."""
    return (
        1.0
        - t / 3.0
        + t * t / 10.0
        - (t ** 3) / 42.0
        + (t ** 4) / 216.0
        - (t ** 5) / 1320.0
        + (t ** 6) / 9360.0
        - (t ** 7) / 75600.0
    )


def _f0_erf(t: jnp.ndarray) -> jnp.ndarray:
    safe_t = jnp.where(t > 0.0, t, 1.0)
    return 0.5 * jnp.sqrt(jnp.pi / safe_t) * jax.lax.erf(jnp.sqrt(safe_t))


def _boys_f0_primal(t: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(t < _SMALL_T_F0, _f0_series(t), _f0_erf(t))


def _t_cutoff(n_max: int) -> float:
    """Cutoff above which upward recurrence from F_0 is accurate to ~1e-15."""
    return float(max(18, n_max + 8))


@lru_cache(maxsize=64)
def _boys_top_table(n_max: int) -> np.ndarray:
    """Precompute ``F_{n_max + k}(t_i)`` for ``k = 0.._TAYLOR_ORDER`` on a grid ``t_i = i * 0.1``.

    Uses the strictly positive Kummer series in NumPy (zero cancellation) once
    per ``n_max``, cached in memory. Resulting table has shape
    ``(n_grid, _TAYLOR_ORDER + 1)`` (~20 KB for n_max <= 16).
    """
    t_cut = _t_cutoff(n_max)
    n_grid = int(round(t_cut / _TABLE_STEP)) + 1
    grid_t = np.arange(n_grid, dtype=np.float64) * _TABLE_STEP
    m_top = n_max + _TAYLOR_ORDER

    # Evaluate F_{m_top}(grid_t) via strictly positive Kummer series.
    two_t = 2.0 * grid_t
    exp_neg_t = np.exp(-grid_t)
    n_terms = int(3.0 * t_cut) + 32
    term = np.full(n_grid, 1.0 / (2 * m_top + 1), dtype=np.float64)
    total = term.copy()
    for k in range(1, n_terms):
        term = term * two_t / (2 * m_top + 2 * k + 1)
        total = total + term

    # Downward recurrence from m_top down to n_max to populate all Taylor derivatives.
    table = np.empty((n_grid, _TAYLOR_ORDER + 1), dtype=np.float64)
    cur = exp_neg_t * total
    table[:, _TAYLOR_ORDER] = cur
    for k in range(_TAYLOR_ORDER - 1, -1, -1):
        m = n_max + k
        cur = (two_t * cur + exp_neg_t) / (2 * m + 1)
        table[:, k] = cur
    return table


def _boys_downward_all(n_max: int, t: jnp.ndarray, t_cut: float) -> jnp.ndarray:
    """Compute [F_0(t), ..., F_{n_max}(t)] via 8-term Taylor table + downward recurrence.

    Zero ``lax.fori_loop`` overhead, zero subtractive cancellation, and
    < 1e-15 relative error across ``[0, t_cut]``.
    """
    table = jnp.asarray(_boys_top_table(n_max), dtype=jnp.float64)
    n_grid = table.shape[0]
    t_safe = jnp.clip(t, 0.0, t_cut)
    idx = jnp.clip(jnp.rint(t_safe / _TABLE_STEP).astype(jnp.int32), 0, n_grid - 1)
    t0 = idx.astype(jnp.float64) * _TABLE_STEP
    neg_delta = t0 - t_safe  # -(t - t0), so (-delta)^k / k! * F_{n_max + k}(t0)

    # Gather row: shape (*t.shape, _TAYLOR_ORDER + 1)
    row = table[idx]

    # Horner's method for sum_{k=0..K} (neg_delta^k / k!) * F_{n_max + k}(t0)
    f_top = row[..., _TAYLOR_ORDER] / math.factorial(_TAYLOR_ORDER)
    for k in range(_TAYLOR_ORDER - 1, -1, -1):
        f_top = f_top * neg_delta + row[..., k] / math.factorial(k)

    two_t = 2.0 * t_safe
    exp_neg_t = jnp.exp(-t_safe)
    vals = [None] * (n_max + 1)
    vals[n_max] = f_top
    for n in range(n_max - 1, -1, -1):
        vals[n] = (two_t * vals[n + 1] + exp_neg_t) / (2 * n + 1)
    return jnp.stack(vals, axis=0)


def _boys_upward_all(n_max: int, t: jnp.ndarray, t_cut: float) -> jnp.ndarray:
    """Compute [F_0(t), ..., F_{n_max}(t)] via upward recurrence from F_0(t).

    Accurate to machine precision for t >= t_cut. Input is clamped below
    at t_cut so dead branches for small/zero t never divide by zero.
    """
    t_safe = jnp.maximum(t, t_cut)
    inv_2t = 0.5 / t_safe
    exp_neg_t = jnp.exp(-t_safe)
    f0 = 0.5 * jnp.sqrt(jnp.pi / t_safe) * jax.lax.erf(jnp.sqrt(t_safe))

    vals = [f0]
    for k in range(n_max):
        vals.append(((2 * k + 1) * vals[-1] - exp_neg_t) * inv_2t)
    return jnp.stack(vals, axis=0)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def boys_fn_all(n_max: int, t) -> jnp.ndarray:
    """Compute [F_0(t), F_1(t), ..., F_{n_max}(t)] in a single vectorized pass.

    Args:
        n_max: non-negative static integer maximum order.
        t:     scalar or arbitrarily shaped JAX/NumPy array with t >= 0.

    Returns:
        JAX array of shape ``(n_max + 1, *t.shape)``.
    """
    if n_max < 0:
        raise ValueError("boys_fn_all requires n_max >= 0")
    t_arr = jnp.asarray(t, dtype=jnp.float64)
    if n_max == 0:
        return _boys_f0_primal(t_arr)[None, ...]

    t_cut = _t_cutoff(n_max)
    f_down = _boys_downward_all(n_max, t_arr, t_cut)
    f_up = _boys_upward_all(n_max, t_arr, t_cut)
    return jnp.where((t_arr < t_cut)[None, ...], f_down, f_up)


@boys_fn_all.defjvp
def _boys_fn_all_jvp(n_max: int, primals, tangents):
    """Exact derivative rule: d/dt F_n(t) = -F_{n+1}(t)."""
    (t,) = primals
    (t_dot,) = tangents
    t_arr = jnp.asarray(t, dtype=jnp.float64)
    t_dot_arr = jnp.asarray(t_dot, dtype=jnp.float64)
    f_ext = boys_fn_all(n_max + 1, t_arr)
    primal_out = f_ext[:-1]
    tangent_out = -f_ext[1:] * t_dot_arr[None, ...]
    return primal_out, tangent_out


def boys_f0(t) -> jnp.ndarray:
    """F_0(t) = integral_0^1 exp(-t u^2) du.

    Valid for any t >= 0; exact arbitrary-order derivatives via ``jax.grad``.
    """
    return boys_fn_all(0, t)[0]


def boys_fn(n: int, t) -> jnp.ndarray:
    """F_n(t) for a non-negative integer n.

    Valid for any t >= 0 and n >= 0; exact arbitrary-order derivatives via
    ``jax.grad``. For computing F_0..F_{n_max} together, prefer
    :func:`boys_fn_all`.
    """
    if n < 0:
        raise ValueError("boys_fn requires n >= 0")
    return boys_fn_all(n, t)[n]
