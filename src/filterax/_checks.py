"""Preconditions shared by the Bessel-corrected primitives.

The ensemble size ``N_e`` is a static (shape-level) quantity, so that check
runs at trace time and does not introduce a runtime branch. The run loops of the
ensemble processes and of tempered SMC share the test for the end of their time.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def check_ensemble_size(n_ensemble: int, *, name: str = "particles") -> None:
    """Raise ``ValueError`` if ``n_ensemble < 2``.

    All Bessel-corrected estimators divide by ``N_e - 1`` and the ensemble
    Kalman gain additionally divides by ``sqrt(N_e - 1)``; a degenerate
    one-member ensemble would silently produce ``inf`` / ``nan``. We fail
    fast at the boundary instead.
    """
    if n_ensemble < 2:
        raise ValueError(
            f"{name} must contain at least 2 ensemble members for the "
            f"Bessel-corrected estimators to be well-defined; got N_e={n_ensemble}."
        )


def reached_time_one(algo_time: Float[Array, ""], n_steps: int) -> bool:
    """Whether a pseudo-time summed over ``n_steps`` steps is 1 up to rounding.

    Each addition rounds by at most ``eps / 2`` below 1, so ``n_steps * eps`` of
    the time's own precision bounds the shortfall. In float32 that passes half a
    step near 2000 steps, so the tolerance stops there.
    """
    rounding = n_steps * float(jnp.finfo(algo_time.dtype).eps)
    tolerance = max(1e-9, min(rounding, 0.5 / max(n_steps, 1)))
    return float(algo_time) >= 1.0 - tolerance
