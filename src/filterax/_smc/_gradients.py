"""How gradients cross a resampling step (decision D22).

Resampling draws discrete ancestor indices, so the log-evidence of a
particle filter is not differentiable through them. A policy sets the
log-weights after resampling; their values are always the mean weight
log w̄ = logsumexp(log w) − log N_𝓔, and only their gradient differs.
"""

from __future__ import annotations

import abc
import math

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


__all__ = ["AbstractGradientPolicy", "ConstantIndices", "StopGradient"]


class AbstractGradientPolicy(eqx.Module, strict=True):
    """The log-weights after resampling, with their gradient."""

    @abc.abstractmethod
    def resampled_log_weights(
        self,
        log_weights: Float[Array, " N_e"],
        ancestors: Int[Array, " N_e"],
    ) -> Float[Array, " N_e"]:
        """The new log-weights, each equal in value to log w̄."""


class StopGradient(AbstractGradientPolicy, strict=True):
    """The stop-gradient estimator of Ścibior and Wood (2021), the default.

        log w⁽ᵉ⁾ ← log w⁽ᵃᵉ⁾ − ⊥(log w⁽ᵃᵉ⁾) + ⊥(log w̄)

    with ⊥ the stop-gradient. Values are unchanged, and the gradient of the
    log-evidence gains the score of the resampling step, so it is unbiased.
    The design prototype measured a score of +42.9 ± 7.8 against the exact
    +48.73 on an AR(1) model with 500 particles.

    Examples:
        >>> import jax.numpy as jnp
        >>> log_w = jnp.log(jnp.array([0.5, 0.25, 0.25]))
        >>> new = StopGradient().resampled_log_weights(log_w, jnp.array([0, 0, 1]))
        >>> bool(jnp.allclose(new, jnp.log(1 / 3)))
        True
    """

    def resampled_log_weights(
        self,
        log_weights: Float[Array, " N_e"],
        ancestors: Int[Array, " N_e"],
    ) -> Float[Array, " N_e"]:
        """log w⁽ᵃᵉ⁾ − ⊥(log w⁽ᵃᵉ⁾) + ⊥(log w̄)."""
        mean = _log_mean_weight(log_weights)
        chosen = log_weights[ancestors]
        return chosen - jax.lax.stop_gradient(chosen) + jax.lax.stop_gradient(mean)


class ConstantIndices(AbstractGradientPolicy, strict=True):
    """Treat the resampled indices as constants: log w⁽ᵉ⁾ ← ⊥(log w̄).

    This is what a particle filter differentiated naively computes. The
    gradient misses the score of the resampling step and is biased: the
    design prototype measured +266.6 ± 1.6 against the exact +48.73 on an
    AR(1) model with 500 particles. It has lower variance, so it is kept for
    comparison and for losses where the bias does not matter.

    Examples:
        >>> import jax.numpy as jnp
        >>> log_w = jnp.log(jnp.array([0.5, 0.25, 0.25]))
        >>> new = ConstantIndices().resampled_log_weights(log_w, jnp.array([0, 0, 1]))
        >>> bool(jnp.allclose(new, jnp.log(1 / 3)))
        True
    """

    def resampled_log_weights(
        self,
        log_weights: Float[Array, " N_e"],
        ancestors: Int[Array, " N_e"],
    ) -> Float[Array, " N_e"]:
        """⊥(log w̄) for every particle."""
        mean = jax.lax.stop_gradient(_log_mean_weight(log_weights))
        return jnp.broadcast_to(mean, ancestors.shape).astype(log_weights.dtype)


def _log_mean_weight(log_weights: Float[Array, " N_e"]) -> Float[Array, ""]:
    """log w̄ = logsumexp(log w) − log N_𝓔."""
    return einx.logsumexp("e ->", log_weights) - math.log(log_weights.shape[0])
