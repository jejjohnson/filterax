"""Particle clouds and particle histories, the data the SMC algorithms carry."""

from __future__ import annotations

import equinox as eqx
from jaxtyping import Array, Float, Int


class ParticleCloud(eqx.Module, strict=True):
    """A weighted cloud of particles, π ≈ ∑ₑ Wₑ δ(x − x⁽ᵉ⁾).

    The weights are unnormalised log-weights log w⁽ᵉ⁾; the normalised
    weights are W = softmax(log w).

    Attributes:
        particles: The particles x⁽ᵉ⁾, one row each.
        log_weights: Unnormalised log-weights log w⁽ᵉ⁾.

    Examples:
        >>> import jax.numpy as jnp
        >>> cloud = ParticleCloud(jnp.zeros((4, 2)), jnp.zeros(4))
        >>> cloud.particles.shape
        (4, 2)
    """

    particles: Float[Array, "N_e N_x"]
    log_weights: Float[Array, " N_e"]


class ParticleHistory(eqx.Module, strict=True):
    """The particles, filtering weights and ancestors of every step of a filter.

    Row t holds the cloud after step t, for t = 0, …, T, so that the
    smoothers can follow aₜ⁽ᵉ⁾ back from the final particles. The
    log-weights are filtering weights: an auxiliary model's look-ahead
    log ηₜ is already removed. The ancestors at step 0 are the identity.

    Attributes:
        particles: The particles xₜ⁽ᵉ⁾ of each step.
        log_weights: The filtering log-weights log wₜ⁽ᵉ⁾ of each step.
        ancestors: The ancestor aₜ⁽ᵉ⁾ at step t − 1 of particle e at step t.

    Examples:
        >>> import jax.numpy as jnp
        >>> history = ParticleHistory(
        ...     jnp.zeros((3, 4, 2)), jnp.zeros((3, 4)), jnp.zeros((3, 4), int)
        ... )
        >>> history.ancestors.shape
        (3, 4)
    """

    particles: Float[Array, "T N_e N_x"]
    log_weights: Float[Array, "T N_e"]
    ancestors: Int[Array, "T N_e"]
