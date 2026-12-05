"""The particle filter: any Feynman–Kac model, a fixed cloud, under ``lax.scan``."""

from __future__ import annotations

import math

import einx
import equinox as eqx
import integrix.expect as ie
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._smc._feynman_kac import AbstractFeynmanKac
from filterax._smc._gradients import AbstractGradientPolicy, StopGradient
from filterax._smc._resamplers import (
    AbstractResampler,
    AbstractTrigger,
    ESSTrigger,
    Systematic,
)
from filterax._smc._types import ParticleFilterResult, ParticleHistory


__all__ = ["particle_filter"]


def particle_filter(
    key: PRNGKeyArray,
    model: AbstractFeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    *,
    resampler: AbstractResampler | None = None,
    trigger: AbstractTrigger | None = None,
    gradients: AbstractGradientPolicy | None = None,
    mask: Bool[Array, "T N_y"] | None = None,
    store_history: bool = False,
) -> ParticleFilterResult:
    """Run a particle filter on a Feynman–Kac model and estimate its evidence.

    Step t = 1, …, T, for particles e = 1, …, N_𝓔:

        aₜ⁽ᵉ⁾ ~ ℛ(log wₜ₋₁) if trigger(log wₜ₋₁), else aₜ⁽ᵉ⁾ = e
        xₜ⁽ᵉ⁾ ~ Mₜ(xₜ₋₁⁽ᵃ⁾, ·)
        log wₜ⁽ᵉ⁾ = log w̄ₜ₋₁⁽ᵉ⁾ + log Ψₜ(xₜ₋₁⁽ᵃ⁾, xₜ⁽ᵉ⁾)
        log L̂ₜ = log L̂ₜ₋₁ + logsumexp(log wₜ) − logsumexp(log w̄ₜ₋₁)

    where log w̄ₜ₋₁ is log wₜ₋₁ if nothing was resampled and the mean weight
    otherwise, set by the gradient policy. L̂_T is unbiased for the evidence
    L_T; log L̂_T is biased low by about half its variance (Jensen). The
    initial log-weights are log η₀(x₀), and log L̂₀ = logsumexp(log w₀) −
    log N_𝓔, which is 0 unless the model is auxiliary. For an auxiliary model
    the reported weights and prefix evidence remove log ηₜ, so they are
    filtering quantities for every model.

    Resampling runs under ``lax.cond``. Under ``vmap`` that becomes a select
    and both branches run, so the threshold changes the statistics but not
    the cost. A model whose ``move_cloud`` returns a move (the weighted EnKF)
    is moved and weighted as one cloud instead of particle by particle. The
    caller jits; this function is not jitted.

    Args:
        key: A JAX PRNG key.
        model: The Feynman–Kac model, from `bootstrap` or another constructor.
        observations: y₁:T, one row per step; row t − 1 is assimilated at
            step t.
        num_particles: The number N_𝓔 of particles (a static int).
        resampler: The resampling scheme; `Systematic` by default.
        trigger: When to resample; ``ESSTrigger(0.5)`` by default.
        gradients: How gradients cross resampling; `StopGradient` by
            default (decision D22).
        mask: True where an entry of ``observations`` was observed; passed
            to the model's potential. ``None`` observes everything.
        store_history: Keep every step's particles and filtering weights for
            the smoothers. The ancestors are always kept.

    Returns:
        A `ParticleFilterResult`.

    Raises:
        ValueError: If ``observations`` is not a matrix with at least one
            row, ``mask`` does not match it, or ``num_particles`` is not a
            positive int.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> import filterax.smc as smc
        >>> class Halve(flx.AbstractDynamics):
        ...     def __call__(self, state, t0, t1):
        ...         return 0.5 * state
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(1))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 1))
        >>> unit = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> ssm = smc.StateSpaceModel(
        ...     init=smc.GaussianInit(jnp.zeros(1), unit),
        ...     transition=smc.AdditiveNoiseTransition(Halve(), UnitNoise()),
        ...     obs=smc.GaussianObs(lambda x: x, unit),
        ... )
        >>> result = smc.particle_filter(
        ...     jax.random.key(0), smc.bootstrap(ssm), jnp.zeros((5, 1)), 100
        ... )
        >>> result.log_evidence.shape, result.ess.shape, result.ancestors.shape
        ((), (5,), (5, 100))
    """
    resampler = Systematic() if resampler is None else resampler
    trigger = ESSTrigger(0.5) if trigger is None else trigger
    gradients = StopGradient() if gradients is None else gradients
    _check_inputs(observations, mask, num_particles)
    steps = observations.shape[0]
    log_count = math.log(num_particles)
    # yₜ₊₁ for the look-ahead at step t; the row after T is never used (η_T ≡ 1)
    next_observations = jnp.concatenate(
        [observations[1:], jnp.zeros_like(observations[:1])]
    )
    next_mask = (
        None if mask is None else jnp.concatenate([mask[1:], jnp.ones_like(mask[:1])])
    )
    first_mask = None if mask is None else mask[0]

    # --- initial cloud: x₀ ~ M₀, log w₀ = log η₀(x₀) ---
    key_init, key_steps = jax.random.split(key)
    init_keys = jax.random.split(key_init, num_particles)
    particles = eqx.filter_vmap(model.sample_init)(init_keys)
    initial_particles = particles
    log_lookahead = jax.vmap(
        lambda state: model.log_lookahead(0, state, observations[0], mask=first_mask)
    )(particles)
    log_weights = log_lookahead
    dtype = log_weights.dtype
    log_evidence = einx.logsumexp("e ->", log_weights) - log_count
    identity = jnp.arange(num_particles, dtype=jnp.int32)

    def gather(tree, ancestors):
        return jax.tree.map(lambda leaf: leaf[ancestors], tree)

    def step(carry, inputs):
        particles, log_weights, log_evidence = carry
        t, step_key, obs, next_obs, step_mask, step_next_mask = inputs
        key_resample, key_move = jax.random.split(step_key)

        # --- resample when the trigger fires ---
        resample = trigger(jax.lax.stop_gradient(log_weights))

        def do_resample(operands):
            particles, log_weights = operands
            ancestors = resampler(
                key_resample, jax.lax.stop_gradient(log_weights), num_particles
            )
            new_log_weights = gradients.resampled_log_weights(log_weights, ancestors)
            ancestors = ancestors.astype(jnp.int32)
            return gather(particles, ancestors), new_log_weights, ancestors

        def keep(operands):
            particles, log_weights = operands
            return particles, log_weights, identity

        previous, log_weights, ancestors = jax.lax.cond(
            resample, do_resample, keep, (particles, log_weights)
        )
        before = einx.logsumexp("e ->", log_weights)

        # --- move and weight: xₜ ~ Mₜ(xₜ₋₁, ·), log wₜ = log w̄ₜ₋₁ + log Ψₜ ---
        moved = model.move_cloud(key_move, t, previous, obs, mask=step_mask)
        if moved is None:
            move_keys = jax.random.split(key_move, num_particles)
            current = eqx.filter_vmap(
                lambda k, prev: model.kernel(k, t, prev, obs, mask=step_mask)
            )(move_keys, previous)
            log_potential = eqx.filter_vmap(
                lambda prev, cur: model.log_potential(t, prev, cur, obs, mask=step_mask)
            )(previous, current)
        else:
            current, log_potential = moved
        # log ηₜ(xₜ), the look-ahead to yₜ₊₁ (η_T ≡ 1)
        lookahead = eqx.filter_vmap(
            lambda cur: model.log_lookahead(t, cur, next_obs, mask=step_next_mask)
        )(current)
        lookahead = jnp.where(t < steps, lookahead, 0.0).astype(dtype)
        log_weights = log_weights + log_potential.astype(dtype) + lookahead
        after = einx.logsumexp("e ->", log_weights)
        # a collapsed cloud (every weight zero) has evidence −∞, never NaN
        collapsed = jnp.isneginf(after)
        log_evidence = jnp.where(collapsed, -jnp.inf, log_evidence + after - before)

        # --- filtering quantities: remove log ηₜ ---
        filtering_log_weights = log_weights - lookahead
        correction = einx.logsumexp("e ->", filtering_log_weights) - after
        prefix_evidence = log_evidence + jnp.where(collapsed, 0.0, correction)
        ess = ie.effective_sample_size(jax.lax.stop_gradient(filtering_log_weights))
        ess = jnp.where(collapsed, 0.0, ess)
        outputs = (prefix_evidence, ess, resample, ancestors)
        if store_history:
            outputs = (*outputs, current, filtering_log_weights)
        return (current, log_weights, log_evidence), outputs

    step_keys = jax.random.split(key_steps, steps)
    times = jnp.arange(1, steps + 1)
    (particles, log_weights, log_evidence), outputs = jax.lax.scan(
        step,
        (particles, log_weights, log_evidence),
        (times, step_keys, observations, next_observations, mask, next_mask),
    )
    prefix_evidence, ess, resampled, ancestors = outputs[:4]
    previous_prefix = jnp.concatenate(
        [jnp.zeros((1,), dtype=dtype), prefix_evidence[:-1]]
    )
    # after a collapse the prefix stays −∞: the collapse step carries −∞ and
    # every later increment is 0, so the increments still sum to the evidence
    increments = jnp.where(
        jnp.isneginf(prefix_evidence),
        jnp.where(jnp.isneginf(previous_prefix), 0.0, -jnp.inf),
        prefix_evidence - previous_prefix,
    )
    history = None
    if store_history:
        history_particles, history_log_weights = outputs[4:]
        history = ParticleHistory(
            particles=jax.tree.map(
                lambda first, rest: jnp.concatenate([first[None], rest]),
                initial_particles,
                history_particles,
            ),
            # log w₀ − log η₀ = 0: the initial cloud is equally weighted
            log_weights=jnp.concatenate(
                [jnp.zeros((1, num_particles), dtype=dtype), history_log_weights]
            ),
            ancestors=jnp.concatenate([identity[None], ancestors]),
        )
    return ParticleFilterResult(
        particles=particles,
        log_weights=log_weights,
        log_evidence=log_evidence,
        log_evidence_increments=increments,
        ess=ess,
        resampled=resampled,
        ancestors=ancestors,
        history=history,
    )


def _check_inputs(
    observations: Float[Array, "T N_y"],
    mask: Bool[Array, "T N_y"] | None,
    num_particles: int,
) -> None:
    """Static checks at the boundary."""
    if observations.ndim != 2:
        raise ValueError(
            f"'observations' must have shape (T, N_y), got shape {observations.shape}"
        )
    if observations.shape[0] == 0:
        raise ValueError("'observations' must have at least one step, got T = 0")
    if mask is not None and mask.shape != observations.shape:
        raise ValueError(
            f"'mask' must have the shape of 'observations' {observations.shape}, "
            f"got {mask.shape}"
        )
    if not isinstance(num_particles, int) or num_particles < 1:
        raise ValueError(
            f"'num_particles' must be a positive int, got {num_particles!r}"
        )
