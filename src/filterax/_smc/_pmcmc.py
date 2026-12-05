"""Particle MCMC: PMMH and particle Gibbs on a particle filter's evidence.

Both samplers target the exact posterior p(θ | y₁:T) of a state-space model's
parameters θ although the likelihood is only available as the particle
filter's unbiased estimate L̂(θ) (Andrieu, Doucet and Holenstein, 2010).
Neither differentiates anything, so the filters run with `ConstantIndices`.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import integrix.expect as ie
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._smc._feynman_kac import AbstractFeynmanKac
from filterax._smc._filter import particle_filter
from filterax._smc._gradients import ConstantIndices
from filterax._smc._resamplers import AbstractResampler, AbstractTrigger
from filterax._smc._smoothers import backward_sample
from filterax._smc._types import ParticleHistory


__all__ = [
    "PMMHResult",
    "ParticleGibbsResult",
    "log_evidence_sd",
    "particle_gibbs",
    "pmmh",
]


class PMMHResult(eqx.Module, strict=True):
    """What `pmmh` returns: the chain, one row per step.

    Attributes:
        samples: θ after each step; a rejected step repeats the previous θ.
        log_evidence: The stored log L̂(θ) of each sample, from the filter
            that ran when that θ was accepted.
        accepted: Whether each step accepted its proposal.
    """

    samples: Float[Array, "S N_p"]
    log_evidence: Float[Array, " S"]
    accepted: Bool[Array, " S"]


class ParticleGibbsResult(eqx.Module, strict=True):
    """What `particle_gibbs` returns: the chain, one row per sweep.

    Attributes:
        samples: θ after each sweep.
        paths: The state path x₀:T drawn in each sweep, T + 1 states each.
    """

    samples: Float[Array, "S N_p"]
    paths: Float[Array, "S T_1 N_x"]


def pmmh(
    key: PRNGKeyArray,
    log_prior: Callable[[Float[Array, " N_p"]], Float[Array, ""]],
    build_model: Callable[[Float[Array, " N_p"]], AbstractFeynmanKac],
    observations: Float[Array, "T N_y"],
    init_params: Float[Array, " N_p"],
    *,
    num_particles: int,
    num_samples: int,
    proposal_scale: Float[Array, "N_p N_p"],
    resampler: AbstractResampler | None = None,
    trigger: AbstractTrigger | None = None,
    mask: Bool[Array, "T N_y"] | None = None,
) -> PMMHResult:
    """Particle marginal Metropolis–Hastings with a Gaussian random walk.

    Each step proposes θ' = θ + L ξ, ξ ~ 𝒩(0, I), runs one particle filter
    at θ' and accepts with probability

        α(θ, θ') = min(1, p(θ') L̂(θ') / (p(θ) L̂(θ)))

    where L̂(θ) is the estimate stored when θ was accepted. The stored value
    is never recomputed: the ``lax.scan`` carry holds (θ, log L̂(θ)), and a
    chain of S steps runs S + 1 filters. Under that rule the chain's
    invariant distribution is the exact posterior p(θ | y₁:T) for any number
    of particles; recomputing L̂(θ) would break it. The particle count sets
    only the mixing: Doucet et al. (2015) recommend an sd of log L̂ near 1.0
    to 1.7 at the posterior mode, which `log_evidence_sd` measures.

    A proposal outside the prior's support (log p(θ') = −∞) and a filter
    that returns NaN are rejected. The caller jits; this function is not
    jitted.

    Args:
        key: A JAX PRNG key.
        log_prior: log p(θ), up to a constant.
        build_model: The Feynman–Kac model at θ, e.g. ``bootstrap`` of a
            state-space model built from θ.
        observations: y₁:T, one row per step.
        init_params: The starting θ.
        num_particles: The number of particles of each filter (static).
        num_samples: The number S of steps (static).
        proposal_scale: L, the lower Cholesky factor of the random walk's
            covariance.
        resampler: Passed to `particle_filter`.
        trigger: Passed to `particle_filter`.
        mask: Passed to `particle_filter`.

    Returns:
        A `PMMHResult`.

    Raises:
        ValueError: If ``init_params`` is not a vector, ``proposal_scale``
            is not a square matrix of its size, or ``num_samples`` is not a
            positive int.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> import filterax.smc as smc
        >>> class Scale(flx.AbstractDynamics):
        ...     rho: jax.Array
        ...     def __call__(self, state, t0, t1):
        ...         return self.rho * state
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(1))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 1))
        >>> unit = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> def build(theta):
        ...     return smc.bootstrap(smc.StateSpaceModel(
        ...         init=smc.GaussianInit(jnp.zeros(1), unit),
        ...         transition=smc.AdditiveNoiseTransition(
        ...             Scale(theta[0]), UnitNoise()
        ...         ),
        ...         obs=smc.GaussianObs(lambda x: x, unit),
        ...     ))
        >>> result = smc.pmmh(
        ...     jax.random.key(0),
        ...     lambda theta: jnp.where(jnp.abs(theta[0]) < 1, 0.0, -jnp.inf),
        ...     build,
        ...     jnp.zeros((10, 1)),
        ...     jnp.array([0.5]),
        ...     num_particles=50,
        ...     num_samples=20,
        ...     proposal_scale=jnp.array([[0.1]]),
        ... )
        >>> result.samples.shape, result.accepted.shape
        ((20, 1), (20,))
    """
    _check_params(init_params, num_samples)
    if proposal_scale.shape != (init_params.shape[0], init_params.shape[0]):
        raise ValueError(
            "'proposal_scale' must have shape (N_p, N_p) = "
            f"{(init_params.shape[0],) * 2}, got {proposal_scale.shape}"
        )

    def log_evidence(key: PRNGKeyArray, params: Float[Array, " N_p"]):
        result = particle_filter(
            key,
            build_model(params),
            observations,
            num_particles,
            resampler=resampler,
            trigger=trigger,
            gradients=ConstantIndices(),
            mask=mask,
        )
        # a filter that fails is a proposal with zero evidence
        return jnp.nan_to_num(result.log_evidence, nan=-jnp.inf, posinf=-jnp.inf)

    key_init, key_steps = jax.random.split(key)
    # the one filter at θ₀; its estimate is stored and reused until a move
    log_target = log_prior(init_params)
    log_lik = log_evidence(key_init, init_params)

    def step(carry, step_key):
        params, log_lik, log_target = carry
        key_propose, key_filter, key_accept = jax.random.split(step_key, 3)
        # θ' = θ + L ξ
        noise = jax.random.normal(key_propose, params.shape, dtype=params.dtype)
        proposal = params + proposal_scale @ noise
        proposal_log_prior = log_prior(proposal)
        # one filter at θ' only; L̂(θ) comes from the carry
        proposal_log_lik = log_evidence(key_filter, proposal)
        log_ratio = proposal_log_prior + proposal_log_lik - log_target - log_lik
        log_ratio = jnp.where(jnp.isneginf(proposal_log_prior), -jnp.inf, log_ratio)
        log_ratio = jnp.nan_to_num(log_ratio, nan=-jnp.inf)
        accept = jnp.log(jax.random.uniform(key_accept, dtype=log_ratio.dtype)) < (
            log_ratio
        )
        params = jnp.where(accept, proposal, params)
        log_lik = jnp.where(accept, proposal_log_lik, log_lik)
        log_target = jnp.where(accept, proposal_log_prior, log_target)
        return (params, log_lik, log_target), (params, log_lik, accept)

    _, (samples, log_liks, accepted) = jax.lax.scan(
        step,
        (init_params, log_lik, log_target),
        jax.random.split(key_steps, num_samples),
    )
    return PMMHResult(samples=samples, log_evidence=log_liks, accepted=accepted)


def particle_gibbs(
    key: PRNGKeyArray,
    build_model: Callable[[Float[Array, " N_p"]], AbstractFeynmanKac],
    update_params: Callable[
        [PRNGKeyArray, Float[Array, "T_1 N_x"], Float[Array, " N_p"]],
        Float[Array, " N_p"],
    ],
    observations: Float[Array, "T N_y"],
    init_params: Float[Array, " N_p"],
    *,
    num_particles: int,
    num_samples: int,
    mask: Bool[Array, "T N_y"] | None = None,
) -> ParticleGibbsResult:
    """Particle Gibbs: conditional SMC with backward sampling, then θ | x₀:T.

    Each sweep alternates

        x₀:T ~ CSMC(· | x₀:T^ref, θ),   then   θ ~ p(θ | x₀:T, y₁:T)

    Conditional SMC is a particle filter in which particle 0 follows the
    reference path x₀:T^ref at every step: it is resampled with
    ``integrix.expect.resample_conditional``, which keeps ancestor 0 at slot
    0, and its move is overwritten by the reference state. A new path is then
    drawn by backward sampling through the model's
    ``log_transition_density``; it leaves p(x₀:T | y₁:T, θ) invariant
    (Andrieu, Doucet and Holenstein, 2010; Whiteley, 2010) and becomes the
    next reference. The first reference is a backward-sampled path of an
    ordinary particle filter at ``init_params``.

    ``update_params(key, path, params)`` draws θ from its full conditional,
    for instance a conjugate update; ``path`` holds the T + 1 states x₀:T.
    The caller jits; this function is not jitted.

    Args:
        key: A JAX PRNG key.
        build_model: The Feynman–Kac model at θ. It must define
            ``log_transition_density`` and move particles one at a time
            (no ``move_cloud``).
        update_params: Draws θ | x₀:T, y₁:T.
        observations: y₁:T, one row per step.
        init_params: The starting θ.
        num_particles: The number of particles of conditional SMC (static).
        num_samples: The number S of sweeps (static).
        mask: True where an entry of ``observations`` was observed.

    Returns:
        A `ParticleGibbsResult`.

    Raises:
        ValueError: If ``init_params`` is not a vector or ``num_samples``
            is not a positive int.
        TypeError: If the model has no ``log_transition_density`` or moves
            the whole cloud at once.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> import filterax.smc as smc
        >>> class Scale(flx.AbstractDynamics):
        ...     rho: jax.Array
        ...     def __call__(self, state, t0, t1):
        ...         return self.rho * state
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(1))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 1))
        >>> unit = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> def build(theta):
        ...     return smc.bootstrap(smc.StateSpaceModel(
        ...         init=smc.GaussianInit(jnp.zeros(1), unit),
        ...         transition=smc.AdditiveNoiseTransition(
        ...             Scale(theta[0]), UnitNoise()
        ...         ),
        ...         obs=smc.GaussianObs(lambda x: x, unit),
        ...     ))
        >>> def keep(key, path, theta):
        ...     return theta
        >>> result = smc.particle_gibbs(
        ...     jax.random.key(0), build, keep, jnp.zeros((10, 1)),
        ...     jnp.array([0.5]), num_particles=20, num_samples=5,
        ... )
        >>> result.samples.shape, result.paths.shape
        ((5, 1), (5, 11, 1))
    """
    _check_params(init_params, num_samples)
    _check_conditional_model(build_model(init_params), observations)

    key_init, key_path, key_steps = jax.random.split(key, 3)
    # the first reference: one backward-sampled path of an ordinary filter
    first_model = build_model(init_params)
    first = particle_filter(
        key_init,
        first_model,
        observations,
        num_particles,
        gradients=ConstantIndices(),
        mask=mask,
        store_history=True,
    )
    assert first.history is not None
    reference = backward_sample(key_path, first_model, first.history, 1)[0]

    def sweep(carry, step_key):
        params, reference = carry
        key_csmc, key_backward, key_update = jax.random.split(step_key, 3)
        model = build_model(params)
        history = _conditional_particle_filter(
            key_csmc, model, observations, num_particles, reference, mask=mask
        )
        path = backward_sample(key_backward, model, history, 1)[0]
        params = update_params(key_update, path, params)
        return (params, path), (params, path)

    _, (samples, paths) = jax.lax.scan(
        sweep, (init_params, reference), jax.random.split(key_steps, num_samples)
    )
    return ParticleGibbsResult(samples=samples, paths=paths)


def log_evidence_sd(
    key: PRNGKeyArray,
    model: AbstractFeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    num_runs: int = 32,
    *,
    mask: Bool[Array, "T N_y"] | None = None,
) -> Float[Array, ""]:
    """The standard deviation of log L̂ over independent filter runs.

    Use it to choose the particle count of `pmmh`: Doucet et al. (2015)
    recommend an sd near 1.0 to 1.7 at the posterior mode. On the AR(1)
    model of the design page a bootstrap filter gives 1.63 at 100 particles
    and 0.505 at 1,000.

    Args:
        key: A JAX PRNG key.
        model: The Feynman–Kac model, at a θ near the posterior mode.
        observations: y₁:T, one row per step.
        num_particles: The number of particles of each run (static).
        num_runs: The number of independent runs (static, at least 2).
        mask: Passed to `particle_filter`.

    Returns:
        The sample standard deviation of log L̂ over the runs.

    Raises:
        ValueError: If ``num_runs`` is not an int of at least 2.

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
        >>> model = smc.bootstrap(smc.StateSpaceModel(
        ...     init=smc.GaussianInit(jnp.zeros(1), unit),
        ...     transition=smc.AdditiveNoiseTransition(Halve(), UnitNoise()),
        ...     obs=smc.GaussianObs(lambda x: x, unit),
        ... ))
        >>> sd = smc.log_evidence_sd(jax.random.key(0), model, jnp.zeros((10, 1)), 50)
        >>> bool(sd >= 0)
        True
    """
    if not isinstance(num_runs, int) or num_runs < 2:
        raise ValueError(f"'num_runs' must be an int of at least 2, got {num_runs!r}")
    keys = jax.random.split(key, num_runs)
    log_evidence = eqx.filter_vmap(
        lambda k: (
            particle_filter(
                k,
                model,
                observations,
                num_particles,
                gradients=ConstantIndices(),
                mask=mask,
            ).log_evidence
        )
    )(keys)
    return jnp.std(log_evidence, ddof=1)


def _conditional_particle_filter(
    key: PRNGKeyArray,
    model: AbstractFeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    reference: Float[Array, "T_1 N_x"],
    *,
    mask: Bool[Array, "T N_y"] | None = None,
) -> ParticleHistory:
    """Conditional SMC: a particle filter with particle 0 on ``reference``.

    Every step resamples with ``resample_conditional`` (ancestor 0 kept at
    slot 0, the others multinomial), moves the particles with the model's
    kernel and then sets particle 0 to the reference state, and weights them
    with the potential. The look-ahead of an auxiliary model enters the
    carried weights and is removed from the stored ones, as in
    `particle_filter`. Returns the history (T + 1 rows) for backward
    sampling.
    """
    steps = observations.shape[0]
    next_observations = jnp.concatenate(
        [observations[1:], jnp.zeros_like(observations[:1])]
    )
    next_mask = (
        None if mask is None else jnp.concatenate([mask[1:], jnp.ones_like(mask[:1])])
    )
    first_mask = None if mask is None else mask[0]

    key_init, key_steps = jax.random.split(key)
    particles = eqx.filter_vmap(model.sample_init)(
        jax.random.split(key_init, num_particles)
    )
    particles = particles.at[0].set(reference[0])
    initial_particles = particles
    log_weights = jax.vmap(
        lambda state: model.log_lookahead(0, state, observations[0], mask=first_mask)
    )(particles)
    dtype = log_weights.dtype

    def step(carry, inputs):
        particles, log_weights = carry
        t, step_key, obs, next_obs, step_mask, step_next_mask, ref = inputs
        key_resample, key_move = jax.random.split(step_key)
        # aₜ: ancestor 0 at slot 0, the rest ~ Cat(Wₜ₋₁); weights become equal
        ancestors = ie.resample_conditional(
            key_resample, log_weights, num_particles, keep=0, slot=0
        ).astype(jnp.int32)
        previous = particles[ancestors]
        current = eqx.filter_vmap(
            lambda k, prev: model.kernel(k, t, prev, obs, mask=step_mask)
        )(jax.random.split(key_move, num_particles), previous)
        # particle 0 follows the reference
        current = current.at[0].set(ref)
        log_potential = eqx.filter_vmap(
            lambda prev, cur: model.log_potential(t, prev, cur, obs, mask=step_mask)
        )(previous, current).astype(dtype)
        lookahead = eqx.filter_vmap(
            lambda cur: model.log_lookahead(t, cur, next_obs, mask=step_next_mask)
        )(current)
        lookahead = jnp.where(t < steps, lookahead, 0.0).astype(dtype)
        log_weights = log_potential + lookahead
        return (current, log_weights), (current, log_potential, ancestors)

    _, (history_particles, history_log_weights, ancestors) = jax.lax.scan(
        step,
        (particles, log_weights),
        (
            jnp.arange(1, steps + 1),
            jax.random.split(key_steps, steps),
            observations,
            next_observations,
            mask,
            next_mask,
            reference[1:],
        ),
    )
    return ParticleHistory(
        particles=jnp.concatenate([initial_particles[None], history_particles]),
        log_weights=jnp.concatenate(
            [jnp.zeros((1, num_particles), dtype=dtype), history_log_weights]
        ),
        ancestors=jnp.concatenate(
            [jnp.arange(num_particles, dtype=jnp.int32)[None], ancestors]
        ),
    )


def _check_params(init_params: Float[Array, " N_p"], num_samples: int) -> None:
    """Static checks shared by the samplers."""
    if init_params.ndim != 1:
        raise ValueError(
            f"'init_params' must be a vector, got shape {init_params.shape}"
        )
    if not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(f"'num_samples' must be a positive int, got {num_samples!r}")


def _check_conditional_model(
    model: AbstractFeynmanKac, observations: Float[Array, "T N_y"]
) -> None:
    """Conditional SMC moves one particle at a time and backward-samples."""
    if observations.ndim != 2 or observations.shape[0] == 0:
        raise ValueError(
            "'observations' must have shape (T, N_y) with T ≥ 1, got shape "
            f"{observations.shape}"
        )
    state = jax.eval_shape(model.sample_init, jax.random.key(0))
    cloud = jax.ShapeDtypeStruct((2, *state.shape), state.dtype)
    moved = jax.eval_shape(
        lambda c: model.move_cloud(jax.random.key(0), 1, c, observations[0]), cloud
    )
    if moved is not None:
        raise TypeError(
            f"particle_gibbs needs a model that moves one particle at a time; "
            f"{type(model).__name__} moves the whole cloud (move_cloud)"
        )
    # raises TypeError, naming the method, when the density is missing
    jax.eval_shape(
        lambda s: model.log_transition_density(1, s, s),
        jax.ShapeDtypeStruct(state.shape, state.dtype),
    )
