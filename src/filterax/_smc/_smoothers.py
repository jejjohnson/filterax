"""Particle smoothers on a particle filter's history.

`genealogy` follows each final particle's ancestors back to step 0;
`backward_sample` draws trajectories by forward-filtering backward-sampling;
`fixed_lag_smooth` follows the ancestors back over a window of L steps. All
three read the `ParticleHistory` that ``particle_filter(...,
store_history=True)`` returns: rows t = 0, …, T, so every trajectory has
T + 1 states, x₀ included.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from filterax._smc._feynman_kac import AbstractFeynmanKac
from filterax._smc._types import ParticleHistory


__all__ = ["backward_sample", "fixed_lag_smooth", "genealogy"]


def genealogy(history: ParticleHistory) -> Float[Array, "N_e T_1 N_x"]:
    """The ancestral path of each final particle, x₀:T⁽ᵇ⁰:ᵀ⁾.

    For final particle e, b_T = e and bₜ₋₁ = aₜ⁽ᵇᵗ⁾. The path, with the final
    filtering weight W_T⁽ᵉ⁾ (``history.log_weights[-1]``), is a weighted
    sample of p(x₀:T | y₁:T) (Kitagawa, 1996). It costs nothing beyond the
    filter, but repeated resampling leaves few distinct ancestors at early
    times; `backward_sample` does not degenerate that way.

    Args:
        history: The history of a particle filter, T + 1 rows.

    Returns:
        One path per final particle, T + 1 states each (x₀ to x_T).

    Examples:
        >>> import jax.numpy as jnp
        >>> particles = jnp.arange(6.0).reshape(3, 2, 1)
        >>> ancestors = jnp.array([[0, 1], [1, 1], [0, 0]])
        >>> history = ParticleHistory(particles, jnp.zeros((3, 2)), ancestors)
        >>> genealogy(history)[..., 0].tolist()
        [[1.0, 2.0, 4.0], [1.0, 2.0, 5.0]]
    """
    num_rows, num_particles = history.ancestors.shape
    final = jnp.arange(num_particles, dtype=history.ancestors.dtype)

    def step(indices, row):
        # bₜ₋₁ = aₜ⁽ᵇᵗ⁾, read from row t
        previous = history.ancestors[row][indices]
        return previous, indices

    # rows T, T − 1, …, 1 give b_T, …, b₁; the carry ends at b₀
    first, later = jax.lax.scan(step, final, jnp.arange(num_rows - 1, 0, -1))
    # (T + 1, N_e) indices in time order
    indices = jnp.concatenate([first[None], later[::-1]])
    paths = _gather_rows(history.particles, indices)
    return jnp.swapaxes(paths, 0, 1)


def backward_sample(
    key: PRNGKeyArray,
    model: AbstractFeynmanKac,
    history: ParticleHistory,
    num_trajectories: int,
) -> Float[Array, "S T_1 N_x"]:
    """Forward-filtering backward-sampling (Godsill, Doucet and West, 2004).

    Draw b_T ~ Cat(W_T), then for t = T − 1, …, 0

        ℙ(bₜ = e) ∝ Wₜ⁽ᵉ⁾ p(xₜ₊₁⁽ᵇᵗ⁺¹⁾ | xₜ⁽ᵉ⁾)

    in the log domain, with the transition density from the model's
    ``log_transition_density``: the target transition, not a guided
    proposal. The weights are the history's filtering weights, so an
    auxiliary model's look-ahead never enters. Each trajectory is an
    unbiased draw from the particle approximation of p(x₀:T | y₁:T). The
    cost is 𝒪(T S N_𝓔) density evaluations, one ``lax.scan`` backwards over
    t with an (S, N_𝓔) array per step.

    Args:
        key: A JAX PRNG key.
        model: The Feynman–Kac model the filter ran; it must define
            ``log_transition_density``.
        history: The history of a particle filter, T + 1 rows.
        num_trajectories: The number S of trajectories (a static int).

    Returns:
        S trajectories of T + 1 states each (x₀ to x_T).

    Raises:
        TypeError: If the model does not define ``log_transition_density``.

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
        >>> result = smc.particle_filter(
        ...     jax.random.key(0), model, jnp.zeros((4, 1)), 50, store_history=True
        ... )
        >>> smc.backward_sample(jax.random.key(1), model, result.history, 8).shape
        (8, 5, 1)
    """
    particles = history.particles
    num_rows = particles.shape[0]
    # fail at the start, naming the method, if the model has no density
    jax.eval_shape(
        lambda: model.log_transition_density(1, particles[0, 0], particles[1, 0])
    )
    key_final, key_steps = jax.random.split(key)
    # b_T ~ Cat(W_T)
    final = jax.random.categorical(
        key_final, history.log_weights[-1], shape=(num_trajectories,)
    )

    def step(next_indices, inputs):
        row, step_key = inputs
        cloud = particles[row]
        # xₜ₊₁⁽ᵇᵗ⁺¹⁾ for each trajectory
        next_states = particles[row + 1][next_indices]

        def log_density(next_state):
            # log p(xₜ₊₁⁽ᵇ⁾ | xₜ⁽ᵉ⁾) for every e; step t + 1 runs t → t + 1
            return eqx.filter_vmap(
                lambda state: model.log_transition_density(row + 1, state, next_state)
            )(cloud)

        # log Wₜ⁽ᵉ⁾ + log p(xₜ₊₁⁽ᵇ⁾ | xₜ⁽ᵉ⁾), shape (S, N_e)
        logits = history.log_weights[row] + jax.vmap(log_density)(next_states)
        indices = jax.random.categorical(step_key, logits, axis=-1)
        return indices, indices

    rows = jnp.arange(num_rows - 2, -1, -1)
    step_keys = jax.random.split(key_steps, num_rows - 1)
    _, earlier = jax.lax.scan(step, final, (rows, step_keys))
    # (T + 1, S) indices in time order
    indices = jnp.concatenate([earlier[::-1], final[None]])
    paths = _gather_rows(particles, indices)
    return jnp.swapaxes(paths, 0, 1)


def fixed_lag_smooth(history: ParticleHistory, lag: int) -> Float[Array, "T_1 N_e N_x"]:
    """Fixed-lag smoothing: each step's ancestors of the cloud L steps later.

    Row t holds, for every particle e at step s = min(t + L, T), its ancestor
    at step t. With the weights W_s (``history.log_weights[s]``) they are a
    weighted sample of p(xₜ | y₁:ₛ), which approximates the smoothing
    marginal when L exceeds the model's memory. Memory stays bounded on long
    series and the paths degenerate less than the full genealogy. L = 0
    gives the filtering particles; L ≥ T gives the genealogy.

    Args:
        history: The history of a particle filter, T + 1 rows.
        lag: The lag L ≥ 0 (a static int).

    Returns:
        T + 1 rows of N_𝓔 particles each.

    Raises:
        ValueError: If ``lag`` is negative.

    Examples:
        >>> import jax.numpy as jnp
        >>> particles = jnp.arange(6.0).reshape(3, 2, 1)
        >>> ancestors = jnp.array([[0, 1], [1, 1], [0, 0]])
        >>> history = ParticleHistory(particles, jnp.zeros((3, 2)), ancestors)
        >>> fixed_lag_smooth(history, 1)[..., 0].tolist()
        [[1.0, 1.0], [2.0, 2.0], [4.0, 5.0]]
    """
    if not isinstance(lag, int) or lag < 0:
        raise ValueError(f"'lag' must be a non-negative int, got {lag!r}")
    ancestors = history.ancestors
    num_rows, num_particles = ancestors.shape
    last = num_rows - 1
    rows = jnp.arange(num_rows)
    # s = min(t + L, T)
    source = jnp.minimum(rows + lag, last)
    identity = jnp.arange(num_particles, dtype=ancestors.dtype)
    indices = jnp.broadcast_to(identity, (num_rows, num_particles))

    def step(offset, indices):
        # read row k = s − offset while k > t: index ← a_k[index]
        row = source - offset
        active = row > rows
        stepped = jnp.take_along_axis(ancestors[jnp.maximum(row, 0)], indices, axis=1)
        return jnp.where(active[:, None], stepped, indices)

    indices = jax.lax.fori_loop(0, min(lag, last), step, indices)
    return _gather_rows(history.particles, indices)


def _gather_rows(
    particles: Float[Array, "T_1 N_e N_x"], indices: Int[Array, "T_1 M"]
) -> Float[Array, "T_1 M N_x"]:
    """Row t of the result is particles[t][indices[t]]."""
    return jax.vmap(lambda cloud, index: cloud[index])(particles, indices)
