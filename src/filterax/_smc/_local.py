"""The localized particle filter, and a particle analysis for the ensemble loops.

A global particle filter needs a number of particles that grows exponentially
with the number of independent observations. The localized filter of Poterjoy
(2016) weights each region of the state only by its nearby observations, with
the same tapers as the LETKF. `ParticleAnalysis` is the plain bootstrap
analysis as an `AbstractSequentialFilter`, so a particle filter runs in every
loop that runs an ETKF.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._primitives._localization import euclidean_distance, gaspari_cohn
from filterax._protocols import AbstractObsOperator, AbstractSequentialFilter
from filterax._smc._feynman_kac import FeynmanKac
from filterax._smc._resamplers import AbstractResampler, Systematic
from filterax._smc._types import ParticleFilterResult, ParticleHistory
from filterax._types import AnalysisResult


__all__ = ["ParticleAnalysis", "localized_particle_filter"]


def localized_particle_filter(
    key: PRNGKeyArray,
    model: FeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    *,
    radius: float,
    state_coords: Float[Array, "N_x D_s"],
    obs_coords: Float[Array, "N_y D_s"],
    taper: Callable[[Float[Array, "..."], float], Float[Array, "..."]] = gaspari_cohn,
    mixing: float = 0.99,
    weight_floor: float = 1e-6,
    metric: Callable[
        [Float[Array, "N_a D_s"], Float[Array, "N_b D_s"]], Float[Array, "N_a N_b"]
    ] = euclidean_distance,
    resampler: AbstractResampler | None = None,
    mask: Bool[Array, "T N_y"] | None = None,
    store_history: bool = False,
) -> ParticleFilterResult:
    """The localized particle filter of Poterjoy (2016), one observation at a time.

    Each step moves the particles with the model's transition, then assimilates
    the scalar observations y_k in turn. With ρᵢ = ρ(d(sᵢ, s_k); r) the taper
    between state variable i and observation k, α the mixing coefficient, and
    p̂⁽ᵉ⁾ = p(y_k | x⁽ᵉ⁾) / maxₑ p(y_k | x⁽ᵉ⁾), the weights are

        ωᵢ⁽ᵉ⁾ = α ρᵢ p̂⁽ᵉ⁾ + 1 − α ρᵢ           (local, at variable i)
        w⁽ᵉ⁾ = α p̂⁽ᵉ⁾ + 1 − α,   Ω = ∑ₑ w⁽ᵉ⁾    (global, at the observation)

    Far from the observation (ρ = 0) the local weights are uniform; at it they
    are the global weights. The particles are resampled once with w, giving
    ancestors a⁽ᵉ⁾, and each variable is set to a merge of the resampled and the
    prior particles,

        xᵢ⁽ᵉ⁾ ← x̄ᵢ + r₁,ᵢ (xᵢ⁽ᵃᵉ⁾ − x̄ᵢ) + r₂,ᵢ (xᵢ⁽ᵉ⁾ − x̄ᵢ)
        cᵢ = N_𝓔 (1 − ρᵢ) / (ρᵢ Ω),   r₂,ᵢ = cᵢ r₁,ᵢ
        r₁,ᵢ² = (N_𝓔 − 1) σᵢ² / ∑ₑ [xᵢ⁽ᵃᵉ⁾ − x̄ᵢ + cᵢ (xᵢ⁽ᵉ⁾ − x̄ᵢ)]²

    where x̄ᵢ = ∑ₑ Ωᵢ⁽ᵉ⁾ xᵢ⁽ᵉ⁾ and σᵢ² = ∑ₑ Ωᵢ⁽ᵉ⁾ (xᵢ⁽ᵉ⁾ − x̄ᵢ)² / (1 − ∑ₑ (Ωᵢ⁽ᵉ⁾)²)
    are the mean and the unbiased variance under the normalised local weights
    Ωᵢ⁽ᵉ⁾ = ωᵢ⁽ᵉ⁾ / ∑ₑ ωᵢ⁽ᵉ⁾. The unbiased form matches the (N_𝓔 − 1) of r₁,ᵢ,
    so a variable with a small ρᵢ keeps its spread and the merge is continuous
    as ρᵢ → 0. The
    coefficients follow Farchi and Bocquet's restatement of Poterjoy's update
    (2018, Appendix B, equations B1 to B4); the merge keeps the local weighted
    variance σᵢ² exactly, which the tests check. A variable with ρᵢ = 0 keeps
    its particles exactly. This
    version weights each observation's update by that observation alone, on the
    particles the previous observations left, and omits the paper's optional
    kernel-density mapping step.

    The observation errors must be independent: the log-likelihood of y_k is
    ``model.ssm.obs.log_prob`` with every other entry masked. A localized filter
    does not give an unbiased evidence, so ``log_evidence`` and its increments
    are NaN. The ancestry of a merged particle is not one index, so
    ``ancestors`` is the identity, here and in the history, and the
    genealogy smoothers do not apply.

    Args:
        key: A JAX PRNG key.
        model: A `FeynmanKac` model from `bootstrap`, whose state-space model
            supplies the transition and the likelihood.
        observations: y₁:T, one row per step.
        num_particles: The number N_𝓔 of particles (a static int).
        radius: The taper's radius r; with `gaspari_cohn` its half-width, so
            observations farther than 2 r do nothing.
        state_coords: The coordinate sᵢ of each state variable.
        obs_coords: The coordinate s_k of each observation.
        taper: The taper ρ(d; r), with ρ(0) = 1.
        mixing: The mixing coefficient α ∈ (0, 1]; 1 − α is the smallest weight
            relative to the best particle, which keeps the weights from
            collapsing.
        weight_floor: A floor on every weight before normalisation.
        metric: The distance d between two sets of coordinates.
        resampler: The resampling scheme; `Systematic` by default.
        mask: True where an entry of ``observations`` was observed; a masked
            entry is skipped.
        store_history: Keep every step's (equally weighted) particles.

    Returns:
        A `ParticleFilterResult`. ``ess`` is the smallest ESS of the global
        weights w over the step's observations.

    Raises:
        TypeError: If ``model`` is not a `FeynmanKac` with a state-space model.
        ValueError: If the coordinates do not match the state or the
            observations, or ``mixing`` is outside (0, 1].

    References:
        Poterjoy, J. (2016). A localized particle filter for high-dimensional
        nonlinear systems. *Mon. Wea. Rev.*, 144(1), 59–76.
        doi:10.1175/MWR-D-15-0163.1.

        Farchi, A. and Bocquet, M. (2018). Review article: Comparison of local
        particle filters and new implementations. *Nonlin. Processes
        Geophys.*, 25(4), 765–807. doi:10.5194/npg-25-765-2018.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> import filterax.smc as smc
        >>> class Damp(flx.AbstractDynamics):
        ...     def __call__(self, state, t0, t1):
        ...         return 0.9 * state
        >>> class Noise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(4))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 4))
        >>> ssm = smc.StateSpaceModel(
        ...     init=smc.GaussianInit(jnp.zeros(4), lx.DiagonalLinearOperator(
        ...         jnp.ones(4))),
        ...     transition=smc.AdditiveNoiseTransition(Damp(), Noise()),
        ...     obs=smc.GaussianObs(lambda x: x[::2], lx.DiagonalLinearOperator(
        ...         jnp.ones(2))),
        ... )
        >>> grid = jnp.arange(4.0)[:, None]
        >>> result = smc.localized_particle_filter(
        ...     jax.random.key(0), smc.bootstrap(ssm), jnp.zeros((3, 2)), 50,
        ...     radius=1.0, state_coords=grid, obs_coords=grid[::2],
        ... )
        >>> result.particles.shape, bool(jnp.isnan(result.log_evidence))
        ((50, 4), True)
    """
    resampler = Systematic() if resampler is None else resampler
    ssm = getattr(model, "ssm", None)
    if not isinstance(model, FeynmanKac) or ssm is None:
        raise TypeError(
            "localized_particle_filter needs a FeynmanKac model from bootstrap, "
            f"got {type(model).__name__}"
        )
    if not 0.0 < mixing <= 1.0:
        raise ValueError(f"'mixing' must be in (0, 1], got {mixing}")
    if observations.ndim != 2:
        raise ValueError(
            f"'observations' must have shape (T, N_y), got {observations.shape}"
        )
    steps, obs_size = observations.shape
    if obs_coords.shape[0] != obs_size:
        raise ValueError(
            f"'obs_coords' must have one row per observation ({obs_size}), got "
            f"{obs_coords.shape[0]}"
        )
    if mask is None:
        mask = jnp.ones(observations.shape, dtype=bool)

    key_init, key_steps = jr.split(key)
    particles = eqx.filter_vmap(model.sample_init)(jr.split(key_init, num_particles))
    state_size = particles.shape[1]
    if state_coords.shape[0] != state_size:
        raise ValueError(
            f"'state_coords' must have one row per state variable ({state_size}), "
            f"got {state_coords.shape[0]}"
        )
    dtype = particles.dtype
    # ρ_ik between every state variable and every observation, (N_y, N_x)
    tapers = taper(metric(obs_coords, state_coords), radius).astype(dtype)
    one_hots = jnp.eye(obs_size, dtype=bool)

    def assimilate_one(carry, inputs):
        """Assimilate one scalar observation y_k of the step's vector y."""
        particles, obs = carry
        step_key, rho, one_hot, observed = inputs
        # the whole y with every entry but k masked, so a likelihood with
        # per-entry parameters (a Student-t scale) sees its own shapes
        log_likelihood = eqx.filter_vmap(
            lambda state: ssm.obs.log_prob(obs, state, mask=one_hot)
        )(particles).astype(dtype)
        updated, ess = _local_update(
            step_key,
            particles,
            log_likelihood,
            rho,
            mixing=mixing,
            weight_floor=weight_floor,
            resampler=resampler,
        )
        particles = jnp.where(observed, updated, particles)
        ess = jnp.where(observed, ess, jnp.asarray(num_particles, dtype))
        return (particles, obs), ess

    def step(particles, inputs):
        t, step_key, obs, step_mask = inputs
        key_move, key_obs = jr.split(step_key)
        move_keys = jr.split(key_move, num_particles)
        particles = eqx.filter_vmap(lambda k, prev: model.kernel(k, t, prev, obs))(
            move_keys, particles
        )
        obs_keys = jr.split(key_obs, obs_size)
        (particles, _), ess = jax.lax.scan(
            assimilate_one, (particles, obs), (obs_keys, tapers, one_hots, step_mask)
        )
        outputs = (jnp.min(ess), particles) if store_history else jnp.min(ess)
        return particles, outputs

    times = jnp.arange(1, steps + 1)
    initial_particles = particles
    particles, outputs = jax.lax.scan(
        step, particles, (times, jr.split(key_steps, steps), observations, mask)
    )
    nan = jnp.asarray(jnp.nan, dtype)
    identity = jnp.arange(num_particles, dtype=jnp.int32)
    history = None
    if store_history:
        ess, history_particles = outputs
        history = ParticleHistory(
            particles=jnp.concatenate([initial_particles[None], history_particles]),
            log_weights=jnp.zeros((steps + 1, num_particles), dtype),
            ancestors=jnp.broadcast_to(identity, (steps + 1, num_particles)),
        )
    else:
        ess = outputs
    return ParticleFilterResult(
        particles=particles,
        log_weights=jnp.zeros((num_particles,), dtype),
        log_evidence=nan,
        log_evidence_increments=jnp.full((steps,), nan),
        ess=ess,
        resampled=jnp.ones((steps,), dtype=bool),
        ancestors=jnp.broadcast_to(identity, (steps, num_particles)),
        history=history,
    )


def _local_update(
    key: PRNGKeyArray,
    particles: Float[Array, "N_e N_x"],
    log_likelihood: Float[Array, " N_e"],
    rho: Float[Array, " N_x"],
    *,
    mixing: float,
    weight_floor: float,
    resampler: AbstractResampler,
) -> tuple[Float[Array, "N_e N_x"], Float[Array, ""]]:
    """One observation's localized update; returns the particles and the ESS."""
    num_particles = particles.shape[0]
    # p̂⁽ᵉ⁾ = p(y_k | x⁽ᵉ⁾) / maxₑ p(y_k | x⁽ᵉ⁾)
    relative = jnp.exp(log_likelihood - jnp.max(log_likelihood))
    # --- global weights and resampling ---
    # w⁽ᵉ⁾ = α p̂⁽ᵉ⁾ + 1 − α
    global_weights = jnp.maximum(mixing * relative + 1.0 - mixing, weight_floor)
    # Ω = ∑ₑ w⁽ᵉ⁾
    total = einx.sum("e ->", global_weights)
    log_global = jnp.log(global_weights)
    ancestors = resampler(key, log_global, num_particles)
    resampled = particles[ancestors]
    # ESS = Ω² / ∑ₑ (w⁽ᵉ⁾)²
    ess = total**2 / einx.sum("e ->", global_weights**2)
    # --- local weights, mean and variance ---
    # ωᵢ⁽ᵉ⁾ = α ρᵢ p̂⁽ᵉ⁾ + 1 − α ρᵢ
    local = einx.multiply("x, e -> e x", mixing * rho, relative)
    local = einx.add("e x, x -> e x", local, 1.0 - mixing * rho)
    local = jnp.maximum(local, weight_floor)
    # Ωᵢ⁽ᵉ⁾ = ωᵢ⁽ᵉ⁾ / ∑ₑ ωᵢ⁽ᵉ⁾
    normalised = einx.divide("e x, x -> e x", local, einx.sum("e x -> x", local))
    # x̄ᵢ = ∑ₑ Ωᵢ⁽ᵉ⁾ xᵢ⁽ᵉ⁾
    mean = einx.sum("e x -> x", normalised * particles)
    prior_anomalies = einx.subtract("e x, x -> e x", particles, mean)
    resampled_anomalies = einx.subtract("e x, x -> e x", resampled, mean)
    # σᵢ² = ∑ₑ Ωᵢ⁽ᵉ⁾ (xᵢ⁽ᵉ⁾ − x̄ᵢ)² / (1 − ∑ₑ (Ωᵢ⁽ᵉ⁾)²), the unbiased weighted
    # variance; with the 1/N-style divisor the merge would shrink the spread
    # by (N − 1)/N for every ρᵢ > 0 and jump at ρᵢ → 0⁺
    biased = einx.sum("e x -> x", normalised * prior_anomalies**2)
    effective = 1.0 - einx.sum("e x -> x", normalised**2)
    variance = biased / jnp.where(effective > 0, effective, 1.0)
    # --- merge ---
    observed = rho > 0
    safe_rho = jnp.where(observed, rho, 1.0)
    # cᵢ = N_𝓔 (1 − ρᵢ) / (ρᵢ Ω)
    ratio = num_particles * (1.0 - safe_rho) / (safe_rho * total)
    combined = resampled_anomalies + einx.multiply(
        "x, e x -> e x", ratio, prior_anomalies
    )
    spread = einx.sum("e x -> x", combined**2)
    usable = observed & (spread > 0)
    # r₁,ᵢ² = (N_𝓔 − 1) σᵢ² / ∑ₑ [xᵢ⁽ᵃᵉ⁾ − x̄ᵢ + cᵢ (xᵢ⁽ᵉ⁾ − x̄ᵢ)]²
    first = jnp.sqrt((num_particles - 1) * variance / jnp.where(usable, spread, 1.0))
    # r₂,ᵢ = cᵢ r₁,ᵢ
    second = ratio * first
    merged = (
        mean
        + einx.multiply("x, e x -> e x", first, resampled_anomalies)
        + einx.multiply("x, e x -> e x", second, prior_anomalies)
    )
    keep = einx.id("x -> 1 x", ~usable)
    return jnp.where(keep, particles, merged), ess


class ParticleAnalysis(AbstractSequentialFilter, strict=True):
    """One bootstrap particle analysis: weight by a Gaussian likelihood, resample.

        log w⁽ᵉ⁾ = log 𝒩(y; h(x⁽ᵉ⁾), Σ_ε),   x⁽ᵉ⁾ ← x⁽ᵃᵉ⁾
        log p̂(y) = logsumexp(log w) − log N_𝓔

    It runs in every filterax loop that runs an ETKF, next to the ensemble
    Kalman analyses. It is deliberately small: a Gaussian likelihood, a
    resampling at every analysis, and no weights carried between analyses. The
    reported ``log_likelihood`` is the one-step evidence increment log p̂(y),
    whose exponential is unbiased for p(y) under the forecast ensemble.

    The stored ``key`` is only the default, as for `StochasticEnKF`: pass
    ``key=`` to ``analysis`` for a fresh draw in each window.

    Attributes:
        key: The default PRNG key; an int is turned into a key.
        resampler: The resampling scheme; `Systematic` by default.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from filterax.filters import ParticleAnalysis
        >>> particles = jax.random.normal(jax.random.key(0), (100, 2))
        >>> result = ParticleAnalysis().analysis(
        ...     particles, jnp.array([0.5]), lambda x: x[:1],
        ...     lx.DiagonalLinearOperator(jnp.ones(1)), key=jax.random.key(1),
        ... )
        >>> result.particles.shape, result.log_likelihood.shape
        ((100, 2), ())
    """

    key: PRNGKeyArray
    resampler: AbstractResampler

    def __init__(
        self, key: PRNGKeyArray | int = 0, resampler: AbstractResampler | None = None
    ):
        self.key = jr.PRNGKey(key) if isinstance(key, int) else key
        self.resampler = Systematic() if resampler is None else resampler

    def analysis(
        self,
        particles: Float[Array, "N_e N_x"],
        obs: Float[Array, " N_y"],
        obs_op: AbstractObsOperator
        | Callable[[Float[Array, " N_x"]], Float[Array, " N_y"]],
        obs_noise: lx.AbstractLinearOperator,
        *,
        key: PRNGKeyArray | None = None,
        **_: Any,
    ) -> AnalysisResult:
        """Weight the forecast by 𝒩(y; h(x⁽ᵉ⁾), Σ_ε) and resample it.

        Args:
            particles: The forecast particles, one row each.
            obs: The observation y.
            obs_op: The observation map h, applied to one state.
            obs_noise: The observation-noise covariance Σ_ε.
            key: The PRNG key of this analysis; ``None`` uses ``self.key``.

        Returns:
            The resampled particles and log p̂(y).
        """
        step_key = self.key if key is None else key
        num_particles = particles.shape[0]
        # log w⁽ᵉ⁾ = log 𝒩(y; h(x⁽ᵉ⁾), Σ_ε)
        log_weights = jax.vmap(
            lambda state: gaussx_infer.gaussian_log_prob(obs_op(state), obs_noise, obs)
        )(particles)
        ancestors = self.resampler(step_key, log_weights, num_particles)
        # log p̂(y) = logsumexp(log w) − log N_𝓔
        log_likelihood = einx.logsumexp("e ->", log_weights) - math.log(num_particles)
        return AnalysisResult(
            particles=particles[ancestors], log_likelihood=log_likelihood
        )
