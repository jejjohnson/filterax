"""Tempered SMC: from the prior to the posterior through p(θ) exp(−λ Φ(θ)).

Tempered SMC and EKI solve the same inverse problem along the same path: the
tempered targets πₙ(θ) ∝ p(θ) exp(−λₙ Φ(θ)) with λ from 0 to 1, and EKI's
``algo_time`` is that λ. EKI moves every particle along one Kalman gain;
tempered SMC reweights, resamples and moves with MCMC, which is exact as the
particle count grows. Both sit behind `AbstractProcess` and
`AbstractScheduler` (decision D21), so `ESSScheduler` also steps EKI.
"""

from __future__ import annotations

import abc
import math
from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int, PRNGKeyArray

from filterax._checks import check_ensemble_size, reached_time_one
from filterax._protocols import AbstractProcess, AbstractScheduler
from filterax._smc._resamplers import AbstractResampler, Systematic


__all__ = [
    "AbstractRejuvenation",
    "ESSScheduler",
    "RandomWalkMH",
    "TemperedSMC",
    "TemperedSMCModel",
    "TemperedSMCState",
    "WasteFree",
]

#: the optimal-scaling constant of a random-walk Metropolis proposal
_OPTIMAL_SCALE = 2.38

#: θ ↦ (log πₙ(θ), G(θ)), the tempered log-target and the forward evaluation
LogDensity = Callable[
    [Float[Array, " N_p"]], tuple[Float[Array, ""], Float[Array, " N_d"]]
]


def misfits(
    forward_evals: Float[Array, "J N_d"],
    obs: Float[Array, " N_d"],
    noise_cov: lx.AbstractLinearOperator,
) -> Float[Array, " J"]:
    """Φⱼ = ½ ‖y − G(θ⁽ʲ⁾)‖²_Σε⁻¹, through a structured solve.

    Args:
        forward_evals: G(θ⁽ʲ⁾), one row per particle.
        obs: The data y.
        noise_cov: The noise covariance Σ_ε; applied with
            `gaussx_linalg.solve_rows`, never inverted.

    Returns:
        The misfit of each particle.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> phi = misfits(
        ...     jnp.array([[1.0, 0.0], [0.0, 2.0]]),
        ...     jnp.zeros(2),
        ...     lx.DiagonalLinearOperator(jnp.ones(2)),
        ... )
        >>> phi.tolist()
        [0.5, 2.0]
    """
    # r = y − G(θ⁽ʲ⁾)
    residuals = obs - forward_evals
    # Σ_ε⁻¹ r, row-wise
    precision_residuals = gaussx_linalg.solve_rows(noise_cov, residuals)
    # Φⱼ = ½ rⱼᵀ Σ_ε⁻¹ rⱼ
    return 0.5 * einx.dot("j d, j d -> j", residuals, precision_residuals)


def _tempered_log_weights(
    step: Float[Array, ""], phi: Float[Array, " J"]
) -> Float[Array, " J"]:
    """−δ Φⱼ, with a non-finite misfit (a failed forward run) given weight 0.

    A NaN or infinite Φⱼ would make every comparison of the bisection false
    and the evidence NaN; it is a particle with zero likelihood instead.
    """
    return jnp.where(jnp.isfinite(phi), -step * phi, -jnp.inf)


def _log_ess(log_weights: Float[Array, " J"]) -> Float[Array, ""]:
    """log ESS = 2 logsumexp(log w) − logsumexp(2 log w)."""
    return 2 * einx.logsumexp("j ->", log_weights) - einx.logsumexp(
        "j ->", 2 * log_weights
    )


class ESSScheduler(AbstractScheduler, strict=True):
    """Δλₙ so that the incremental weights keep an ESS of κ J.

        ESS(Δλ) = (∑ⱼ exp(−Δλ Φⱼ))² / ∑ⱼ exp(−2 Δλ Φⱼ) = κ J

    found by bisection on [0, 1 − λₙ] under ``lax.while_loop``. When even
    Δλ = 1 − λₙ keeps the ESS at or above κ J, that is the step, so λ ends
    exactly at 1 (Jasra et al., 2011). It reads only ``forward_evals``,
    ``obs``, ``noise_cov`` and ``algo_time``, as `DataMisfitController`
    does, so it steps `filterax.processes.EKI` as well as `TemperedSMC`.

    Attributes:
        target: The fraction κ ∈ (0, 1) of particles the ESS keeps.
        tolerance: Bisection stops when |ESS/J − κ| is below this.
        max_bisections: The most bisection steps.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> state = flx.ProcessState(
        ...     particles=jnp.zeros((4, 1)),
        ...     forward_evals=jnp.array([[0.0], [1.0], [2.0], [3.0]]),
        ...     obs=jnp.zeros(1),
        ...     noise_cov=lx.DiagonalLinearOperator(jnp.full(1, 0.01)),
        ...     step=jnp.asarray(0),
        ...     algo_time=jnp.asarray(0.0),
        ... )
        >>> dt = ESSScheduler(target=0.5).get_dt(state)
        >>> bool(0.0 < dt < 1.0)
        True
    """

    target: float = eqx.field(static=True, default=0.5)
    tolerance: float = eqx.field(static=True, default=1e-6)
    max_bisections: int = eqx.field(static=True, default=60)

    def __check_init__(self) -> None:
        """The target is a fraction and the bisection settings are positive."""
        if not 0.0 < self.target < 1.0:
            raise ValueError(f"'target' must be in (0, 1), got {self.target}")
        if not self.tolerance > 0:
            raise ValueError(f"'tolerance' must be positive, got {self.tolerance}")
        if self.max_bisections < 1:
            raise ValueError(
                f"'max_bisections' must be positive, got {self.max_bisections}"
            )

    def get_dt(self, state: Any) -> Float[Array, ""]:
        """The step Δλₙ ∈ [0, 1 − λₙ]."""
        phi = misfits(state.forward_evals, state.obs, state.noise_cov)
        # Φ is shift-invariant for the ESS; centring on the smallest finite
        # value keeps exp(−δΦ) in range
        phi = phi - jnp.min(jnp.where(jnp.isfinite(phi), phi, jnp.inf))
        count = phi.shape[0]
        log_target = math.log(self.target * count)
        remaining = jnp.maximum(1.0 - state.algo_time, 0.0).astype(phi.dtype)

        def log_ess_at(step):
            return _log_ess(_tempered_log_weights(step, phi))

        def relative_gap(step):
            # ESS(δ)/J − κ
            return jnp.exp(log_ess_at(step)) / count - self.target

        def cond(carry):
            low, high, index = carry
            middle = 0.5 * (low + high)
            unsettled = jnp.abs(relative_gap(middle)) > self.tolerance
            return (index < self.max_bisections) & unsettled

        def body(carry):
            low, high, index = carry
            middle = 0.5 * (low + high)
            above = log_ess_at(middle) >= log_target
            low = jnp.where(above, middle, low)
            high = jnp.where(above, high, middle)
            return low, high, index + 1

        zero = jnp.zeros((), dtype=phi.dtype)
        low, high, _ = jax.lax.while_loop(cond, body, (zero, remaining, 0))
        middle = 0.5 * (low + high)
        # the midpoint if it hit the target, else the side that keeps ESS ≥ κJ
        bisected = jnp.where(
            jnp.abs(relative_gap(middle)) <= self.tolerance, middle, low
        )
        whole_step_fits = log_ess_at(remaining) >= log_target
        return jnp.where(whole_step_fits, remaining, bisected)


class TemperedSMCState(eqx.Module, strict=True):
    """The running state of `TemperedSMC`: `ProcessState`'s fields and more.

    Attributes:
        particles: The particles θ⁽ʲ⁾, equally weighted after each stage.
        forward_evals: G(θ⁽ʲ⁾) of the current particles.
        obs: The data y.
        noise_cov: The noise covariance Σ_ε.
        step: The number of stages taken.
        algo_time: The temperature λₙ ∈ [0, 1].
        log_weights: The particles' log-weights (0 after resampling).
        log_evidence: log Ẑ, whose exponential is unbiased for p(y) at λ = 1.
        acceptance: The mean Metropolis acceptance rate of the last stage.
    """

    particles: Float[Array, "J N_p"]
    forward_evals: Float[Array, "J N_d"]
    obs: Float[Array, " N_d"]
    noise_cov: lx.AbstractLinearOperator
    step: Int[Array, ""]
    algo_time: Float[Array, ""]
    log_weights: Float[Array, " J"]
    log_evidence: Float[Array, ""]
    acceptance: Float[Array, ""]


class AbstractRejuvenation(eqx.Module, strict=True):
    """An MCMC move that leaves the current tempered target invariant.

    It receives the resampled particles, their forward evaluations, the
    log-target θ ↦ (log πₙ(θ), G(θ)) and a proposal covariance estimated
    from the weighted cloud, and returns J particles.
    """

    @abc.abstractmethod
    def num_resampled(self, num_particles: int) -> int:
        """How many ancestors to resample from a cloud of ``num_particles``."""

    @abc.abstractmethod
    def __call__(
        self,
        key: PRNGKeyArray,
        particles: Float[Array, "M N_p"],
        log_density: LogDensity,
        proposal_cov: Float[Array, "N_p N_p"],
    ) -> tuple[Float[Array, "J N_p"], Float[Array, "J N_d"], Float[Array, ""]]:
        """Move the particles; return them, their G(θ) and the acceptance."""


class RandomWalkMH(AbstractRejuvenation, strict=True):
    """Random-walk Metropolis steps on every particle.

        θ′ = θ + L ξ,   ξ ~ 𝒩(0, I),   L = s chol(Σ̂_θ)
        accept with probability min(1, πₙ(θ′) / πₙ(θ))

    with s = 2.38 / √D_θ, the optimal-scaling rule, unless ``scale`` is set,
    and Σ̂_θ the weighted cloud's covariance, recomputed at every stage.

    Attributes:
        steps: Metropolis steps per stage.
        scale: The factor s; ``None`` for 2.38 / √D_θ.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> move = RandomWalkMH(steps=5)
        >>> log_density = lambda theta: (-0.5 * jnp.sum(theta**2), theta)
        >>> particles = jax.random.normal(jax.random.key(0), (16, 2))
        >>> moved, evals, rate = move(
        ...     jax.random.key(1), particles, log_density, jnp.eye(2)
        ... )
        >>> moved.shape, evals.shape
        ((16, 2), (16, 2))
    """

    steps: int = eqx.field(static=True, default=20)
    scale: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """At least one step."""
        if self.steps < 1:
            raise ValueError(f"'steps' must be positive, got {self.steps}")

    def num_resampled(self, num_particles: int) -> int:
        """All of them."""
        return num_particles

    def __call__(
        self,
        key: PRNGKeyArray,
        particles: Float[Array, "M N_p"],
        log_density: LogDensity,
        proposal_cov: Float[Array, "N_p N_p"],
    ) -> tuple[Float[Array, "J N_p"], Float[Array, "J N_d"], Float[Array, ""]]:
        """``steps`` Metropolis steps on each particle, run in parallel."""
        factor = _proposal_factor(proposal_cov, self.scale)
        log_target, forward_evals = jax.vmap(log_density)(particles)

        def one_step(carry, step_key):
            theta, log_target, forward_evals = carry
            theta, log_target, forward_evals, accepted = _metropolis_step(
                step_key, theta, log_target, forward_evals, log_density, factor
            )
            return (theta, log_target, forward_evals), einx.mean("j ->", accepted)

        keys = jax.random.split(key, self.steps)
        (particles, _, forward_evals), rates = jax.lax.scan(
            one_step, (particles, log_target, forward_evals), keys
        )
        return particles, forward_evals, einx.mean("s ->", rates)


class WasteFree(AbstractRejuvenation, strict=True):
    """Waste-free SMC: resample M = J/P particles, keep every MCMC state.

    Each of the M resampled particles starts a chain of P − 1 random-walk
    Metropolis steps, and all P states of every chain form the next cloud
    of M P = J particles (Dau & Chopin, 2022). No intermediate state is
    discarded. A stage costs J forward evaluations: M to score the
    resampled starting states at the new temperature, and J − M for the
    chains.

    Attributes:
        chain_length: P, which must divide the particle count.
        scale: The proposal factor s; ``None`` for 2.38 / √D_θ.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> move = WasteFree(chain_length=4)
        >>> move.num_resampled(16)
        4
        >>> log_density = lambda theta: (-0.5 * jnp.sum(theta**2), theta)
        >>> particles = jax.random.normal(jax.random.key(0), (4, 2))
        >>> moved, _, _ = move(jax.random.key(1), particles, log_density, jnp.eye(2))
        >>> moved.shape
        (16, 2)
    """

    chain_length: int = eqx.field(static=True)
    scale: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """A chain has at least two states."""
        if self.chain_length < 2:
            raise ValueError(
                f"'chain_length' must be at least 2, got {self.chain_length}"
            )

    def num_resampled(self, num_particles: int) -> int:
        """M = J / P.

        Raises:
            ValueError: If P does not divide J.
        """
        if num_particles % self.chain_length:
            raise ValueError(
                f"'chain_length' {self.chain_length} must divide the particle "
                f"count {num_particles}"
            )
        return num_particles // self.chain_length

    def __call__(
        self,
        key: PRNGKeyArray,
        particles: Float[Array, "M N_p"],
        log_density: LogDensity,
        proposal_cov: Float[Array, "N_p N_p"],
    ) -> tuple[Float[Array, "J N_p"], Float[Array, "J N_d"], Float[Array, ""]]:
        """P − 1 steps per chain; every state is kept."""
        factor = _proposal_factor(proposal_cov, self.scale)
        log_target, forward_evals = jax.vmap(log_density)(particles)

        def one_step(carry, step_key):
            theta, log_target, forward_evals = carry
            theta, log_target, forward_evals, accepted = _metropolis_step(
                step_key, theta, log_target, forward_evals, log_density, factor
            )
            carry = (theta, log_target, forward_evals)
            return carry, (theta, forward_evals, einx.mean("m ->", accepted))

        keys = jax.random.split(key, self.chain_length - 1)
        _, (states, evals, rates) = jax.lax.scan(
            one_step, (particles, log_target, forward_evals), keys
        )
        # (P, M, ·): the starting states, then every step
        states = jnp.concatenate([particles[None], states])
        evals = jnp.concatenate([forward_evals[None], evals])
        return (
            einx.id("p m d -> (p m) d", states),
            einx.id("p m d -> (p m) d", evals),
            einx.mean("s ->", rates),
        )


def _proposal_factor(
    proposal_cov: Float[Array, "N_p N_p"], scale: float | None
) -> Float[Array, "N_p N_p"]:
    """L = s chol(Σ̂_θ + εI), s = 2.38/√D_θ by default.

    ε = √eps · tr(Σ̂_θ)/D_θ scales with the cloud, so a degenerate or badly
    scaled cloud still has a factor. If the factor is still not finite (a
    collapsed cloud in float32), the proposal falls back to the diagonal
    sd(θ), floored at √eps.
    """
    size = proposal_cov.shape[0]
    factor = _OPTIMAL_SCALE / math.sqrt(size) if scale is None else scale
    dtype = proposal_cov.dtype
    root_eps = math.sqrt(float(jnp.finfo(dtype).eps))
    variances = jnp.diagonal(proposal_cov)
    level = jnp.maximum(jnp.mean(variances), jnp.finfo(dtype).tiny)
    jitter = root_eps * level * jnp.eye(size, dtype=dtype)
    cholesky = jnp.linalg.cholesky(proposal_cov + jitter)
    diagonal = jnp.diag(jnp.sqrt(jnp.maximum(variances, root_eps * level)))
    cholesky = jnp.where(jnp.all(jnp.isfinite(cholesky)), cholesky, diagonal)
    return factor * cholesky


def _metropolis_step(
    key: PRNGKeyArray,
    theta: Float[Array, "M N_p"],
    log_target: Float[Array, " M"],
    forward_evals: Float[Array, "M N_d"],
    log_density: LogDensity,
    factor: Float[Array, "N_p N_p"],
) -> tuple[
    Float[Array, "M N_p"], Float[Array, " M"], Float[Array, "M N_d"], Float[Array, " M"]
]:
    """One random-walk Metropolis step on every chain."""
    key_move, key_accept = jax.random.split(key)
    noise = jax.random.normal(key_move, theta.shape, dtype=theta.dtype)
    # θ′ = θ + L ξ
    proposal = theta + einx.dot("m k, d k -> m d", noise, factor)
    proposal_log_target, proposal_evals = jax.vmap(log_density)(proposal)
    # accept when log u < log πₙ(θ′) − log πₙ(θ)
    log_uniform = jnp.log(
        jax.random.uniform(key_accept, log_target.shape, dtype=theta.dtype)
    )
    accepted = log_uniform < proposal_log_target - log_target
    theta = jnp.where(accepted[:, None], proposal, theta)
    log_target = jnp.where(accepted, proposal_log_target, log_target)
    forward_evals = jnp.where(accepted[:, None], proposal_evals, forward_evals)
    return theta, log_target, forward_evals, accepted.astype(theta.dtype)


class TemperedSMC(AbstractProcess, strict=True):
    """Adaptive tempered SMC as an `AbstractProcess`.

        πₙ(θ) ∝ p(θ) exp(−λₙ Φ(θ)),   0 = λ₀ < λ₁ < … < λ_K = 1

    One stage, with Δλₙ from the scheduler:

    1. reweight, log wⱼ += −Δλₙ Φⱼ;
    2. log Ẑ += logsumexp(log w) − logsumexp(log w before);
    3. resample;
    4. move with an MCMC kernel that leaves πₙ₊₁ invariant.

    With p(y | θ) = 𝒩(y; G(θ), Σ_ε) = exp(−Φ(θ)) / √det(2π Σ_ε) and a
    normalised ``log_prior``, Ẑ at λ = 1 is unbiased for the evidence p(y)
    (Del Moral, Doucet & Jasra, 2006): log Ẑ starts at −½ log det(2π Σ_ε).

    Unlike EKI it holds ``forward_fn``, because the MCMC moves evaluate it;
    ``update`` still takes ``forward_evals`` of the current particles, so
    the outer loop is EKI's. The returned state's
    ``forward_evals`` are those of the moved particles, so a loop can reuse
    them instead of evaluating again.

    Attributes:
        log_prior: log p(θ), one parameter vector.
        forward_fn: G, from one parameter vector to the predicted data.
        scheduler: Picks Δλₙ; `ESSScheduler` by default.
        resampler: The resampling scheme; `Systematic` by default.
        rejuvenation: The MCMC move; ``RandomWalkMH(steps=20)`` by default.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> process = TemperedSMC(
        ...     log_prior=lambda theta: -0.5 * jnp.sum(theta**2),
        ...     forward_fn=lambda theta: theta,
        ...     rejuvenation=RandomWalkMH(steps=2),
        ... )
        >>> particles = jax.random.normal(jax.random.key(0), (32, 2))
        >>> noise = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> state = process.init(particles, jnp.ones(2), noise)
        >>> evals = jax.vmap(process.forward_fn)(state.particles)
        >>> state = process.update(state, evals, key=jax.random.key(1))
        >>> bool(0.0 < state.algo_time <= 1.0), int(state.step)
        (True, 1)
    """

    log_prior: Callable[[Float[Array, " N_p"]], Float[Array, ""]]
    forward_fn: Callable[[Float[Array, " N_p"]], Float[Array, " N_d"]]
    scheduler: AbstractScheduler = eqx.field(default_factory=lambda: ESSScheduler())
    resampler: AbstractResampler = eqx.field(default_factory=Systematic)
    rejuvenation: AbstractRejuvenation = eqx.field(
        default_factory=lambda: RandomWalkMH(steps=20)
    )

    # TemperedSMCState has ProcessState's fields and more; ProcessState is a
    # concrete strict Module, so it cannot be subclassed and ty sees an override
    def init(  # ty: ignore[invalid-method-override]
        self,
        particles: Float[Array, "J N_p"],
        obs: Float[Array, " N_d"],
        noise_cov: lx.AbstractLinearOperator,
    ) -> TemperedSMCState:
        """λ₀ = 0 with prior draws, equal weights and log Ẑ₀ = −½ log det(2π Σ_ε)."""
        check_ensemble_size(particles.shape[0])
        dtype = particles.dtype
        num_particles = particles.shape[0]
        self.rejuvenation.num_resampled(num_particles)
        return TemperedSMCState(
            particles=particles,
            forward_evals=jnp.zeros((num_particles, obs.shape[0]), dtype=dtype),
            obs=obs,
            noise_cov=noise_cov,
            step=jnp.asarray(0, dtype=jnp.int32),
            algo_time=jnp.asarray(0.0, dtype=dtype),
            log_weights=jnp.zeros(num_particles, dtype=dtype),
            # the likelihood's constant, −½ log det(2π Σ_ε), so Ẑ estimates p(y)
            log_evidence=-0.5
            * (
                obs.shape[0] * math.log(2 * math.pi) + gaussx_linalg.logdet(noise_cov)
            ).astype(dtype),
            acceptance=jnp.asarray(jnp.nan, dtype=dtype),
        )

    def update(  # ty: ignore[invalid-method-override]
        self,
        state: TemperedSMCState,
        forward_evals: Float[Array, "J N_d"],
        *,
        key: PRNGKeyArray,
        **_: Any,
    ) -> TemperedSMCState:
        """One stage: reweight, accumulate log Ẑ, resample, move."""
        key_resample, key_move = jax.random.split(key)
        num_particles = state.particles.shape[0]
        state = eqx.tree_at(lambda s: s.forward_evals, state, forward_evals)

        # --- step: Δλₙ, then reweight ---
        step = self.scheduler.get_dt(state)
        phi = misfits(forward_evals, state.obs, state.noise_cov)
        log_weights = state.log_weights + _tempered_log_weights(step, phi)
        log_evidence = (
            state.log_evidence
            + einx.logsumexp("j ->", log_weights)
            - einx.logsumexp("j ->", state.log_weights)
        )
        temperature = state.algo_time + step

        # --- proposal covariance from the reweighted cloud ---
        weights = jax.nn.softmax(log_weights)
        mean = einx.dot("j, j p -> p", weights, state.particles)
        centred = state.particles - mean
        # Σ̂_θ = ∑ⱼ Wⱼ (θⱼ − θ̄)(θⱼ − θ̄)ᵀ
        weighted = einx.multiply("j, j p -> j p", weights, centred)
        proposal_cov = einx.dot("j p, j q -> p q", weighted, centred)

        # --- resample, then move under πₙ₊₁ ---
        num_resampled = self.rejuvenation.num_resampled(num_particles)
        ancestors = self.resampler(key_resample, log_weights, num_resampled)
        resampled = state.particles[ancestors]

        def log_density(theta):
            predicted = self.forward_fn(theta)
            phi_theta = misfits(predicted[None], state.obs, state.noise_cov)[0]
            return self.log_prior(theta) - temperature * phi_theta, predicted

        particles, moved_evals, acceptance = self.rejuvenation(
            key_move, resampled, log_density, proposal_cov
        )
        return TemperedSMCState(
            particles=particles,
            forward_evals=moved_evals,
            obs=state.obs,
            noise_cov=state.noise_cov,
            step=state.step + 1,
            algo_time=temperature,
            log_weights=jnp.zeros(num_particles, dtype=log_weights.dtype),
            log_evidence=log_evidence,
            acceptance=acceptance,
        )


class TemperedSMCModel(eqx.Module, strict=True):
    """Tempered SMC's adaptive loop: stages until λ = 1.

    The number of stages depends on the data, so the loop is Python; each
    stage is one jitted call of `TemperedSMC.update`, compiled once. The
    first stage evaluates the forward map on the prior draws; later stages
    reuse the evaluations the MCMC move returns.

    Attributes:
        process: The `TemperedSMC` process.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> model = TemperedSMCModel(TemperedSMC(
        ...     log_prior=lambda theta: -0.5 * jnp.sum(theta**2),
        ...     forward_fn=lambda theta: theta,
        ...     rejuvenation=RandomWalkMH(steps=2),
        ... ))
        >>> particles = jax.random.normal(jax.random.key(0), (64, 1))
        >>> noise = lx.DiagonalLinearOperator(jnp.full(1, 0.5))
        >>> state = model.run(jax.random.key(1), particles, jnp.ones(1), noise)
        >>> float(state.algo_time)
        1.0
    """

    process: TemperedSMC

    def run(
        self,
        key: PRNGKeyArray,
        init_particles: Float[Array, "J N_p"],
        obs: Float[Array, " N_d"],
        noise_cov: lx.AbstractLinearOperator,
        *,
        max_stages: int = 200,
    ) -> TemperedSMCState:
        """Run stages from the prior draws until λ reaches 1.

        Args:
            key: A JAX PRNG key.
            init_particles: Draws from the prior p(θ).
            obs: The data y.
            noise_cov: The noise covariance Σ_ε.
            max_stages: The most stages; the run stops there with λ < 1.

        Returns:
            The final `TemperedSMCState`; ``step`` is the number of stages.

        Raises:
            RuntimeError: If a stage makes no progress (Δλ = 0 with λ < 1),
                which would otherwise repeat until ``max_stages``.
        """
        state = self.process.init(init_particles, obs, noise_cov)
        forward_evals = jax.vmap(self.process.forward_fn)(init_particles)
        for stage_key in jax.random.split(key, max_stages):
            previous = float(state.algo_time)
            state = _jitted_update(self.process, state, forward_evals, stage_key)
            forward_evals = state.forward_evals
            if reached_time_one(state.algo_time, int(state.step)):
                break
            if not float(state.algo_time) > previous:
                raise RuntimeError(
                    f"tempered SMC stalled at λ = {previous}: the scheduler "
                    "returned Δλ = 0, so no particle keeps the target ESS"
                )
        return state


@eqx.filter_jit
def _jitted_update(
    process: TemperedSMC,
    state: TemperedSMCState,
    forward_evals: Float[Array, "J N_d"],
    key: PRNGKeyArray,
) -> TemperedSMCState:
    """One stage, compiled once per process structure and shapes."""
    return process.update(state, forward_evals, key=key)
