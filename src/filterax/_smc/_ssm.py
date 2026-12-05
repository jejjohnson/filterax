"""State-space models: initial distributions, stochastic transitions and likelihoods.

A state-space model is the triple x₀ ~ p(x₀), xₜ ~ p(xₜ | xₜ₋₁) and
yₜ ~ p(yₜ | xₜ). Its protocols sit beside `AbstractDynamics` and
`AbstractNoise` rather than replacing them (decision D20): the adapters
`AdditiveNoiseTransition` and `GaussianObs` wrap a model that already runs
in the ensemble Kalman filters. Every method acts on one particle; the
algorithms map them over a cloud with `eqx.filter_vmap`.
"""

from __future__ import annotations

import abc
import math
from collections.abc import Callable

import einx
import equinox as eqx
import gaussx_infer
import jax.numpy as jnp
import jax.scipy.stats as jstats
import lineax as lx
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._protocols import AbstractDynamics, AbstractNoise, AbstractObsOperator


__all__ = [
    "AbstractInitialDistribution",
    "AbstractObsLikelihood",
    "AbstractStateSpaceModel",
    "AbstractTransition",
    "AdditiveNoiseTransition",
    "GaussianInit",
    "GaussianObs",
    "StateSpaceModel",
    "StudentTObs",
]


class AbstractInitialDistribution(eqx.Module, strict=True):
    """The initial distribution p(x₀) of a state-space model."""

    @abc.abstractmethod
    def sample(self, key: PRNGKeyArray) -> Float[Array, " N_x"]:
        """Draw one initial state x₀ ~ p(x₀)."""

    @abc.abstractmethod
    def log_prob(self, state: Float[Array, " N_x"]) -> Float[Array, ""]:
        """The log-density log p(x₀)."""


class AbstractTransition(eqx.Module, strict=True):
    """A stochastic transition p(xₜ | xₜ₋₁) from time t0 to t1, one particle.

    ``sample`` is required. ``log_prob`` is optional, since a bootstrap
    filter never evaluates it; the default raises `NotImplementedError`,
    and the constructors and algorithms that need it (guided and auxiliary
    models, backward smoothing) check for it with `has_log_prob`.
    """

    @abc.abstractmethod
    def sample(
        self,
        key: PRNGKeyArray,
        state: Float[Array, " N_x"],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
    ) -> Float[Array, " N_x"]:
        """Draw xₜ ~ p(xₜ | xₜ₋₁ = ``state``)."""

    def log_prob(
        self,
        next_state: Float[Array, " N_x"],
        state: Float[Array, " N_x"],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
    ) -> Float[Array, ""]:
        """The log-density log p(xₜ = ``next_state`` | xₜ₋₁ = ``state``)."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define log_prob, the transition "
            "log-density"
        )


def has_log_prob(transition: AbstractTransition) -> bool:
    """Whether a transition overrides `AbstractTransition.log_prob`."""
    return type(transition).log_prob is not AbstractTransition.log_prob


class AbstractObsLikelihood(eqx.Module, strict=True):
    """The observation likelihood p(yₜ | xₜ), one particle.

    Masked entries (``mask`` False) contribute nothing: the result is the
    log-density of the observed sub-vector, and 0 when nothing is observed.
    """

    @abc.abstractmethod
    def log_prob(
        self,
        obs: Float[Array, " N_y"],
        state: Float[Array, " N_x"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """The log-likelihood log p(yₜ = ``obs`` | xₜ = ``state``)."""


class AbstractStateSpaceModel(eqx.Module, strict=True):
    """A state-space model: an initial distribution, a transition, a likelihood.

    x₀ ~ p(x₀),   xₜ ~ p(xₜ | xₜ₋₁),   yₜ ~ p(yₜ | xₜ)
    """

    init: eqx.AbstractVar[AbstractInitialDistribution]
    transition: eqx.AbstractVar[AbstractTransition]
    obs: eqx.AbstractVar[AbstractObsLikelihood]


class StateSpaceModel(AbstractStateSpaceModel, strict=True):
    """A state-space model built from its three parts.

    `filterax.smc.bootstrap` shows one built and run.

    Attributes:
        init: The initial distribution p(x₀).
        transition: The transition p(xₜ | xₜ₋₁).
        obs: The observation likelihood p(yₜ | xₜ).
    """

    init: AbstractInitialDistribution
    transition: AbstractTransition
    obs: AbstractObsLikelihood


class GaussianInit(AbstractInitialDistribution, strict=True):
    """A Gaussian initial distribution, x₀ ~ 𝒩(μₓ, Σₓ).

    Attributes:
        mean: The mean μₓ.
        cov: The covariance Σₓ as a linear operator.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> init = GaussianInit(jnp.zeros(3), lx.DiagonalLinearOperator(jnp.ones(3)))
        >>> init.sample(jax.random.key(0)).shape
        (3,)
        >>> # log 𝒩(0; 0, I₃) = −(3/2) log 2π
        >>> bool(jnp.allclose(init.log_prob(jnp.zeros(3)), -1.5 * jnp.log(2 * jnp.pi)))
        True
    """

    mean: Float[Array, " N_x"]
    cov: lx.AbstractLinearOperator

    def sample(self, key: PRNGKeyArray) -> Float[Array, " N_x"]:
        """Draw x₀ = μₓ + L z, L Lᵀ = Σₓ, z ~ 𝒩(0, I)."""
        return gaussx_infer.sample_mvn(self.mean, self.cov, key=key, num_samples=1)[0]

    def log_prob(self, state: Float[Array, " N_x"]) -> Float[Array, ""]:
        """log 𝒩(x₀; μₓ, Σₓ)."""
        return gaussx_infer.gaussian_log_prob(self.mean, self.cov, state)


class AdditiveNoiseTransition(AbstractTransition, strict=True):
    """A deterministic model plus additive noise, xₜ = f(xₜ₋₁) + ηₜ.

    Wraps the `AbstractDynamics` and `AbstractNoise` an ensemble Kalman
    filter already uses. With ηₜ ~ 𝒩(0, Σ_η) and r = xₜ − f(xₜ₋₁),

        log p(xₜ | xₜ₋₁) = −½ rᵀ Σ_η⁻¹ r − ½ log det(2π Σ_η)

    computed by `gaussx_infer.gaussian_log_prob` on ``noise.covariance()``, which
    assumes the noise is Gaussian, as every `AbstractNoise` in the stack is.

    Attributes:
        dynamics: The deterministic model f.
        noise: The model noise ηₜ.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import filterax as flx
        >>> class Halve(flx.AbstractDynamics):
        ...     def __call__(self, state, t0, t1):
        ...         return 0.5 * state
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(2))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 2))
        >>> transition = AdditiveNoiseTransition(Halve(), UnitNoise())
        >>> transition.sample(jax.random.key(0), jnp.ones(2), 0.0, 1.0).shape
        (2,)
        >>> # the mean f(x) = x/2 has the largest density
        >>> logp = transition.log_prob(jnp.full(2, 0.5), jnp.ones(2), 0.0, 1.0)
        >>> bool(jnp.allclose(logp, -jnp.log(2 * jnp.pi)))
        True
    """

    dynamics: AbstractDynamics
    noise: AbstractNoise

    def sample(
        self,
        key: PRNGKeyArray,
        state: Float[Array, " N_x"],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
    ) -> Float[Array, " N_x"]:
        """Draw xₜ = f(xₜ₋₁) + ηₜ."""
        forecast = self.dynamics(state, t0, t1)
        return forecast + self.noise.sample(key, ())

    def log_prob(
        self,
        next_state: Float[Array, " N_x"],
        state: Float[Array, " N_x"],
        t0: Float[Array, ""],
        t1: Float[Array, ""],
    ) -> Float[Array, ""]:
        """log 𝒩(xₜ; f(xₜ₋₁), Σ_η)."""
        forecast = self.dynamics(state, t0, t1)
        return gaussx_infer.gaussian_log_prob(
            forecast, self.noise.covariance(), next_state
        )


class GaussianObs(AbstractObsLikelihood, strict=True):
    """A Gaussian likelihood, log p(y | x) = log 𝒩(y; h(x), Σ_ε).

    Masked entries are made inert, as `KalmanSmoother` does: their residual
    is set to 0 and their rows and columns of Σ_ε to those of the identity,
    and the ½ log 2π each then contributes is added back, so the result is
    the log-density of the observed sub-vector exactly.

    Attributes:
        obs_op: The observation map h, an `AbstractObsOperator` or any
            callable from a state to an observation vector.
        noise: The observation-noise covariance Σ_ε.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> obs = GaussianObs(lambda x: x, lx.DiagonalLinearOperator(jnp.ones(2)))
        >>> bool(jnp.allclose(
        ...     obs.log_prob(jnp.zeros(2), jnp.zeros(2)), -jnp.log(2 * jnp.pi)
        ... ))
        True
        >>> # nothing observed: log p = 0
        >>> float(obs.log_prob(jnp.ones(2), jnp.zeros(2), mask=jnp.zeros(2, bool)))
        0.0
    """

    obs_op: AbstractObsOperator | Callable[[Float[Array, " N_x"]], Float[Array, " N_y"]]
    noise: lx.AbstractLinearOperator

    def log_prob(
        self,
        obs: Float[Array, " N_y"],
        state: Float[Array, " N_x"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log 𝒩(y_o; h(x)_o, Σ_ε,oo) over the observed entries o."""
        predicted = self.obs_op(state)
        if mask is None:
            return gaussx_infer.gaussian_log_prob(predicted, self.noise, obs)
        # --- make the masked entries inert ---
        residual = jnp.where(mask, obs - predicted, 0.0)
        if isinstance(self.noise, lx.DiagonalLinearOperator):
            variance = jnp.where(mask, self.noise.diagonal, 1.0)
            noise = lx.DiagonalLinearOperator(variance)
        else:
            pair = einx.logical_and("row, col -> row col", mask, mask)
            identity = jnp.eye(mask.shape[0], dtype=residual.dtype)
            matrix = jnp.where(pair, self.noise.as_matrix(), identity)
            noise = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        log_density = gaussx_infer.gaussian_log_prob(
            jnp.zeros_like(residual), noise, residual
        )
        # each inert entry added log 𝒩(0; 0, 1) = −½ log 2π; remove it
        masked_count = einx.sum("obs ->", (~mask).astype(residual.dtype))
        return log_density + 0.5 * math.log(2 * math.pi) * masked_count


class StudentTObs(AbstractObsLikelihood, strict=True):
    """Independent Student-t errors, y = h(x) + σ ⊙ ε, εᵢ ~ t_ν.

        log p(y | x) = ∑ᵢ [log t_ν((yᵢ − h(x)ᵢ)/σᵢ) − log σᵢ]

    over the observed entries. Heavy tails make a particle filter robust to
    outliers; as ν → ∞ it tends to `GaussianObs` with Σ_ε = diag(σ²).

    Attributes:
        obs_op: The observation map h.
        scale: The scale σ, per entry or one for all.
        df: The degrees of freedom ν > 0.

    Examples:
        >>> import jax.numpy as jnp
        >>> obs = StudentTObs(lambda x: x, jnp.ones(2), 4.0)
        >>> obs.log_prob(jnp.zeros(2), jnp.zeros(2)).shape
        ()
    """

    obs_op: AbstractObsOperator | Callable[[Float[Array, " N_x"]], Float[Array, " N_y"]]
    scale: Float[Array, "*N_y"]
    df: float | Float[Array, ""]

    def log_prob(
        self,
        obs: Float[Array, " N_y"],
        state: Float[Array, " N_x"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """∑ᵢ log t_ν((yᵢ − h(x)ᵢ)/σᵢ) − log σᵢ over the observed entries."""
        scale = jnp.broadcast_to(self.scale, obs.shape)
        residual = obs - self.obs_op(state)
        if mask is not None:
            # a masked entry may hold NaN; replace it before the density, or
            # its NaN reaches the gradient through t.logpdf
            residual = jnp.where(mask, residual, 0.0)
        standardised = residual / scale
        per_entry = jstats.t.logpdf(standardised, self.df) - jnp.log(scale)
        if mask is not None:
            per_entry = jnp.where(mask, per_entry, 0.0)
        return einx.sum("obs ->", per_entry)
