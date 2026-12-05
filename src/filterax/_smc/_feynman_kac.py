"""Feynman–Kac models, the one input every SMC algorithm in filterax runs.

A Feynman–Kac model is an initial distribution M₀, Markov kernels
Mₜ(xₜ₋₁, ·) and potentials Ψₜ(xₜ₋₁, xₜ) ≥ 0. It defines the path
distributions

    ℚₜ(dx₀:ₜ) = (1/Lₜ) M₀(dx₀) ∏ₛ₌₁ᵗ Mₛ(xₛ₋₁, dxₛ) Ψₛ(xₛ₋₁, xₛ)

Bootstrap, guided and auxiliary particle filters are constructors of one
model rather than filter classes (decision D18); `bootstrap` is the first.
"""

from __future__ import annotations

import abc

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._smc._ssm import AbstractStateSpaceModel, has_log_prob


__all__ = ["AbstractFeynmanKac", "FeynmanKac", "bootstrap"]


class AbstractFeynmanKac(eqx.Module, strict=True):
    """The protocol of a Feynman–Kac model, one particle at a time.

    Steps are integers t = 1, …, T, and step t assimilates observation yₜ,
    row t − 1 of the observation array. The initial log-weights are
    log η₀(x₀) = ``log_lookahead(0, x₀, y₁)``, which is 0 unless the model
    is auxiliary.

    ``log_lookahead`` and ``log_transition_density`` have defaults: the
    first returns 0 and the second raises `TypeError`, so a model that
    needs neither implements only the three abstract methods.
    """

    @abc.abstractmethod
    def sample_init(self, key: PRNGKeyArray) -> Float[Array, " N_x"]:
        """Draw x₀ ~ M₀."""

    @abc.abstractmethod
    def kernel(
        self,
        key: PRNGKeyArray,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
    ) -> Float[Array, " N_x"]:
        """Draw xₜ ~ Mₜ(xₜ₋₁ = ``previous``, ·); ``obs`` is yₜ."""

    @abc.abstractmethod
    def log_potential(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log Ψₜ(xₜ₋₁, xₜ); ``obs`` is yₜ and ``mask`` its observed entries."""

    def log_lookahead(
        self,
        t: int | Float[Array, ""],
        state: Float[Array, " N_x"],
        obs_next: Float[Array, " N_y"],
    ) -> Float[Array, ""]:
        """log ηₜ(xₜ) = log p̂(yₜ₊₁ | xₜ), 0 unless the model is auxiliary.

        A filter removes it from the weights it reports, so the weights it
        returns are filtering weights for every model.
        """
        del t, obs_next
        return jnp.zeros((), dtype=state.dtype)

    def log_transition_density(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
    ) -> Float[Array, ""]:
        """log p(xₜ | xₜ₋₁) of the target model, not of a proposal.

        Backward smoothing needs it. The default raises `TypeError`.
        """
        del t, previous, current
        raise TypeError(
            f"{type(self).__name__} does not define log_transition_density, "
            "which backward smoothing needs"
        )


class FeynmanKac(AbstractFeynmanKac, strict=True):
    """The Feynman–Kac model of a state-space model, as `bootstrap` builds it.

        Mₜ = p(xₜ | xₜ₋₁),   log Ψₜ = log p(yₜ | xₜ)

    Then ℚₜ is the smoothing distribution p(x₀:ₜ | y₁:ₜ) and L_T = p(y₁:T),
    the evidence. Step t runs the transition from time t − 1 to t.

    `bootstrap` shows one built and run.

    Attributes:
        ssm: The state-space model.
    """

    ssm: AbstractStateSpaceModel

    def sample_init(self, key: PRNGKeyArray) -> Float[Array, " N_x"]:
        """x₀ ~ p(x₀)."""
        return self.ssm.init.sample(key)

    def kernel(
        self,
        key: PRNGKeyArray,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
    ) -> Float[Array, " N_x"]:
        """xₜ ~ p(xₜ | xₜ₋₁); the observation is not used."""
        del obs
        t0, t1 = _step_times(t, previous)
        return self.ssm.transition.sample(key, previous, t0, t1)

    def log_potential(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log Ψₜ = log p(yₜ | xₜ)."""
        del t, previous
        return self.ssm.obs.log_prob(obs, current, mask=mask)

    def log_transition_density(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
    ) -> Float[Array, ""]:
        """log p(xₜ | xₜ₋₁) from the state-space model's transition.

        Raises:
            TypeError: If the transition does not define ``log_prob``.
        """
        transition = self.ssm.transition
        if not has_log_prob(transition):
            raise TypeError(
                f"log_transition_density needs {type(transition).__name__}.log_prob,"
                " the transition log-density, which it does not define"
            )
        t0, t1 = _step_times(t, previous)
        return transition.log_prob(current, previous, t0, t1)


def bootstrap(ssm: AbstractStateSpaceModel) -> FeynmanKac:
    """The bootstrap model: propose from the transition, weight by the likelihood.

        Mₜ = p(xₜ | xₜ₋₁),   log Ψₜ = log p(yₜ | xₜ)

    The particle filter on it is that of Gordon, Salmond and Smith (1993).

    Args:
        ssm: The state-space model.

    Returns:
        Its bootstrap `FeynmanKac` model.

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
        >>> model = smc.bootstrap(ssm)
        >>> x0 = model.sample_init(jax.random.key(0))
        >>> x1 = model.kernel(jax.random.key(1), 1, x0, jnp.zeros(1))
        >>> model.log_potential(1, x0, x1, jnp.zeros(1)).shape
        ()
    """
    return FeynmanKac(ssm)


def _step_times(
    t: int | Float[Array, ""], state: Float[Array, " N_x"]
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """(t − 1, t) in the state's dtype, the times a transition runs between."""
    t1 = jnp.asarray(t, dtype=state.dtype)
    return t1 - 1, t1
