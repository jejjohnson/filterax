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

from filterax._smc._proposals import AbstractProposal, has_log_predictive
from filterax._smc._ssm import AbstractStateSpaceModel, has_log_prob


__all__ = [
    "AbstractFeynmanKac",
    "FeynmanKac",
    "GuidedFeynmanKac",
    "auxiliary",
    "bootstrap",
    "guided",
]


class AbstractFeynmanKac(eqx.Module, strict=True):
    """The protocol of a Feynman–Kac model, one particle at a time.

    Steps are integers t = 1, …, T, and step t assimilates observation yₜ,
    row t − 1 of the observation array. A filter weights the particles by

        log w₀ = log η₀(x₀)
        log wₜ = log w̄ₜ₋₁ + log_potential(t, xₜ₋₁, xₜ, yₜ) + log ηₜ(xₜ)

    with log ηₜ(xₜ) = ``log_lookahead(t, xₜ, yₜ₊₁)`` and η_T ≡ 1, so that
    log Ψₜ = ``log_potential`` + log ηₜ(xₜ). The filter adds log ηₜ because
    only it holds yₜ₊₁; an auxiliary model's ``log_potential`` therefore
    carries the − log ηₜ₋₁(xₜ₋₁) term and not the + log ηₜ(xₜ) one. For every
    other model ηₜ ≡ 1 and log Ψₜ = ``log_potential``.

    ``log_lookahead`` and ``log_transition_density`` have defaults: the
    first returns 0 and the second raises `TypeError`, so a model that
    needs neither implements only the three abstract methods. ``move_cloud``
    returns None by default; a model whose kernel needs the whole cloud (a
    weighted EnKF) overrides it, and the filter then calls it in place of
    ``kernel`` and ``log_potential``.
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
        *,
        mask: Bool[Array, " N_y"] | None = None,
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
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log ηₜ(xₜ) = log p̂(yₜ₊₁ | xₜ), 0 unless the model is auxiliary.

        ``mask`` marks the observed entries of yₜ₊₁. A filter adds it to the
        weights it carries and removes it from the weights it reports, so
        the weights it returns are filtering weights for every model.
        """
        del t, obs_next, mask
        return jnp.zeros((), dtype=state.dtype)

    def move_cloud(
        self,
        key: PRNGKeyArray,
        t: int | Float[Array, ""],
        previous: Float[Array, "N_e N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> tuple[Float[Array, "N_e N_x"], Float[Array, " N_e"]] | None:
        """Move the whole cloud at once: (xₜ, log_potential), or None.

        None, the default, means the kernel acts on one particle at a time.
        """
        del key, t, previous, obs, mask
        return None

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
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, " N_x"]:
        """xₜ ~ p(xₜ | xₜ₋₁); the observation is not used."""
        del obs, mask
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


class GuidedFeynmanKac(AbstractFeynmanKac, strict=True):
    """The guided or auxiliary model of a state-space model and a proposal.

    Guided (Mₜ = qₜ):

        log Ψₜ = log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log qₜ(xₜ | xₜ₋₁, yₜ)

    Auxiliary: the same, plus log ηₜ(xₜ) − log ηₜ₋₁(xₜ₋₁) for t ≥ 1 and
    log η₀(x₀) in the initial weight, with ηₜ(xₜ) = p̂(yₜ₊₁ | xₜ) from the
    proposal and η_T ≡ 1. Over a path the ratios telescope, so L_T is still
    p(y₁:T). As `AbstractFeynmanKac` says, ``log_potential`` holds the
    − log ηₜ₋₁ term and the filter adds + log ηₜ through ``log_lookahead``.

    `guided` and `auxiliary` build it and check the state-space model.

    Attributes:
        ssm: The state-space model; its transition must define ``log_prob``.
        proposal: The proposal qₜ.
        is_auxiliary: Whether the look-ahead ηₜ is used.
    """

    ssm: AbstractStateSpaceModel
    proposal: AbstractProposal
    is_auxiliary: bool = eqx.field(static=True, default=False)

    def sample_init(self, key: PRNGKeyArray) -> Float[Array, " N_x"]:
        """x₀ ~ p(x₀)."""
        return self.ssm.init.sample(key)

    def kernel(
        self,
        key: PRNGKeyArray,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, " N_x"]:
        """xₜ ~ qₜ(· | xₜ₋₁, yₜ)."""
        return self.proposal.sample(key, self.ssm, t, previous, obs, mask=mask)

    def log_potential(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log qₜ, minus log ηₜ₋₁ if auxiliary."""
        log_proposal = self.proposal.log_prob(
            self.ssm, t, previous, current, obs, mask=mask
        )
        return self._log_target(t, previous, current, obs, mask) - log_proposal

    def _log_target(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        mask: Bool[Array, " N_y"] | None,
    ) -> Float[Array, ""]:
        """log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log ηₜ₋₁(xₜ₋₁)."""
        t0, t1 = _step_times(t, previous)
        log_likelihood = self.ssm.obs.log_prob(obs, current, mask=mask)
        log_transition = self.ssm.transition.log_prob(current, previous, t0, t1)
        log_target = log_likelihood + log_transition
        if self.is_auxiliary:
            # ηₜ₋₁(xₜ₋₁) = p̂(yₜ | xₜ₋₁), the look-ahead the filter added a step ago
            log_target = log_target - self.log_lookahead(
                t1 - 1, previous, obs, mask=mask
            )
        return log_target

    def log_lookahead(
        self,
        t: int | Float[Array, ""],
        state: Float[Array, " N_x"],
        obs_next: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log ηₜ(xₜ) = log p̂(yₜ₊₁ | xₜ) if auxiliary, else 0."""
        if not self.is_auxiliary:
            return jnp.zeros((), dtype=state.dtype)
        return self.proposal.log_predictive(self.ssm, t, state, obs_next, mask=mask)

    def move_cloud(
        self,
        key: PRNGKeyArray,
        t: int | Float[Array, ""],
        previous: Float[Array, "N_e N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> tuple[Float[Array, "N_e N_x"], Float[Array, " N_e"]] | None:
        """The proposal's cloud move with its potentials, or None."""
        moved = self.proposal.move_cloud(key, self.ssm, t, previous, obs, mask=mask)
        if moved is None:
            return None
        current, log_proposal = moved
        log_target = eqx.filter_vmap(
            lambda prev, cur: self._log_target(t, prev, cur, obs, mask)
        )(previous, current)
        return current, log_target - log_proposal

    def log_transition_density(
        self,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
    ) -> Float[Array, ""]:
        """log p(xₜ | xₜ₋₁) of the state-space model, not of the proposal."""
        t0, t1 = _step_times(t, previous)
        return self.ssm.transition.log_prob(current, previous, t0, t1)


def guided(
    ssm: AbstractStateSpaceModel, proposal: AbstractProposal
) -> GuidedFeynmanKac:
    """The guided model: propose from qₜ, weight by target over proposal.

        Mₜ = qₜ(xₜ | xₜ₋₁, yₜ)
        log Ψₜ = log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log qₜ(xₜ | xₜ₋₁, yₜ)

    Args:
        ssm: The state-space model; its transition must define ``log_prob``.
        proposal: The proposal, such as `KalmanProposal` or `EnKFProposal`.

    Returns:
        A `GuidedFeynmanKac`.

    Raises:
        TypeError: If the transition has no ``log_prob`` or the proposal
            cannot run on ``ssm``.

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
        >>> model = smc.guided(ssm, smc.KalmanProposal())
        >>> observations = jnp.zeros((5, 1))
        >>> result = smc.particle_filter(jax.random.key(0), model, observations, 50)
        >>> result.log_evidence.shape
        ()
    """
    _check_guided(ssm, proposal, "guided")
    return GuidedFeynmanKac(ssm, proposal, is_auxiliary=False)


def auxiliary(
    ssm: AbstractStateSpaceModel, proposal: AbstractProposal
) -> GuidedFeynmanKac:
    """The auxiliary model: the guided model tilted by the look-ahead ηₜ.

        log Ψₜ = guided log Ψₜ + log ηₜ(xₜ) − log ηₜ₋₁(xₜ₋₁),   t ≥ 1
        log Ψ₀ = log η₀(x₀),   ηₜ(xₜ) = p̂(yₜ₊₁ | xₜ),   η_T ≡ 1

    The ratios telescope over a path, so the evidence is unchanged, and the
    filter reports filtering weights with log ηₜ removed (Pitt and
    Shephard, 1999).

    Args:
        ssm: The state-space model; its transition must define ``log_prob``.
        proposal: A proposal with ``log_predictive``, such as `KalmanProposal`.

    Returns:
        A `GuidedFeynmanKac` with ``is_auxiliary=True``.

    Raises:
        TypeError: If the transition has no ``log_prob``, the proposal cannot
            run on ``ssm`` or has no ``log_predictive``.

    Examples:
        >>> import filterax.smc as smc
        >>> smc.auxiliary  # doctest: +ELLIPSIS
        <function auxiliary at ...>
    """
    _check_guided(ssm, proposal, "auxiliary")
    if not has_log_predictive(proposal):
        raise TypeError(
            f"auxiliary needs {type(proposal).__name__}.log_predictive, the "
            "look-ahead p̂(yₜ₊₁ | xₜ), which it does not define"
        )
    return GuidedFeynmanKac(ssm, proposal, is_auxiliary=True)


def _check_guided(
    ssm: AbstractStateSpaceModel, proposal: AbstractProposal, name: str
) -> None:
    """The transition has a density and the proposal can run on the model."""
    if not has_log_prob(ssm.transition):
        raise TypeError(
            f"{name} needs {type(ssm.transition).__name__}.log_prob, the "
            "transition log-density, which it does not define"
        )
    proposal.check(ssm)


def _step_times(
    t: int | Float[Array, ""], state: Float[Array, " N_x"]
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """(t − 1, t) in the state's dtype, the times a transition runs between."""
    t1 = jnp.asarray(t, dtype=state.dtype)
    return t1 - 1, t1
