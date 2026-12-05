"""Proposals: where a guided or auxiliary particle filter moves its particles.

A proposal qₜ(xₜ | xₜ₋₁, yₜ) moves each particle towards the observation
before it is weighted, so the weights degenerate more slowly than a
bootstrap filter's. `KalmanProposal` is one moment-matched Kalman update
per particle (gaussx); `EnKFProposal` is the stochastic EnKF analysis of the
whole cloud with its gain held fixed, the weighted EnKF.
"""

from __future__ import annotations

import abc

import einx
import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from filterax._primitives._gain import kalman_gain
from filterax._smc._ssm import (
    AbstractStateSpaceModel,
    AdditiveNoiseTransition,
    GaussianObs,
)


__all__ = ["AbstractProposal", "EnKFProposal", "KalmanProposal"]


class AbstractProposal(eqx.Module, strict=True):
    """A proposal qₜ(xₜ | xₜ₋₁, yₜ) for one particle.

    ``sample`` and ``log_prob`` define it. ``log_predictive`` is the
    look-ahead log p̂(yₜ₊₁ | xₜ) that an auxiliary model needs; its default
    raises `NotImplementedError`. A proposal that needs the whole cloud
    overrides ``move_cloud`` instead and raises from ``sample``.
    """

    def check(self, ssm: AbstractStateSpaceModel) -> None:
        """Raise `TypeError` if ``ssm`` lacks what the proposal needs."""

    @abc.abstractmethod
    def sample(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, " N_x"]:
        """Draw xₜ ~ qₜ(· | xₜ₋₁ = ``previous``, yₜ = ``obs``)."""

    @abc.abstractmethod
    def log_prob(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log qₜ(xₜ = ``current`` | xₜ₋₁ = ``previous``, yₜ = ``obs``)."""

    def sample_and_log_prob(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> tuple[Float[Array, " N_x"], Float[Array, ""]]:
        """Draw xₜ ~ qₜ and return it with log qₜ(xₜ | xₜ₋₁, yₜ)."""
        current = self.sample(key, ssm, t, previous, obs, mask=mask)
        return current, self.log_prob(ssm, t, previous, current, obs, mask=mask)

    def log_predictive(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        state: Float[Array, " N_x"],
        obs_next: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log p̂(yₜ₊₁ | xₜ), the look-ahead of an auxiliary model."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define log_predictive, the "
            "look-ahead an auxiliary model needs"
        )

    def move_cloud(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, "N_e N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> tuple[Float[Array, "N_e N_x"], Float[Array, " N_e"]] | None:
        """(xₜ, log qₜ) for the whole cloud, or None to move one at a time."""
        del key, ssm, t, previous, obs, mask
        return None


def has_log_predictive(proposal: AbstractProposal) -> bool:
    """Whether a proposal overrides `AbstractProposal.log_predictive`."""
    return type(proposal).log_predictive is not AbstractProposal.log_predictive


class KalmanProposal(AbstractProposal, strict=True):
    """One moment-matched Kalman update per particle, qₜ = 𝒩(mₜ, Pₜ).

    The predicted belief 𝒩(f(xₜ₋₁), Σ_η) is updated by yₜ through h with
    `gaussx_infer.nonlinear_kalman_update`, which returns mₜ, Pₜ and the
    predictive log p̂(yₜ | xₜ₋₁). For a linear h = H x it is the locally
    optimal proposal,

        Pₜ = (Σ_η⁻¹ + Hᵀ Σ_ε⁻¹ H)⁻¹,   mₜ = Pₜ (Σ_η⁻¹ f(xₜ₋₁) + Hᵀ Σ_ε⁻¹ yₜ)

    with any integrator. A non-Gaussian likelihood is allowed: the proposal
    uses its observation map with the Gaussian surrogate ``obs_noise``, and
    the weight log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log qₜ corrects for the
    surrogate exactly.

    Attributes:
        integrator: The gaussx moment-matching rule for h; by default the
            unscented rule with α = 1, which gaussx recommends for this update.
        obs_noise: The surrogate Σ_ε; None takes the `GaussianObs` noise.

    Examples:
        >>> import gaussx_infer
        >>> integrator = gaussx_infer.UnscentedIntegrator(alpha=1.0)
        >>> proposal = KalmanProposal(integrator=integrator)
        >>> proposal.obs_noise is None
        True
    """

    integrator: gaussx_infer.AbstractIntegrator = eqx.field(
        default_factory=lambda: gaussx_infer.UnscentedIntegrator(alpha=1.0)
    )
    obs_noise: lx.AbstractLinearOperator | None = None

    def check(self, ssm: AbstractStateSpaceModel) -> None:
        """The transition is additive Gaussian and Σ_ε is known."""
        _check_additive(ssm, type(self).__name__)
        _check_obs_noise(ssm, self.obs_noise, type(self).__name__)

    def _moments(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        mask: Bool[Array, " N_y"] | None,
    ) -> tuple[Float[Array, " N_x"], Float[Array, "N_x N_x"], Float[Array, ""]]:
        """(mₜ, Pₜ, log p̂(yₜ | xₜ₋₁)) by one Kalman update of 𝒩(f(xₜ₋₁), Σ_η)."""
        transition = ssm.transition
        assert isinstance(transition, AdditiveNoiseTransition)
        t1 = jnp.asarray(t, dtype=previous.dtype)
        forecast = transition.dynamics(previous, t1 - 1, t1)
        model_cov = transition.noise.covariance().as_matrix()
        obs_noise = _obs_noise(ssm, self.obs_noise).as_matrix()
        if mask is not None:
            # a masked entry may hold NaN; gaussx makes it inert, but its value
            # must still be finite
            obs = jnp.where(mask, obs, 0.0)
        return gaussx_infer.nonlinear_kalman_update(
            ssm.obs.obs_op,  # ty: ignore[unresolved-attribute]
            forecast,
            model_cov,
            obs,
            obs_noise,
            integrator=self.integrator,
            mask=mask,
        )

    def sample(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, " N_x"]:
        """xₜ = mₜ + L z, L Lᵀ = Pₜ, z ~ 𝒩(0, I)."""
        mean, cov, _ = self._moments(ssm, t, previous, obs, mask)
        return gaussx_infer.sample_mvn(mean, _psd(cov), key=key, num_samples=1)[0]

    def log_prob(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log 𝒩(xₜ; mₜ, Pₜ)."""
        mean, cov, _ = self._moments(ssm, t, previous, obs, mask)
        return gaussx_infer.gaussian_log_prob(mean, _psd(cov), current)

    def log_predictive(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        state: Float[Array, " N_x"],
        obs_next: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """log p̂(yₜ₊₁ | xₜ) = log 𝒩(yₜ₊₁; E[h(xₜ₊₁)], Σ_h + Σ_ε)."""
        _, _, log_predictive = self._moments(ssm, t + 1, state, obs_next, mask)
        return log_predictive


class EnKFProposal(AbstractProposal, strict=True):
    """The stochastic EnKF analysis of the cloud as a proposal: the weighted EnKF.

    The forecast cloud x̃⁽ᵉ⁾ = f(xₜ₋₁⁽ᵉ⁾) + η⁽ᵉ⁾ gives the ensemble gain
    K = Σ̂_xy Σ̂_y⁻¹ (`filterax.kalman_gain`). With K held fixed and h
    linearised at f(xₜ₋₁⁽ᵉ⁾), H⁽ᵉ⁾ = ∂h/∂x, the stochastic EnKF update of
    particle e is Gaussian,

        qₜ⁽ᵉ⁾ = 𝒩(f(xₜ₋₁⁽ᵉ⁾) + K (yₜ − h(f(xₜ₋₁⁽ᵉ⁾))), Cₜ⁽ᵉ⁾)
        Cₜ⁽ᵉ⁾ = (I − K H⁽ᵉ⁾) Σ_η (I − K H⁽ᵉ⁾)ᵀ + K Σ_ε Kᵀ

    and each particle is drawn from it and weighted by
    p(yₜ | xₜ) p(xₜ | xₜ₋₁) / qₜ (Papadakis et al., 2010). Treating the gain
    as a constant of the step ignores that it depends on the other
    particles; that is the approximation of the weighted EnKF, and the
    weights correct only for the Gaussian qₜ⁽ᵉ⁾ given K. Masked entries of
    yₜ get zero columns of K.

    Attributes:
        obs_noise: The surrogate Σ_ε; None takes the `GaussianObs` noise.

    Examples:
        >>> EnKFProposal().obs_noise is None
        True
    """

    obs_noise: lx.AbstractLinearOperator | None = None

    def check(self, ssm: AbstractStateSpaceModel) -> None:
        """The transition is additive Gaussian and Σ_ε is known."""
        _check_additive(ssm, type(self).__name__)
        _check_obs_noise(ssm, self.obs_noise, type(self).__name__)

    def sample(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, " N_x"]:
        """Not defined for one particle: the gain needs the cloud."""
        raise TypeError("EnKFProposal needs the whole cloud; use move_cloud")

    def log_prob(
        self,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, " N_x"],
        current: Float[Array, " N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> Float[Array, ""]:
        """Not defined for one particle: the gain needs the cloud."""
        raise TypeError("EnKFProposal needs the whole cloud; use move_cloud")

    def move_cloud(
        self,
        key: PRNGKeyArray,
        ssm: AbstractStateSpaceModel,
        t: int | Float[Array, ""],
        previous: Float[Array, "N_e N_x"],
        obs: Float[Array, " N_y"],
        *,
        mask: Bool[Array, " N_y"] | None = None,
    ) -> tuple[Float[Array, "N_e N_x"], Float[Array, " N_e"]]:
        """Draw every xₜ⁽ᵉ⁾ ~ qₜ⁽ᵉ⁾ with the shared gain; return them and log qₜ."""
        transition = ssm.transition
        assert isinstance(transition, AdditiveNoiseTransition)
        obs_op = ssm.obs.obs_op  # ty: ignore[unresolved-attribute]
        obs_noise = _obs_noise(ssm, self.obs_noise)
        count = previous.shape[0]
        t1 = jnp.asarray(t, dtype=previous.dtype)
        key_forecast, key_move = jax.random.split(key)

        # --- the gain from the forecast cloud x̃ = f(xₜ₋₁) + η ---
        forecast = eqx.filter_vmap(lambda x: transition.dynamics(x, t1 - 1, t1))(
            previous
        )
        perturbed = forecast + transition.noise.sample(key_forecast, (count,))
        predicted = eqx.filter_vmap(obs_op)(perturbed)
        gain_noise = obs_noise
        if mask is not None:
            # the gain of the observed subset, Σ̂_xy[:, o] Σ̂_y[o, o]⁻¹: masked
            # entries get no cross-covariance and an inert unit variance
            predicted = jnp.where(mask, predicted, 0.0)
            both = mask[:, None] & mask[None, :]
            inert = jnp.diag(jnp.where(mask, 0.0, 1.0).astype(previous.dtype))
            gain_noise = _psd(jnp.where(both, obs_noise.as_matrix(), 0.0) + inert)
            obs = jnp.where(mask, obs, 0.0)
        gain = kalman_gain(perturbed, predicted, gain_noise)
        if mask is not None:
            gain = jnp.where(mask, gain, 0.0)
        model_cov = transition.noise.covariance().as_matrix()
        noise_cov = obs_noise.as_matrix()
        identity = jnp.eye(previous.shape[-1], dtype=previous.dtype)

        def one(key, mean_forecast):
            # m = f(x) + K (y − h(f(x))), C = (I − KH) Σ_η (I − KH)ᵀ + K Σ_ε Kᵀ
            jacobian = jax.jacfwd(obs_op)(mean_forecast)
            mean = mean_forecast + gain @ (obs - obs_op(mean_forecast))
            reduce = identity - gain @ jacobian
            cov = reduce @ model_cov @ reduce.T + gain @ noise_cov @ gain.T
            cov_operator = _psd(cov)
            current = gaussx_infer.sample_mvn(
                mean, cov_operator, key=key, num_samples=1
            )[0]
            return current, gaussx_infer.gaussian_log_prob(mean, cov_operator, current)

        keys = jax.random.split(key_move, count)
        return eqx.filter_vmap(one)(keys, forecast)


def _psd(matrix: Float[Array, "N N"]) -> lx.MatrixLinearOperator:
    """A symmetric positive semi-definite matrix as an operator, symmetrised."""
    symmetric = 0.5 * (matrix + einx.id("row col -> col row", matrix))
    return lx.MatrixLinearOperator(symmetric, lx.positive_semidefinite_tag)


def _obs_noise(
    ssm: AbstractStateSpaceModel, obs_noise: lx.AbstractLinearOperator | None
) -> lx.AbstractLinearOperator:
    """The surrogate Σ_ε, or the `GaussianObs` noise."""
    if obs_noise is not None:
        return obs_noise
    assert isinstance(ssm.obs, GaussianObs)
    return ssm.obs.noise


def _check_additive(ssm: AbstractStateSpaceModel, name: str) -> None:
    """The transition is an `AdditiveNoiseTransition`."""
    if not isinstance(ssm.transition, AdditiveNoiseTransition):
        raise TypeError(
            f"{name} needs an AdditiveNoiseTransition, got "
            f"{type(ssm.transition).__name__}"
        )


def _check_obs_noise(
    ssm: AbstractStateSpaceModel,
    obs_noise: lx.AbstractLinearOperator | None,
    name: str,
) -> None:
    """The likelihood has an observation map, and Σ_ε is given or Gaussian."""
    if not hasattr(ssm.obs, "obs_op"):
        raise TypeError(
            f"{name} needs a likelihood with an obs_op, got {type(ssm.obs).__name__}"
        )
    if obs_noise is None and not isinstance(ssm.obs, GaussianObs):
        raise TypeError(
            f"{name} needs obs_noise, a Gaussian surrogate of the "
            f"{type(ssm.obs).__name__} likelihood"
        )
