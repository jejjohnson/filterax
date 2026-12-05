"""Tests for the guided and auxiliary models and their proposals (#229).

Oracles: on the AR(1) model of the design page, `KalmanProposal` is the
closed-form locally optimal proposal, whose potential does not depend on
xₜ; the guided filter's log-evidence spread matches the prototype's; the
auxiliary filter passes the Jensen-gap test (which a missing boundary term
fails) and its filtering means match the Kalman filter's; the weighted EnKF
keeps a larger one-step ESS than the bootstrap filter in ten dimensions.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _smc_models import (
    AR1_LOG_EVIDENCE,
    AR1_OBS_STD,
    AR1_RHO,
    ar1_data,
    ar1_ssm,
    linear_gaussian_ssm,
)

import filterax.smc as smc


OBS_PRECISION = 1.0 / AR1_OBS_STD**2


@pytest.fixture(scope="module")
def observations():
    return ar1_data()


@eqx.filter_jit
def _run(key, model, observations, num_particles, **kwargs):
    return smc.particle_filter(key, model, observations, num_particles, **kwargs)


def _kalman_filtering_means(observations):
    """E[xₜ | y₁:ₜ] of the AR(1) model by a scalar Kalman filter."""

    def step(carry, y):
        mean, var = carry
        mean, var = AR1_RHO * mean, AR1_RHO**2 * var + 1.0
        gain = var / (var + AR1_OBS_STD**2)
        mean, var = mean + gain * (y - mean), (1 - gain) * var
        return (mean, var), mean

    _, means = jax.lax.scan(step, (0.0, 1.0), observations[:, 0])
    return means


class TestKalmanProposal:
    def test_is_the_closed_form_optimal_proposal(self) -> None:
        ssm = ar1_ssm()
        proposal = smc.KalmanProposal()
        previous, obs = jnp.array([0.7]), jnp.array([1.3])
        mean, cov, log_predictive = proposal._moments(ssm, 1, previous, obs, None)
        # P = (Σ_η⁻¹ + Hᵀ Σ_ε⁻¹ H)⁻¹, m = P (Σ_η⁻¹ f(x) + Hᵀ Σ_ε⁻¹ y)
        variance = 1.0 / (1.0 + OBS_PRECISION)
        expected_mean = variance * (AR1_RHO * 0.7 + OBS_PRECISION * 1.3)
        np.testing.assert_allclose(mean, [expected_mean], rtol=1e-10)
        np.testing.assert_allclose(cov, [[variance]], rtol=1e-10)
        # p(yₜ | xₜ₋₁) = 𝒩(y; ρ x, 1 + σ_y²)
        expected = jax.scipy.stats.norm.logpdf(
            1.3, AR1_RHO * 0.7, math.sqrt(1.0 + AR1_OBS_STD**2)
        )
        np.testing.assert_allclose(log_predictive, expected, rtol=1e-10)

    def test_optimal_potential_does_not_depend_on_the_new_state(self) -> None:
        model = smc.guided(ar1_ssm(), smc.KalmanProposal())
        previous, obs = jnp.array([0.7]), jnp.array([1.3])
        first = model.log_potential(1, previous, jnp.array([-2.0]), obs)
        second = model.log_potential(1, previous, jnp.array([3.0]), obs)
        np.testing.assert_allclose(first, second, rtol=1e-10)
        expected = jax.scipy.stats.norm.logpdf(
            1.3, AR1_RHO * 0.7, math.sqrt(1.0 + AR1_OBS_STD**2)
        )
        np.testing.assert_allclose(first, expected, rtol=1e-10)

    def test_draws_have_the_proposal_moments(self) -> None:
        ssm = ar1_ssm()
        proposal = smc.KalmanProposal()
        previous, obs = jnp.array([0.7]), jnp.array([1.3])
        keys = jax.random.split(jax.random.key(0), 20_000)
        draws = jax.vmap(lambda k: proposal.sample(k, ssm, 1, previous, obs))(keys)
        variance = 1.0 / (1.0 + OBS_PRECISION)
        expected_mean = variance * (AR1_RHO * 0.7 + OBS_PRECISION * 1.3)
        # 4 standard errors of the mean, √(0.2 / 20,000)
        assert abs(float(draws.mean()) - expected_mean) < 4 * math.sqrt(
            variance / 20_000
        )
        np.testing.assert_allclose(float(draws.var()), variance, rtol=0.05)


@pytest.mark.slow
def test_guided_evidence_spread_matches_the_prototype(observations) -> None:
    model = smc.guided(ar1_ssm(), smc.KalmanProposal())
    keys = jax.random.split(jax.random.key(1), 400)
    results = jax.jit(
        jax.vmap(lambda k: smc.particle_filter(k, model, observations, 1000))
    )(keys)
    error = np.asarray(results.log_evidence) - AR1_LOG_EVIDENCE
    # the prototype measured sd 0.122 over 400 seeds at 1,000 particles
    np.testing.assert_allclose(error.std(ddof=1), 0.122, rtol=0.2)
    gap = error.mean() + error.var(ddof=1) / 2
    assert abs(gap) < 3 * error.std(ddof=1) / math.sqrt(400) + 0.005


@pytest.mark.slow
def test_auxiliary_evidence_passes_the_jensen_gap_test(observations) -> None:
    model = smc.auxiliary(ar1_ssm(), smc.KalmanProposal())
    keys = jax.random.split(jax.random.key(2), 400)
    results = jax.jit(
        jax.vmap(lambda k: smc.particle_filter(k, model, observations, 1000))
    )(keys)
    error = np.asarray(results.log_evidence) - AR1_LOG_EVIDENCE
    gap = error.mean() + error.var(ddof=1) / 2
    # a missing η₀ or η_T term shifts the mean by a nat or more
    assert abs(gap) < 3 * error.std(ddof=1) / math.sqrt(400) + 0.005


@pytest.mark.slow
def test_auxiliary_filtering_means_match_the_kalman_filter(observations) -> None:
    model = smc.auxiliary(ar1_ssm(), smc.KalmanProposal())
    keys = jax.random.split(jax.random.key(3), 50)

    def filtering_means(key):
        history = smc.particle_filter(
            key, model, observations, 500, store_history=True
        ).history
        weights = jax.nn.softmax(history.log_weights[1:], axis=-1)
        return jnp.sum(weights * history.particles[1:, :, 0], axis=-1)

    estimates = np.asarray(jax.jit(jax.vmap(filtering_means))(keys))
    exact = np.asarray(_kalman_filtering_means(observations))
    stderr = estimates.std(axis=0, ddof=1) / math.sqrt(len(keys))
    # 4 standard errors at each of the 100 steps (3 would fail one step in
    # four by chance alone)
    np.testing.assert_array_less(np.abs(estimates.mean(axis=0) - exact), 4 * stderr)


def test_auxiliary_starts_from_the_look_ahead_and_reports_filtering_weights(
    observations,
) -> None:
    model = smc.auxiliary(ar1_ssm(), smc.KalmanProposal())
    result = _run(jax.random.key(4), model, observations[:10], 64, store_history=True)
    # the filtering weights at the last step carry no look-ahead (η_T ≡ 1)
    np.testing.assert_allclose(result.history.log_weights[-1], result.log_weights)
    np.testing.assert_allclose(
        result.log_evidence_increments.sum(), result.log_evidence, rtol=1e-10
    )
    assert bool(jnp.isfinite(result.log_evidence))


def test_guided_and_auxiliary_handle_masked_nan_entries(observations) -> None:
    data = observations[:8].at[3].set(jnp.nan)
    mask = jnp.ones((8, 1), bool).at[3].set(False)
    for constructor in (smc.guided, smc.auxiliary):
        model = constructor(ar1_ssm(), smc.KalmanProposal())
        result = _run(jax.random.key(5), model, data, 32, mask=mask)
        assert bool(jnp.isfinite(result.log_evidence))
        np.testing.assert_allclose(result.log_evidence_increments[3], 0.0, atol=1e-10)


@pytest.mark.slow
def test_weighted_enkf_keeps_more_ess_than_the_bootstrap() -> None:
    dim = 10
    eye = jnp.eye(dim)
    ssm = linear_gaussian_ssm(0.9 * eye, eye, eye, eye, jnp.zeros(dim), eye)
    observations = jax.random.normal(jax.random.key(6), (1, dim)) * 2.0
    keys = jax.random.split(jax.random.key(7), 8)

    def one_step_ess(model):
        run = jax.jit(
            jax.vmap(lambda k: smc.particle_filter(k, model, observations, 500).ess[0])
        )
        return float(jnp.median(run(keys)))

    bootstrap = one_step_ess(smc.bootstrap(ssm))
    enkf = one_step_ess(smc.guided(ssm, smc.EnKFProposal()))
    assert enkf > bootstrap
    assert enkf > 2 * bootstrap


class TestConstruction:
    def test_a_transition_without_log_prob_raises(self) -> None:
        class SampleOnly(smc.AbstractTransition):
            def sample(self, key, state, t0, t1):
                return state + jax.random.normal(key, state.shape)

        base = ar1_ssm()
        ssm = smc.StateSpaceModel(base.init, SampleOnly(), base.obs)
        for constructor in (smc.guided, smc.auxiliary):
            with pytest.raises(TypeError, match="log_prob"):
                constructor(ssm, smc.KalmanProposal())

    def test_a_student_t_likelihood_needs_a_surrogate(self) -> None:
        base = ar1_ssm()
        ssm = smc.StateSpaceModel(
            base.init, base.transition, smc.StudentTObs(lambda x: x, 0.5, 4.0)
        )
        with pytest.raises(TypeError, match="obs_noise"):
            smc.guided(ssm, smc.KalmanProposal())
        surrogate = lx.DiagonalLinearOperator(jnp.full(1, AR1_OBS_STD**2))
        model = smc.guided(ssm, smc.KalmanProposal(obs_noise=surrogate))
        result = _run(jax.random.key(8), model, ar1_data()[:10], 32)
        assert bool(jnp.isfinite(result.log_evidence))

    def test_auxiliary_needs_a_predictive(self) -> None:
        with pytest.raises(TypeError, match="log_predictive"):
            smc.auxiliary(ar1_ssm(), smc.EnKFProposal())

    def test_enkf_proposal_refuses_one_particle(self) -> None:
        with pytest.raises(TypeError, match="cloud"):
            smc.EnKFProposal().sample(
                jax.random.key(0), ar1_ssm(), 1, jnp.zeros(1), jnp.zeros(1)
            )

    def test_backward_density_is_the_transition_not_the_proposal(self) -> None:
        ssm = ar1_ssm()
        model = smc.guided(ssm, smc.KalmanProposal())
        previous, current = jnp.array([0.4]), jnp.array([-0.3])
        np.testing.assert_allclose(
            model.log_transition_density(2, previous, current),
            ssm.transition.log_prob(current, previous, 1.0, 2.0),
        )


def test_enkf_proposal_uses_the_gain_of_the_observed_entries() -> None:
    eye = jnp.eye(2)
    # correlated predicted observations, so the full gain differs from the subset's
    obs_matrix = jnp.array([[1.0, 0.5], [0.5, 1.0]])
    full = linear_gaussian_ssm(
        0.9 * eye, eye, obs_matrix, 0.25 * eye, jnp.zeros(2), eye
    )
    first = linear_gaussian_ssm(
        0.9 * eye, eye, obs_matrix[:1], 0.25 * jnp.eye(1), jnp.zeros(2), eye
    )
    previous = jax.random.normal(jax.random.key(9), (64, 2))
    key = jax.random.key(10)
    masked = smc.EnKFProposal().move_cloud(
        key, full, 1, previous, jnp.array([0.7, 5.0]), mask=jnp.array([True, False])
    )
    subset = smc.EnKFProposal().move_cloud(key, first, 1, previous, jnp.array([0.7]))
    np.testing.assert_allclose(masked[0], subset[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(masked[1], subset[1], rtol=1e-10, atol=1e-12)
