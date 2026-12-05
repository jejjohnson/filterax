"""Tests for `filterax.smc.particle_filter` (#228).

Oracle: the AR(1) model of the design page, whose exact log-evidence comes
from a scalar Kalman filter (−147.5667, which `KalmanSmoother` also gives).
log L̂ is biased low by half its variance (Jensen), so the mean of
log L̂ − log L over many keys must equal minus half their variance within its
standard errors. The stop-gradient score must match the exact score; the
constant-index score must not (the bias it documents).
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
    GaussianNoise,
    Linear,
    ar1_data,
    ar1_log_evidence,
    ar1_ssm,
)

import filterax as flx
import filterax.smc as smc


@pytest.fixture(scope="module")
def observations():
    return ar1_data()


@eqx.filter_jit
def _run(key, observations, num_particles, **kwargs):
    # jitted here, as a caller would; eager runs compile every operation
    return smc.particle_filter(
        key, smc.bootstrap(ar1_ssm()), observations, num_particles, **kwargs
    )


def test_the_ar1_oracle_is_the_kalman_smoother(observations) -> None:
    exact = ar1_log_evidence(AR1_RHO, observations)
    np.testing.assert_allclose(exact, AR1_LOG_EVIDENCE, atol=1e-4)
    # KalmanSmoother's prior sits at x₁: 𝒩(0, ρ² σ₀² + σ_x²)
    smoother = flx.KalmanSmoother(
        transition=AR1_RHO * jnp.eye(1),
        process_noise=jnp.eye(1),
        obs_model=jnp.eye(1),
        obs_noise=AR1_OBS_STD**2 * jnp.eye(1),
        init_mean=jnp.zeros(1),
        init_cov=(AR1_RHO**2 + 1.0) * jnp.eye(1),
    )
    result = smoother.smooth(observations, jnp.ones(observations.shape, bool))
    np.testing.assert_allclose(result.log_likelihood, exact, rtol=1e-8)


@pytest.mark.slow
def test_evidence_is_unbiased_and_has_the_jensen_gap(observations) -> None:
    keys = jax.random.split(jax.random.key(1), 400)
    results = jax.jit(jax.vmap(lambda k: _run(k, observations, 1000)))(keys)
    error = np.asarray(results.log_evidence) - AR1_LOG_EVIDENCE
    gap = error.mean() + error.var(ddof=1) / 2
    # the standard error of the mean of 400 draws; the variance estimate adds
    # less (its sd is var·√(2/400) / 2 ≈ 0.01 here)
    stderr = error.std(ddof=1) / math.sqrt(400)
    assert abs(gap) < 3 * stderr + 0.02
    # spread within 20 % of the prototype's 0.505 (400 seeds, float64)
    np.testing.assert_allclose(error.std(ddof=1), 0.505, rtol=0.2)
    # the prototype resampled at 69 of 100 steps
    assert 55 < float(results.resampled.sum(axis=1).mean()) < 85


@pytest.mark.slow
def test_stop_gradient_score_is_unbiased_and_constant_indices_is_not(
    observations,
) -> None:
    exact = float(jax.grad(lambda rho: ar1_log_evidence(rho, observations))(AR1_RHO))
    np.testing.assert_allclose(exact, 48.73, atol=0.01)
    keys = jax.random.split(jax.random.key(7), 400)

    def score(policy):
        def one(key):
            return jax.grad(
                lambda rho: (
                    smc.particle_filter(
                        key,
                        smc.bootstrap(ar1_ssm(rho)),
                        observations,
                        500,
                        gradients=policy,
                    ).log_evidence
                )
            )(AR1_RHO)

        values = np.asarray(jax.jit(jax.vmap(one))(keys))
        return values.mean(), values.std(ddof=1) / math.sqrt(len(values))

    mean, stderr = score(smc.StopGradient())
    assert abs(mean - exact) < 3 * stderr
    mean, stderr = score(smc.ConstantIndices())
    # the prototype measured +266.6 ± 1.6: far outside 3 standard errors
    assert abs(mean - exact) > 3 * stderr
    assert mean > 150


def test_always_resample_equals_a_threshold_above_one(observations) -> None:
    key = jax.random.key(3)
    always = _run(key, observations[:20], 50, trigger=smc.AlwaysResample())
    above = _run(key, observations[:20], 50, trigger=smc.ESSTrigger(1.01))
    assert bool(always.resampled.all())
    np.testing.assert_array_equal(always.ancestors, above.ancestors)
    np.testing.assert_allclose(always.log_evidence, above.log_evidence)


def test_a_fully_masked_step_only_propagates(observations) -> None:
    mask = jnp.ones((10, 1), bool).at[4].set(False)
    result = _run(
        jax.random.key(2),
        observations[:10],
        64,
        mask=mask,
        trigger=smc.ESSTrigger(1e-9),
        store_history=True,
    )
    np.testing.assert_allclose(result.log_evidence_increments[4], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        result.history.log_weights[5], result.history.log_weights[4]
    )


def test_a_collapsed_cloud_gives_minus_infinity_not_nan(observations) -> None:
    class HardConstraint(smc.AbstractObsLikelihood):
        # zero likelihood for every state once an observation exceeds 100
        def log_prob(self, obs, state, *, mask=None):
            return jnp.where(obs[0] > 100.0, -jnp.inf, -0.5 * (obs[0] - state[0]) ** 2)

    base = ar1_ssm()
    model = smc.bootstrap(
        smc.StateSpaceModel(base.init, base.transition, HardConstraint())
    )
    data = observations[:10].at[4].set(1000.0)
    result = eqx.filter_jit(smc.particle_filter)(
        jax.random.key(0), model, data, 32, store_history=True
    )
    assert bool(jnp.isneginf(result.log_evidence))
    increments = result.log_evidence_increments
    assert not bool(jnp.isnan(increments).any())
    assert bool(jnp.isneginf(increments[4]))
    np.testing.assert_array_equal(increments[5:], 0.0)
    assert bool(jnp.isneginf(increments.sum()))
    assert not bool(jnp.isnan(result.ess).any())


def test_increments_sum_to_the_evidence(observations) -> None:
    result = _run(jax.random.key(4), observations[:30], 128)
    np.testing.assert_allclose(
        result.log_evidence_increments.sum(), result.log_evidence, rtol=1e-10
    )


def test_jit_vmap_equals_a_loop_of_single_runs(observations) -> None:
    keys = jax.random.split(jax.random.key(5), 8)
    data = observations[:15]
    batched = jax.jit(
        jax.vmap(lambda k: smc.particle_filter(k, smc.bootstrap(ar1_ssm()), data, 32))
    )(keys)
    for index, key in enumerate(keys):
        single = _run(key, data, 32)
        np.testing.assert_allclose(
            batched.log_evidence[index], single.log_evidence, rtol=1e-10
        )
        np.testing.assert_array_equal(batched.ancestors[index], single.ancestors)


def test_float32_inputs_give_float32_outputs(observations) -> None:
    one = jnp.ones((1, 1), dtype=jnp.float32)
    ssm = smc.StateSpaceModel(
        init=smc.GaussianInit(
            jnp.zeros(1, jnp.float32),
            lx.DiagonalLinearOperator(jnp.ones(1, jnp.float32)),
        ),
        transition=smc.AdditiveNoiseTransition(
            Linear(AR1_RHO * one), GaussianNoise(one)
        ),
        obs=smc.GaussianObs(
            lambda x: x,
            lx.DiagonalLinearOperator(jnp.full(1, AR1_OBS_STD**2, jnp.float32)),
        ),
    )
    result = eqx.filter_jit(smc.particle_filter)(
        jax.random.key(0), smc.bootstrap(ssm), observations.astype(jnp.float32), 256
    )
    assert result.log_evidence.dtype == jnp.float32
    assert result.particles.dtype == jnp.float32
    assert bool(jnp.isfinite(result.log_evidence))
    # within 4 nats of the exact value at 256 particles
    assert abs(float(result.log_evidence) - AR1_LOG_EVIDENCE) < 4


def test_history_has_one_row_per_step_and_the_initial_cloud(observations) -> None:
    result = _run(jax.random.key(6), observations[:12], 40, store_history=True)
    history = result.history
    assert history.particles.shape == (13, 40, 1)
    assert history.log_weights.shape == (13, 40)
    np.testing.assert_array_equal(history.ancestors[0], np.arange(40))
    np.testing.assert_array_equal(history.ancestors[1:], result.ancestors)
    np.testing.assert_allclose(history.particles[-1], result.particles)
    np.testing.assert_allclose(history.log_weights[-1], result.log_weights)
    assert _run(jax.random.key(6), observations[:12], 40).history is None


@pytest.mark.parametrize(
    "resampler", [smc.Systematic(), smc.Stratified(), smc.Multinomial(), smc.Residual()]
)
def test_every_resampler_runs(observations, resampler) -> None:
    result = _run(jax.random.key(8), observations[:20], 64, resampler=resampler)
    assert bool(jnp.isfinite(result.log_evidence))
    assert result.ess.shape == (20,)
    assert bool((result.ess <= 64 + 1e-9).all())


class TestValidation:
    def test_observations_must_be_a_matrix(self) -> None:
        with pytest.raises(ValueError, match="observations"):
            _run(jax.random.key(0), jnp.zeros(5), 10)

    def test_observations_need_a_step(self) -> None:
        with pytest.raises(ValueError, match="at least one step"):
            _run(jax.random.key(0), jnp.zeros((0, 1)), 10)

    def test_mask_must_match(self, observations) -> None:
        with pytest.raises(ValueError, match="mask"):
            _run(jax.random.key(0), observations[:5], 10, mask=jnp.ones((4, 1), bool))

    def test_particle_count_must_be_positive(self, observations) -> None:
        with pytest.raises(ValueError, match="num_particles"):
            _run(jax.random.key(0), observations[:5], 0)

    def test_threshold_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            smc.ESSTrigger(0.0)
