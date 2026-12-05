"""Tests for the particle smoothers of `filterax.smc` (#232).

Oracle: the exact smoothed marginals of the AR(1) model from a scalar
Rauch–Tung–Striebel pass (``ar1_smoothed_marginals``, which agrees with
`KalmanSmoother` on x₁:T). The trajectories of one filter run share that
run's particle error, so the standard error of a smoothed mean is taken
across independent filter runs, not across the trajectories of one run.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.stats as jstats
import numpy as np
import pytest
from _smc_models import (
    AR1_OBS_STD,
    AR1_RHO,
    ar1_data,
    ar1_smoothed_marginals,
    ar1_ssm,
)

import filterax as flx
import filterax.smc as smc


@pytest.fixture(scope="module")
def observations():
    return ar1_data()


# one model object, so every jitted call reuses one compilation (its
# observation map is a lambda, which a new model would replace)
BOOTSTRAP = smc.bootstrap(ar1_ssm())


@pytest.fixture(scope="module")
def filtered(observations):
    return _filter(jax.random.key(0), BOOTSTRAP, observations, 64)


@eqx.filter_jit
def _filter(key, model, observations, num_particles):
    return smc.particle_filter(
        key, model, observations, num_particles, store_history=True
    )


# jitted as a caller would; eager scans compile every operation
_genealogy = jax.jit(smc.genealogy)
_fixed_lag = jax.jit(smc.fixed_lag_smooth, static_argnums=1)
_backward = eqx.filter_jit(smc.backward_sample)


class _GuidedAR1(smc.AbstractFeynmanKac):
    """The AR(1) model proposing from 𝒩(ρ x + 0.3, 1.2²), not the transition.

    log Ψₜ = log p(yₜ | xₜ) + log p(xₜ | xₜ₋₁) − log q(xₜ | xₜ₋₁), so the
    target is the AR(1) smoothing distribution, and backward sampling must
    use the transition density, not the proposal.
    """

    def sample_init(self, key):
        return jax.random.normal(key, (1,))

    def kernel(self, key, t, previous, obs, *, mask=None):
        return AR1_RHO * previous + 0.3 + 1.2 * jax.random.normal(key, (1,))

    def log_potential(self, t, previous, current, obs, *, mask=None):
        likelihood = jstats.norm.logpdf(obs[0], current[0], AR1_OBS_STD)
        transition = jstats.norm.logpdf(current[0], AR1_RHO * previous[0], 1.0)
        proposal = jstats.norm.logpdf(current[0], AR1_RHO * previous[0] + 0.3, 1.2)
        return likelihood + transition - proposal

    def log_transition_density(self, t, previous, current):
        return jstats.norm.logpdf(current[0], AR1_RHO * previous[0], 1.0)


def test_the_rts_oracle_matches_the_kalman_smoother(observations) -> None:
    means, variances = ar1_smoothed_marginals(AR1_RHO, observations)
    smoother = flx.KalmanSmoother(
        transition=AR1_RHO * jnp.eye(1),
        process_noise=jnp.eye(1),
        obs_model=jnp.eye(1),
        obs_noise=AR1_OBS_STD**2 * jnp.eye(1),
        init_mean=jnp.zeros(1),
        init_cov=(AR1_RHO**2 + 1.0) * jnp.eye(1),
    )
    result = eqx.filter_jit(smoother.smooth)(
        observations, jnp.ones(observations.shape, bool)
    )
    np.testing.assert_allclose(result.smoothed_means[:, 0], means[1:], atol=1e-10)
    np.testing.assert_allclose(result.smoothed_covs[:, 0, 0], variances[1:], rtol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("model", [BOOTSTRAP, _GuidedAR1()])
def test_backward_sampling_matches_the_rts_smoother(observations, model) -> None:
    means, variances = ar1_smoothed_marginals(AR1_RHO, observations)
    runs = 64

    @jax.jit
    @jax.vmap
    def one_run(key):
        result = smc.particle_filter(key, model, observations, 500, store_history=True)
        paths = smc.backward_sample(
            jax.random.fold_in(key, 1), model, result.history, 100
        )[..., 0]
        return paths.mean(axis=0), paths.var(axis=0)

    run_means, run_vars = one_run(jax.random.split(jax.random.key(10), runs))
    estimate = np.asarray(run_means).mean(axis=0)
    # standard error across independent filter runs, which includes the
    # particle error that all trajectories of one run share
    stderr = np.asarray(run_means).std(axis=0, ddof=1) / math.sqrt(runs)
    np.testing.assert_array_less(np.abs(estimate - np.asarray(means)), 4 * stderr)
    ratio = np.asarray(run_vars).mean(axis=0) / np.asarray(variances)
    np.testing.assert_array_less(np.abs(ratio - 1), 0.2)


def test_the_genealogy_degenerates_where_backward_sampling_does_not(filtered) -> None:
    result = filtered
    paths = _genealogy(result.history)
    backward = _backward(jax.random.key(1), BOOTSTRAP, result.history, 64)
    assert paths.shape == (64, 101, 1)
    assert backward.shape == (64, 101, 1)
    distinct_genealogy = len(np.unique(np.asarray(paths[:, 0, 0])))
    distinct_backward = len(np.unique(np.asarray(backward[:, 0, 0])))
    # repeated resampling over 100 steps leaves few ancestors of x₀
    assert distinct_genealogy < distinct_backward
    assert distinct_genealogy < 16


def test_the_genealogy_ends_at_the_final_particles(filtered) -> None:
    result = filtered
    paths = _genealogy(result.history)
    np.testing.assert_array_equal(paths[:, -1], result.particles)
    # every row of the genealogy is fixed-lag smoothing with an unbounded lag
    np.testing.assert_array_equal(
        jnp.swapaxes(paths, 0, 1)[0], _fixed_lag(result.history, 100)[0]
    )


class TestFixedLag:
    def test_lag_of_t_is_the_genealogy(self, filtered) -> None:
        result = filtered
        full = _fixed_lag(result.history, 100)
        longer = _fixed_lag(result.history, 250)
        expected = jnp.swapaxes(_genealogy(result.history), 0, 1)
        # row 0 at lag T traces the final cloud back to x₀, as the genealogy
        np.testing.assert_array_equal(full[0], expected[0])
        np.testing.assert_array_equal(longer, full)

    def test_lag_zero_is_the_filtering_cloud(self, filtered) -> None:
        result = filtered
        np.testing.assert_array_equal(
            _fixed_lag(result.history, 0), result.history.particles
        )

    def test_lag_follows_ancestors_l_steps(self, filtered) -> None:
        result = filtered
        history = result.history
        lag = 3
        smoothed = _fixed_lag(history, lag)
        t = 40
        index = np.arange(64)
        for row in range(t + lag, t, -1):
            index = np.asarray(history.ancestors[row])[index]
        np.testing.assert_array_equal(smoothed[t], history.particles[t][index])
        # the last rows use s = T
        np.testing.assert_array_equal(smoothed[-1], history.particles[-1])

    def test_negative_lag_raises(self, filtered) -> None:
        with pytest.raises(ValueError, match="lag"):
            smc.fixed_lag_smooth(filtered.history, -1)


def test_backward_sampling_without_a_transition_density_raises(observations) -> None:
    class SampleOnly(smc.AbstractTransition):
        def sample(self, key, state, t0, t1):
            return AR1_RHO * state + jax.random.normal(key, state.shape)

    base = ar1_ssm()
    model = smc.bootstrap(smc.StateSpaceModel(base.init, SampleOnly(), base.obs))
    result = _filter(jax.random.key(7), model, observations[:5], 8)
    with pytest.raises(TypeError, match="log_transition_density"):
        smc.backward_sample(jax.random.key(0), model, result.history, 4)
