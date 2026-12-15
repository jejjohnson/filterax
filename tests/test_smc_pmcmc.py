"""Tests for `filterax.smc.pmmh` and `filterax.smc.particle_gibbs` (#233).

Oracles: on the AR(1) model of the design page the exact log-likelihood of ρ
is a scalar Kalman filter's, so a random-walk Metropolis chain on it is the
oracle for PMMH; and the exact posterior mean of the process-noise variance
q is a one-dimensional quadrature of the Kalman likelihood, the oracle for
particle Gibbs with a conjugate update of q.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _smc_models import AR1_OBS_STD, AR1_RHO, ar1_data, linear_gaussian_ssm

import filterax.smc as smc
from filterax._smc._pmcmc import _conditional_particle_filter


@pytest.fixture(scope="module")
def observations():
    return ar1_data()


def _ar1_model(rho, q=1.0):
    """The bootstrap model of the AR(1) model at ρ and process variance q."""
    one = jnp.ones((1, 1))
    return smc.bootstrap(
        linear_gaussian_ssm(
            rho * one, q * one, one, AR1_OBS_STD**2 * one, jnp.zeros(1), one
        )
    )


def _kalman_log_lik(rho, q, obs):
    """log p(y₁:T; ρ, q) of the AR(1) model, x₀ ~ 𝒩(0, 1)."""

    def step(carry, y):
        mean, var, loglik = carry
        mean, var = rho * mean, rho**2 * var + q
        innovation_var = var + AR1_OBS_STD**2
        loglik += jax.scipy.stats.norm.logpdf(y, mean, jnp.sqrt(innovation_var))
        gain = var / innovation_var
        return (mean + gain * (y - mean), (1 - gain) * var, loglik), None

    (_, _, loglik), _ = jax.lax.scan(step, (0.0, 1.0, 0.0), obs[:, 0])
    return loglik


def _uniform_prior(theta):
    """log p(ρ) of 𝒰(−1, 1), up to a constant."""
    return jnp.where(jnp.abs(theta[0]) < 1.0, 0.0, -jnp.inf)


def _batch_means(chain, num_batches=50):
    """The mean of a chain and its Monte Carlo standard error by batch means."""
    batches = np.asarray(chain)[: len(chain) // num_batches * num_batches]
    means = batches.reshape(num_batches, -1).mean(axis=1)
    return batches.mean(), means.std(ddof=1) / math.sqrt(num_batches)


def _sd_and_error(chain, num_batches=50):
    """The sd of a chain and its standard error, by batch means of (θ − θ̄)²."""
    values = np.asarray(chain)
    squares = (values - values.mean()) ** 2
    variance, variance_error = _batch_means(squares, num_batches)
    sd = math.sqrt(variance)
    # delta method: se(sd) ≈ se(var) / (2 sd)
    return sd, variance_error / (2 * sd)


@pytest.mark.slow
def test_pmmh_matches_an_exact_likelihood_chain(observations) -> None:
    samples, scale = 5000, jnp.array([[0.08]])

    def build(theta):
        return _ar1_model(theta[0])

    pmmh = eqx.filter_jit(smc.pmmh)(
        jax.random.key(11),
        _uniform_prior,
        build,
        observations,
        jnp.array([AR1_RHO]),
        num_particles=200,
        num_samples=samples,
        proposal_scale=scale,
    )

    # the oracle: the same random walk on the exact Kalman likelihood
    @jax.jit
    def exact_chain(key):
        def log_target(theta):
            log_lik = _kalman_log_lik(theta[0], 1.0, observations)
            return _uniform_prior(theta) + jnp.where(
                jnp.abs(theta[0]) < 1.0, log_lik, 0.0
            )

        def step(carry, step_key):
            theta, value = carry
            key_propose, key_accept = jax.random.split(step_key)
            proposal = theta + scale @ jax.random.normal(key_propose, (1,))
            proposal_value = log_target(proposal)
            accept = jnp.log(jax.random.uniform(key_accept)) < proposal_value - value
            theta = jnp.where(accept, proposal, theta)
            value = jnp.where(accept, proposal_value, value)
            return (theta, value), theta[0]

        start = jnp.array([AR1_RHO])
        _, chain = jax.lax.scan(
            step, (start, log_target(start)), jax.random.split(key, samples)
        )
        return chain

    exact = exact_chain(jax.random.key(12))
    particle = pmmh.samples[:, 0]
    # it moves, and less often than the exact chain (noisy acceptance)
    assert 0.05 < float(pmmh.accepted.mean()) < 0.9
    mean, mean_error = _batch_means(particle)
    exact_mean, exact_mean_error = _batch_means(exact)
    assert abs(mean - exact_mean) < 3 * math.hypot(mean_error, exact_mean_error)
    sd, sd_error = _sd_and_error(particle)
    exact_sd, exact_sd_error = _sd_and_error(exact)
    assert abs(sd - exact_sd) < 3 * math.hypot(sd_error, exact_sd_error)


def test_a_chain_of_s_steps_runs_s_plus_one_filters(observations) -> None:
    calls = []

    def spy(theta):
        # runs once per execution of the filter that uses this model
        jax.debug.callback(lambda value: calls.append(float(value[0])), theta)
        return _ar1_model(theta[0])

    result = eqx.filter_jit(smc.pmmh)(
        jax.random.key(0),
        _uniform_prior,
        spy,
        observations[:20],
        jnp.array([0.5]),
        num_particles=16,
        num_samples=7,
        proposal_scale=jnp.array([[0.1]]),
    )
    jax.block_until_ready(result.samples)
    assert len(calls) == 7 + 1


def test_a_rejection_keeps_theta_and_its_stored_estimate(observations) -> None:
    start = jnp.array([0.5])

    def only_the_start(theta):
        # every proposal falls outside the support
        return jnp.where(theta[0] == start[0], 0.0, -jnp.inf)

    result = eqx.filter_jit(smc.pmmh)(
        jax.random.key(1),
        only_the_start,
        lambda theta: _ar1_model(theta[0]),
        observations[:20],
        start,
        num_particles=16,
        num_samples=6,
        proposal_scale=jnp.array([[0.1]]),
    )
    assert not bool(result.accepted.any())
    np.testing.assert_array_equal(result.samples, jnp.broadcast_to(start, (6, 1)))
    # the stored estimate of θ₀, never recomputed
    assert bool(jnp.isfinite(result.log_evidence[0]))
    np.testing.assert_array_equal(result.log_evidence, result.log_evidence[0])


def test_an_accepted_step_stores_the_proposal_estimate(observations) -> None:
    result = eqx.filter_jit(smc.pmmh)(
        jax.random.key(2),
        _uniform_prior,
        lambda theta: _ar1_model(theta[0]),
        observations[:20],
        jnp.array([0.5]),
        num_particles=32,
        num_samples=30,
        proposal_scale=jnp.array([[0.05]]),
    )
    accepted = np.asarray(result.accepted)
    assert accepted.any()
    samples, log_evidence = np.asarray(result.samples), np.asarray(result.log_evidence)
    # θ and log L̂ change together, exactly at the accepted steps
    moved = np.concatenate([[True], samples[1:, 0] != samples[:-1, 0]])
    changed = np.concatenate([[True], log_evidence[1:] != log_evidence[:-1]])
    np.testing.assert_array_equal(moved[1:], accepted[1:])
    np.testing.assert_array_equal(changed[1:], accepted[1:])


def test_conditional_smc_keeps_the_reference_at_slot_zero(observations) -> None:
    data = observations[:25]
    reference = jax.random.normal(jax.random.key(3), (26, 1))
    history = eqx.filter_jit(_conditional_particle_filter)(
        jax.random.key(4), _ar1_model(AR1_RHO), data, 32, reference
    )
    np.testing.assert_array_equal(history.particles[:, 0], reference)
    np.testing.assert_array_equal(history.ancestors[:, 0], 0)
    assert history.particles.shape == (26, 32, 1)
    # the other particles are fresh draws, not copies of the reference
    assert not bool(jnp.all(history.particles[1:, 1:] == reference[1:, None]))


@pytest.mark.slow
def test_particle_gibbs_recovers_the_posterior_of_the_noise_variance(
    observations,
) -> None:
    # q ~ InvGamma(a, b); given x₀:T, q ~ InvGamma(a + T/2, b + ½ ∑(xₜ − ρ xₜ₋₁)²)
    shape, rate = 2.0, 1.0
    steps = observations.shape[0]

    def update(key, path, theta):
        residuals = path[1:, 0] - AR1_RHO * path[:-1, 0]
        posterior_rate = rate + 0.5 * jnp.sum(residuals**2)
        draw = jax.random.gamma(key, shape + steps / 2, dtype=path.dtype)
        return jnp.array([posterior_rate / draw])

    result = eqx.filter_jit(smc.particle_gibbs)(
        jax.random.key(5),
        lambda theta: _ar1_model(AR1_RHO, theta[0]),
        update,
        observations,
        jnp.array([0.5]),
        num_particles=100,
        num_samples=2000,
    )
    chain = np.asarray(result.samples[100:, 0])
    mean, error = _batch_means(chain)

    # the oracle: quadrature of p(q) p(y₁:T; q) on a grid
    grid = jnp.linspace(0.05, 4.0, 4000)
    log_lik = jax.jit(jax.vmap(lambda q: _kalman_log_lik(AR1_RHO, q, observations)))(
        grid
    )
    log_prior = -(shape + 1) * jnp.log(grid) - rate / grid
    weights = jax.nn.softmax(log_lik + log_prior)
    exact = float(jnp.sum(weights * grid))
    assert abs(mean - exact) < 3 * error
    assert result.paths.shape == (2000, steps + 1, 1)


@pytest.mark.slow
def test_log_evidence_sd_falls_with_more_particles(observations) -> None:
    model = _ar1_model(AR1_RHO)
    sd = eqx.filter_jit(smc.log_evidence_sd)
    few = float(sd(jax.random.key(6), model, observations, 50, 32))
    many = float(sd(jax.random.key(6), model, observations, 800, 32))
    assert many < few
    # the design page's 0.505 at 1,000 particles; 800 gives a little more
    assert 0.3 < many < 1.0


class TestValidation:
    def test_init_params_must_be_a_vector(self, observations) -> None:
        with pytest.raises(ValueError, match="init_params"):
            smc.pmmh(
                jax.random.key(0),
                _uniform_prior,
                lambda theta: _ar1_model(theta[0]),
                observations,
                jnp.array(0.5),
                num_particles=8,
                num_samples=2,
                proposal_scale=jnp.array([[0.1]]),
            )

    def test_proposal_scale_must_be_square(self, observations) -> None:
        with pytest.raises(ValueError, match="proposal_scale"):
            smc.pmmh(
                jax.random.key(0),
                _uniform_prior,
                lambda theta: _ar1_model(theta[0]),
                observations,
                jnp.array([0.5]),
                num_particles=8,
                num_samples=2,
                proposal_scale=jnp.array([0.1]),
            )

    def test_num_samples_must_be_positive(self, observations) -> None:
        with pytest.raises(ValueError, match="num_samples"):
            smc.particle_gibbs(
                jax.random.key(0),
                lambda theta: _ar1_model(theta[0]),
                lambda key, path, theta: theta,
                observations,
                jnp.array([0.5]),
                num_particles=8,
                num_samples=0,
            )

    def test_num_runs_must_be_at_least_two(self, observations) -> None:
        with pytest.raises(ValueError, match="num_runs"):
            smc.log_evidence_sd(
                jax.random.key(0), _ar1_model(AR1_RHO), observations, 8, 1
            )

    def test_particle_gibbs_refuses_a_cloud_move(self, observations) -> None:
        one = jnp.ones((1, 1))
        ssm = linear_gaussian_ssm(
            AR1_RHO * one, one, one, AR1_OBS_STD**2 * one, jnp.zeros(1), one
        )
        with pytest.raises(TypeError, match="move_cloud"):
            smc.particle_gibbs(
                jax.random.key(0),
                lambda theta: smc.guided(ssm, smc.EnKFProposal()),
                lambda key, path, theta: theta,
                observations,
                jnp.array([0.5]),
                num_particles=8,
                num_samples=2,
            )
