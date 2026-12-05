"""Tests for tempered SMC in `filterax.smc` (#231).

Oracle: the linear problem y = G θ + ε, θ ~ 𝒩(0, I), ε ~ 𝒩(0, 0.01 I) with
D_θ = 4, D_y = 20 and G from ``jax.random.key(4)``, the design prototype's
setup. Its posterior 𝒩(μ_θ, Σ_θ) and evidence 𝒩(y; 0, G Gᵀ + Σ_ε) are in
closed form. The ESS scheduler is checked against the ESS it targets, and a
symmetric two-mode problem checks that both modes keep their weight.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from jax.scipy.stats import multivariate_normal

import filterax as flx
import filterax.smc as smc


NUM_PARAMS, NUM_DATA, NOISE_STD = 4, 20, 0.1


def _linear_problem():
    key_g, key_theta, key_noise, key_prior = jax.random.split(jax.random.key(4), 4)
    forward = jax.random.normal(key_g, (NUM_DATA, NUM_PARAMS))
    theta = jax.random.normal(key_theta, (NUM_PARAMS,))
    obs = forward @ theta + NOISE_STD * jax.random.normal(key_noise, (NUM_DATA,))
    noise_cov = NOISE_STD**2 * jnp.eye(NUM_DATA)
    post_cov = jnp.linalg.inv(jnp.eye(NUM_PARAMS) + forward.T @ forward / NOISE_STD**2)
    post_mean = post_cov @ forward.T @ obs / NOISE_STD**2
    log_evidence = multivariate_normal.logpdf(
        obs, jnp.zeros(NUM_DATA), forward @ forward.T + noise_cov
    )
    return forward, obs, post_mean, post_cov, log_evidence, key_prior


FORWARD, OBS, POST_MEAN, POST_COV, LOG_EVIDENCE, PRIOR_KEY = _linear_problem()
NOISE = lx.DiagonalLinearOperator(jnp.full(NUM_DATA, NOISE_STD**2))


def _log_prior(theta):
    # normalised 𝒩(0, I), so that log Ẑ estimates log p(y)
    return -0.5 * jnp.sum(theta**2) - 0.5 * theta.shape[0] * math.log(2 * math.pi)


def _forward(theta):
    return FORWARD @ theta


def _model(rejuvenation=None):
    rejuvenation = smc.RandomWalkMH(steps=20) if rejuvenation is None else rejuvenation
    return smc.TemperedSMCModel(
        smc.TemperedSMC(
            log_prior=_log_prior, forward_fn=_forward, rejuvenation=rejuvenation
        )
    )


def _state(forward_evals, algo_time=0.0, noise_variance=1.0):
    num_members, num_data = forward_evals.shape
    return flx.ProcessState(
        particles=jnp.zeros((num_members, 1)),
        forward_evals=forward_evals,
        obs=jnp.zeros(num_data),
        noise_cov=lx.DiagonalLinearOperator(jnp.full(num_data, noise_variance)),
        step=jnp.asarray(0),
        algo_time=jnp.asarray(algo_time),
    )


def _ess_fraction(phi, step):
    log_w = -step * phi
    return float(
        jnp.exp(
            2 * jax.scipy.special.logsumexp(log_w)
            - jax.scipy.special.logsumexp(2 * log_w)
        )
        / phi.shape[0]
    )


def test_misfits_match_the_dense_formula() -> None:
    key_a, key_b = jax.random.split(jax.random.key(0))
    evals = jax.random.normal(key_a, (6, 3))
    factor = jax.random.normal(key_b, (3, 3))
    cov = factor @ factor.T + 3 * jnp.eye(3)
    obs = jnp.array([0.2, -1.0, 0.5])
    operator = lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)
    residual = obs - evals
    expected = 0.5 * jnp.einsum("jd,de,je->j", residual, jnp.linalg.inv(cov), residual)
    np.testing.assert_allclose(smc.misfits(evals, obs, operator), expected, rtol=1e-10)


class TestESSScheduler:
    def test_hits_the_target_ess(self) -> None:
        evals = jax.random.normal(jax.random.key(1), (200, 3)) * 3.0
        state = _state(evals, noise_variance=0.01)
        scheduler = smc.ESSScheduler(target=0.5, tolerance=1e-6)
        step = float(scheduler.get_dt(state))
        phi = smc.misfits(evals, state.obs, state.noise_cov)
        assert 0.0 < step < 1.0
        assert abs(_ess_fraction(phi, step) - 0.5) < 1e-6

    def test_takes_the_whole_remaining_budget_when_it_fits(self) -> None:
        evals = 1e-3 * jax.random.normal(jax.random.key(2), (50, 2))
        step = smc.ESSScheduler().get_dt(_state(evals, algo_time=0.7))
        np.testing.assert_allclose(step, 0.3, rtol=1e-12)

    def test_never_exceeds_the_remaining_budget(self) -> None:
        evals = jax.random.normal(jax.random.key(3), (50, 2))
        for algo_time in (0.0, 0.5, 0.95, 1.0):
            step = float(smc.ESSScheduler().get_dt(_state(evals, algo_time)))
            assert 0.0 <= step <= 1.0 - algo_time + 1e-15

    def test_runs_under_jit(self) -> None:
        evals = jax.random.normal(jax.random.key(4), (40, 2))
        scheduler = smc.ESSScheduler()
        eager = scheduler.get_dt(_state(evals))
        jitted = jax.jit(scheduler.get_dt)(_state(evals))
        np.testing.assert_allclose(jitted, eager)

    @pytest.mark.parametrize(
        "kwargs",
        [{"target": 0.0}, {"target": 1.0}, {"tolerance": 0.0}, {"max_bisections": 0}],
    )
    def test_invalid_settings_raise(self, kwargs) -> None:
        with pytest.raises(ValueError):
            smc.ESSScheduler(**kwargs)

    def test_steps_eki_to_time_one(self) -> None:
        eki = flx.processes.EKI(scheduler=smc.ESSScheduler(target=0.5))
        particles = jax.random.normal(PRIOR_KEY, (100, NUM_PARAMS))
        state = eki.init(particles, OBS, NOISE)
        update = jax.jit(eki.update)
        for _ in range(100):
            state = update(state, state.particles @ FORWARD.T)
            if float(state.algo_time) >= 1.0 - 1e-12:
                break
        np.testing.assert_allclose(state.algo_time, 1.0, atol=1e-12)


def test_a_failed_forward_run_gets_zero_weight_not_nan() -> None:
    evals = jax.random.normal(jax.random.key(6), (40, 2))
    evals = evals.at[3].set(jnp.nan)
    step = float(smc.ESSScheduler().get_dt(_state(evals)))
    assert 0.0 < step <= 1.0
    process = smc.TemperedSMC(
        log_prior=_log_prior, forward_fn=_forward, rejuvenation=smc.RandomWalkMH(2)
    )
    particles = jax.random.normal(PRIOR_KEY, (40, NUM_PARAMS))
    state = process.init(particles, OBS, NOISE)
    bad = (particles @ FORWARD.T).at[3].set(jnp.nan)
    state = jax.jit(lambda s, e: process.update(s, e, key=jax.random.key(7)))(
        state, bad
    )
    assert bool(jnp.isfinite(state.log_evidence))
    assert float(state.algo_time) > 0.0
    assert bool(jnp.isfinite(state.particles).all())


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_degenerate_cloud_still_has_a_finite_proposal(dtype) -> None:
    from filterax._smc._tempering import _proposal_factor

    # rank one: two perfectly anti-correlated parameters
    cov = jnp.array([[0.2565, -0.2565], [-0.2565, 0.2565]], dtype=dtype)
    factor = _proposal_factor(cov, None)
    assert factor.dtype == dtype
    assert bool(jnp.isfinite(factor).all())
    assert bool((jnp.abs(jnp.diagonal(factor)) > 0).all())


def test_a_stalled_run_raises() -> None:
    class Stuck(flx.AbstractScheduler):
        def get_dt(self, state):
            return jnp.zeros((), dtype=state.particles.dtype)

    model = smc.TemperedSMCModel(
        smc.TemperedSMC(
            log_prior=_log_prior,
            forward_fn=_forward,
            rejuvenation=smc.RandomWalkMH(1),
            scheduler=Stuck(),
        )
    )
    particles = jax.random.normal(PRIOR_KEY, (16, NUM_PARAMS))
    with pytest.raises(RuntimeError, match="stalled"):
        model.run(jax.random.key(8), particles, OBS, NOISE)


def test_a_run_reaches_lambda_one_and_keeps_the_particle_count() -> None:
    particles = jax.random.normal(PRIOR_KEY, (64, NUM_PARAMS))
    state = _model(smc.RandomWalkMH(steps=2)).run(
        jax.random.key(5), particles, OBS, NOISE
    )
    np.testing.assert_allclose(state.algo_time, 1.0, atol=1e-12)
    assert state.particles.shape == (64, NUM_PARAMS)
    assert state.forward_evals.shape == (64, NUM_DATA)
    np.testing.assert_allclose(state.forward_evals, state.particles @ FORWARD.T)
    assert 0.0 < float(state.acceptance) < 1.0
    assert int(state.step) > 1


class TestWasteFree:
    def test_returns_exactly_the_particle_count(self) -> None:
        particles = jax.random.normal(PRIOR_KEY, (60, NUM_PARAMS))
        state = _model(smc.WasteFree(chain_length=3)).run(
            jax.random.key(6), particles, OBS, NOISE
        )
        assert state.particles.shape == (60, NUM_PARAMS)
        np.testing.assert_allclose(state.algo_time, 1.0, atol=1e-12)

    def test_chain_length_must_divide_the_count(self) -> None:
        with pytest.raises(ValueError, match="divide"):
            smc.TemperedSMC(
                log_prior=_log_prior,
                forward_fn=_forward,
                rejuvenation=smc.WasteFree(chain_length=7),
            ).init(jnp.zeros((200, NUM_PARAMS)), OBS, NOISE)

    def test_chain_length_at_least_two(self) -> None:
        with pytest.raises(ValueError, match="chain_length"):
            smc.WasteFree(chain_length=1)


def _check_linear_oracle(state) -> None:
    mean = state.particles.mean(axis=0)
    relative_error = float(
        jnp.linalg.norm(mean - POST_MEAN) / jnp.linalg.norm(POST_MEAN)
    )
    assert relative_error < 0.01
    sd = jnp.sqrt(jnp.diag(jnp.cov(state.particles.T)))
    np.testing.assert_allclose(sd, jnp.sqrt(jnp.diag(POST_COV)), rtol=0.1)


@pytest.mark.slow
@pytest.mark.parametrize(
    "rejuvenation",
    [smc.RandomWalkMH(steps=20), smc.WasteFree(chain_length=10)],
    ids=["random-walk", "waste-free"],
)
def test_linear_oracle_at_1000_particles(rejuvenation) -> None:
    particles = jax.random.normal(PRIOR_KEY, (1000, NUM_PARAMS))
    state = _model(rejuvenation).run(jax.random.key(7), particles, OBS, NOISE)
    _check_linear_oracle(state)


@pytest.mark.slow
def test_evidence_matches_the_closed_form_over_50_seeds() -> None:
    model = _model()
    estimates = []
    for seed in range(50):
        key_prior, key_run = jax.random.split(jax.random.key(100 + seed))
        particles = jax.random.normal(key_prior, (500, NUM_PARAMS))
        state = model.run(key_run, particles, OBS, NOISE)
        estimates.append(float(state.log_evidence))
    estimates = np.asarray(estimates)
    # log Ẑ is biased low by about half its variance (Jensen); allow for it
    stderr = estimates.std(ddof=1) / math.sqrt(len(estimates))
    gap = estimates.mean() + estimates.var(ddof=1) / 2 - float(LOG_EVIDENCE)
    assert abs(gap) < 3 * stderr + 0.01


@pytest.mark.slow
def test_both_modes_of_a_symmetric_problem_keep_their_weight() -> None:
    # y = θ² + ε with y = 1: modes at θ = ±1 of equal mass
    process = smc.TemperedSMC(
        log_prior=lambda theta: -0.5 * jnp.sum(theta**2),
        forward_fn=lambda theta: theta**2,
    )
    particles = jax.random.normal(jax.random.key(8), (1000, 1))
    state = smc.TemperedSMCModel(process).run(
        jax.random.key(9),
        particles,
        jnp.ones(1),
        lx.DiagonalLinearOperator(jnp.full(1, 0.1**2)),
    )
    positive = float((state.particles[:, 0] > 0).mean())
    assert 0.3 < positive < 0.7
