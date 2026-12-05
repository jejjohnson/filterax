"""Tests for `localized_particle_filter` and `ParticleAnalysis` (#230).

Oracles: with ρ ≡ 1 and α = 1 one localized update is the bootstrap resample,
rescaled about the weighted mean to the weighted variance; with ρ = 0 a
variable keeps its particles exactly. On Lorenz-96 the localized filter must
beat the bootstrap filter and come near the LETKF with the same localization.
`ParticleAnalysis` on a linear-Gaussian model must match the Kalman analysis
within its Monte Carlo error, and run in the shared assimilation loop.
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
from _smc_models import ar1_data, ar1_ssm

import filterax as flx
import filterax.smc as smc
from filterax._filters._models import _run_loop
from filterax._smc._local import _local_update
from filterax.filters import LETKF, ParticleAnalysis


# --- one localized update -------------------------------------------------


@pytest.fixture
def cloud():
    particles = jr.normal(jr.key(0), (64, 3))
    log_likelihood = -0.5 * (particles[:, 0] - 0.8) ** 2 / 0.3
    return particles, log_likelihood


def test_full_taper_and_no_mixing_is_a_rescaled_bootstrap_resample(cloud) -> None:
    particles, log_likelihood = cloud
    key = jr.key(1)
    merged, _ = _local_update(
        key,
        particles,
        log_likelihood,
        jnp.ones(3),
        mixing=1.0,
        weight_floor=0.0,
        resampler=smc.Systematic(),
    )
    weights = jax.nn.softmax(log_likelihood)
    resampled = particles[smc.Systematic()(key, log_likelihood, 64)]
    mean = weights @ particles
    variance = weights @ (particles - mean) ** 2 / (1 - (weights**2).sum())
    anomalies = resampled - mean
    # r₂ = 0 and r₁ matches the unbiased weighted variance
    scale = np.sqrt(63 * variance / (anomalies**2).sum(0))
    np.testing.assert_allclose(merged, mean + scale * anomalies, rtol=1e-10)
    # ∑ₑ (xᵢ⁽ᵉ⁾ − x̄ᵢ)² / (N − 1) = σᵢ², about the weighted mean x̄ᵢ
    np.testing.assert_allclose(((merged - mean) ** 2).sum(0) / 63, variance, rtol=1e-10)


def test_a_zero_taper_leaves_a_variable_unchanged(cloud) -> None:
    particles, log_likelihood = cloud
    merged, _ = _local_update(
        jr.key(2),
        particles,
        log_likelihood,
        jnp.array([1.0, 0.4, 0.0]),
        mixing=0.99,
        weight_floor=1e-6,
        resampler=smc.Systematic(),
    )
    np.testing.assert_array_equal(merged[:, 2], particles[:, 2])
    assert not np.allclose(merged[:, 0], particles[:, 0])


def test_a_partial_taper_keeps_the_local_variance(cloud) -> None:
    particles, log_likelihood = cloud
    rho, mixing = 0.4, 0.99
    merged, _ = _local_update(
        jr.key(3),
        particles,
        log_likelihood,
        jnp.full(3, rho),
        mixing=mixing,
        weight_floor=0.0,
        resampler=smc.Systematic(),
    )
    relative = jnp.exp(log_likelihood - log_likelihood.max())
    local = mixing * rho * relative + 1 - mixing * rho
    weights = local / local.sum()
    mean = weights @ particles
    variance = weights @ (particles - mean) ** 2 / (1 - (weights**2).sum())
    # ∑ₑ (xᵢ⁽ᵉ⁾ − x̄ᵢ)² / (N − 1) = σᵢ², about the weighted mean x̄ᵢ
    np.testing.assert_allclose(((merged - mean) ** 2).sum(0) / 63, variance, rtol=1e-10)


def test_the_merge_is_continuous_as_the_taper_goes_to_zero(cloud) -> None:
    particles, log_likelihood = cloud

    def update(rho):
        merged, _ = _local_update(
            jr.key(4),
            particles,
            log_likelihood,
            jnp.full(3, rho),
            mixing=0.99,
            weight_floor=0.0,
            resampler=smc.Systematic(),
        )
        return merged

    # a tiny taper keeps the particles, as a zero taper does exactly
    np.testing.assert_allclose(update(1e-9), update(0.0), atol=1e-6)
    np.testing.assert_allclose(update(1e-9).var(0), particles.var(0), rtol=1e-6)


# --- the filter -------------------------------------------------------------


def test_zero_radius_leaves_unobserved_variables_to_the_transition() -> None:
    ssm = _random_walk_ssm(size=4, obs_every=2)
    grid = jnp.arange(4.0)[:, None]
    result = eqx.filter_jit(smc.localized_particle_filter)(
        jr.key(0),
        smc.bootstrap(ssm),
        jnp.ones((1, 2)),
        200,
        radius=1e-3,
        state_coords=grid,
        obs_coords=grid[::2],
        mixing=1.0,
        store_history=True,
    )
    # with no observation within reach, variable 1 is the unconditioned
    # random walk: mean 0, variance 2 (prior 1 plus one step of noise 1)
    unobserved = np.asarray(result.particles[:, 1])
    assert abs(unobserved.mean()) < 4 * np.sqrt(2 / 200)
    observed = np.asarray(result.particles[:, 0])
    # variable 0 sees y = 1 with unit noise: posterior mean 2/3
    assert abs(observed.mean() - 2 / 3) < 4 * np.sqrt((2 / 3) / 200) + 0.05
    assert bool(jnp.isnan(result.log_evidence))
    assert result.history.particles.shape == (2, 200, 4)


def test_a_one_dimensional_filter_tracks_the_ar1_model() -> None:
    observations = ar1_data()[:40]
    result = eqx.filter_jit(smc.localized_particle_filter)(
        jr.key(1),
        smc.bootstrap(ar1_ssm()),
        observations,
        300,
        radius=1.0,
        state_coords=jnp.zeros((1, 1)),
        obs_coords=jnp.zeros((1, 1)),
        store_history=True,
    )
    means = result.history.particles[1:, :, 0].mean(1)
    rmse = float(jnp.sqrt(jnp.mean((means - observations[:, 0]) ** 2)))
    # the filtering mean sits within the observation noise (sd 0.5) of y
    assert rmse < 0.5
    assert result.ess.shape == (40,)


@pytest.mark.slow
def test_lorenz96_localized_beats_bootstrap_and_nears_letkf() -> None:
    letkf_rmse, local_rmse, bootstrap_rmse = [], [], []
    for seed in (1, 2):
        truth, observations, model, coords, initial = _lorenz96_problem()
        local = eqx.filter_jit(smc.localized_particle_filter)(
            jr.key(seed),
            model,
            observations,
            200,
            radius=3.0,
            state_coords=coords,
            obs_coords=coords[::2],
            store_history=True,
        )
        local_rmse.append(_rmse(local.history.particles[1:].mean(1), truth))
        bootstrap = eqx.filter_jit(smc.particle_filter)(
            jr.key(seed), model, observations, 200, store_history=True
        )
        weights = jax.nn.softmax(bootstrap.history.log_weights[1:], axis=-1)
        bootstrap_means = einx.dot(
            "t e, t e x -> t x", weights, bootstrap.history.particles[1:]
        )
        bootstrap_rmse.append(_rmse(bootstrap_means, truth))
        letkf_rmse.append(
            _rmse(_run_letkf(jr.key(seed), model, observations, coords, initial), truth)
        )
    local, bootstrap, letkf = map(np.mean, (local_rmse, bootstrap_rmse, letkf_rmse))
    # measured (seeds 1–3): localized 1.09–1.33, bootstrap 4.0–4.4, LETKF 0.81
    assert local < 0.5 * bootstrap
    assert local < 2.0 * letkf


def test_a_student_t_likelihood_sees_the_whole_observation_vector() -> None:
    # every entry of y is passed with the others masked, so a per-entry
    # scale broadcasts against y (it failed when y_k was passed as a scalar)
    size = 4
    unit = lx.DiagonalLinearOperator(jnp.ones(size))
    ssm = smc.StateSpaceModel(
        init=smc.GaussianInit(jnp.zeros(size), unit),
        transition=smc.AdditiveNoiseTransition(_RandomWalk(), _UnitNoise(size)),
        obs=smc.StudentTObs(lambda x: x, jnp.array([1.0, 2.0, 1.0, 2.0]), 3.0),
    )
    coords = jnp.arange(float(size))[:, None]
    observations = jnp.array([[0.5, -1.0, 2.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
    result = eqx.filter_jit(smc.localized_particle_filter)(
        jr.key(0),
        smc.bootstrap(ssm),
        observations,
        64,
        radius=1.0,
        state_coords=coords,
        obs_coords=coords,
        store_history=True,
    )
    assert bool(jnp.isfinite(result.history.particles).all())
    # a variable is pulled towards its own observation
    means = result.history.particles[1].mean(0)
    assert float(means[2]) > 0.5


class TestValidation:
    def test_needs_a_bootstrap_model(self) -> None:
        class NotFeynmanKac(smc.AbstractFeynmanKac):
            def sample_init(self, key):
                return jnp.zeros(1)

            def kernel(self, key, t, previous, obs, *, mask=None):
                return previous

            def log_potential(self, t, previous, current, obs, *, mask=None):
                return jnp.zeros(())

        with pytest.raises(TypeError, match="FeynmanKac"):
            smc.localized_particle_filter(
                jr.key(0),
                NotFeynmanKac(),
                jnp.zeros((2, 1)),
                10,
                radius=1.0,
                state_coords=jnp.zeros((1, 1)),
                obs_coords=jnp.zeros((1, 1)),
            )

    @pytest.mark.parametrize("mixing", [0.0, 1.5])
    def test_mixing_must_be_in_range(self, mixing: float) -> None:
        with pytest.raises(ValueError, match="mixing"):
            _call_ar1(mixing=mixing)

    def test_coordinates_must_match(self) -> None:
        with pytest.raises(ValueError, match="state_coords"):
            _call_ar1(state_coords=jnp.zeros((2, 1)))
        with pytest.raises(ValueError, match="obs_coords"):
            _call_ar1(obs_coords=jnp.zeros((3, 1)))


# --- ParticleAnalysis ------------------------------------------------------


def test_particle_analysis_matches_the_kalman_analysis() -> None:
    prior_mean = jnp.array([0.5, -1.0])
    prior_cov = jnp.array([[1.0, 0.6], [0.6, 2.0]])
    obs_matrix = jnp.array([[1.0, 0.0]])
    obs_cov = jnp.array([[0.5]])
    obs = jnp.array([1.2])
    particles = (
        prior_mean + jr.normal(jr.key(0), (5000, 2)) @ jnp.linalg.cholesky(prior_cov).T
    )
    result = ParticleAnalysis().analysis(
        particles,
        obs,
        lambda x: obs_matrix @ x,
        lx.MatrixLinearOperator(obs_cov, lx.positive_semidefinite_tag),
        key=jr.key(1),
    )
    # Kalman analysis: m + K (y − H m), P − K H P
    gain = (
        prior_cov
        @ obs_matrix.T
        @ jnp.linalg.inv(obs_matrix @ prior_cov @ obs_matrix.T + obs_cov)
    )
    mean = prior_mean + gain @ (obs - obs_matrix @ prior_mean)
    cov = prior_cov - gain @ obs_matrix @ prior_cov
    log_weights = jax.vmap(
        lambda x: jax.scipy.stats.multivariate_normal.logpdf(
            obs, obs_matrix @ x, obs_cov
        )
    )(particles)
    ess = _ess(log_weights)
    # importance error √(P/ESS) plus the resampling error √(P/N)
    stderr = np.sqrt(np.diag(cov) / ess + np.diag(cov) / 5000)
    np.testing.assert_array_less(np.abs(result.particles.mean(0) - mean), 3 * stderr)
    # log p̂(y) against log 𝒩(y; H m, H P Hᵀ + Σ_ε)
    exact = jax.scipy.stats.multivariate_normal.logpdf(
        obs, obs_matrix @ prior_mean, obs_matrix @ prior_cov @ obs_matrix.T + obs_cov
    )
    np.testing.assert_allclose(result.log_likelihood, exact, atol=0.05)


def test_particle_analysis_runs_in_the_shared_loop() -> None:
    class Damp(flx.AbstractDynamics):
        def __call__(self, state, t0, t1):
            return 0.9 * state

    base = jr.key(4)
    windows = [(jnp.array([0.3 * step]), float(step + 1)) for step in range(5)]
    result = _run_loop(
        lambda step: ParticleAnalysis(key=jr.fold_in(base, step)),
        Damp(),
        lambda x: x[:1],
        None,
        jr.normal(jr.key(5), (100, 2)),
        windows,
        lx.DiagonalLinearOperator(jnp.ones(1)),
        0.0,
    )
    assert result.analysis_history.shape == (5, 100, 2)
    assert bool(jnp.isfinite(result.log_likelihoods).all())


def test_particle_analysis_default_key_repeats() -> None:
    particles = jr.normal(jr.key(0), (50, 1))
    noise = lx.DiagonalLinearOperator(jnp.ones(1))
    first = ParticleAnalysis(key=3).analysis(particles, jnp.ones(1), lambda x: x, noise)
    again = ParticleAnalysis(key=3).analysis(particles, jnp.ones(1), lambda x: x, noise)
    np.testing.assert_array_equal(first.particles, again.particles)
    assert isinstance(ParticleAnalysis(), flx.AbstractSequentialFilter)


# --- helpers ---------------------------------------------------------------


def _ess(log_weights):
    weights = jax.nn.softmax(log_weights)
    return 1.0 / float((weights**2).sum())


def _call_ar1(**overrides):
    kwargs = {
        "radius": 1.0,
        "state_coords": jnp.zeros((1, 1)),
        "obs_coords": jnp.zeros((1, 1)),
    }
    kwargs.update(overrides)
    return smc.localized_particle_filter(
        jr.key(0), smc.bootstrap(ar1_ssm()), jnp.zeros((2, 1)), 10, **kwargs
    )


class _RandomWalk(flx.AbstractDynamics):
    def __call__(self, state, t0, t1):
        return state


class _UnitNoise(flx.AbstractNoise):
    size: int = eqx.field(static=True)

    def covariance(self):
        return lx.DiagonalLinearOperator(jnp.ones(self.size))

    def sample(self, key, shape):
        return jr.normal(key, (*shape, self.size))


def _random_walk_ssm(size: int, obs_every: int) -> smc.StateSpaceModel:
    unit = lx.DiagonalLinearOperator(jnp.ones(size))
    return smc.StateSpaceModel(
        init=smc.GaussianInit(jnp.zeros(size), unit),
        transition=smc.AdditiveNoiseTransition(_RandomWalk(), _UnitNoise(size)),
        obs=smc.GaussianObs(
            lambda x: x[::obs_every],
            lx.DiagonalLinearOperator(jnp.ones(size // obs_every)),
        ),
    )


# Lorenz-96: D = 40, F = 8, RK4 with Δt = 0.05 per cycle, model noise 0.3,
# every other variable observed with unit noise, 100 cycles
_L96_SIZE, _L96_FORCING, _L96_STEP, _L96_NOISE, _L96_CYCLES = 40, 8.0, 0.05, 0.3, 100


def _tendency(x):
    return (jnp.roll(x, -1) - jnp.roll(x, 2)) * jnp.roll(x, 1) - x + _L96_FORCING


class _Lorenz96(flx.AbstractDynamics):
    def __call__(self, state, t0, t1):
        dt = _L96_STEP
        k1 = _tendency(state)
        k2 = _tendency(state + dt / 2 * k1)
        k3 = _tendency(state + dt / 2 * k2)
        k4 = _tendency(state + dt * k3)
        return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class _L96Noise(flx.AbstractNoise):
    def covariance(self):
        return lx.DiagonalLinearOperator(jnp.full(_L96_SIZE, _L96_NOISE**2))

    def sample(self, key, shape):
        return _L96_NOISE * jr.normal(key, (*shape, _L96_SIZE))


def _lorenz96_problem():
    """Truth, observations, the bootstrap model, ring coordinates, x₀."""
    dynamics = _Lorenz96()

    def spin(state, _):
        return dynamics(state, 0.0, 1.0), None

    start = jnp.full(_L96_SIZE, _L96_FORCING).at[0].add(0.01)
    start, _ = jax.lax.scan(spin, start, None, length=500)

    def truth_step(state, key):
        key_model, key_obs = jr.split(key)
        state = dynamics(state, 0.0, 1.0) + _L96_NOISE * jr.normal(
            key_model, (_L96_SIZE,)
        )
        obs = state[::2] + jr.normal(key_obs, (_L96_SIZE // 2,))
        return state, (state, obs)

    _, (truth, observations) = jax.lax.scan(
        truth_step, start, jr.split(jr.key(42), _L96_CYCLES)
    )
    ssm = smc.StateSpaceModel(
        init=smc.GaussianInit(start, lx.DiagonalLinearOperator(jnp.ones(_L96_SIZE))),
        transition=smc.AdditiveNoiseTransition(dynamics, _L96Noise()),
        obs=smc.GaussianObs(
            lambda x: x[::2], lx.DiagonalLinearOperator(jnp.ones(_L96_SIZE // 2))
        ),
    )
    # the ring embedded in the plane, so Euclidean (chord) distance ≈ grid steps
    angle = 2 * jnp.pi * jnp.arange(_L96_SIZE) / _L96_SIZE
    coords = (_L96_SIZE / (2 * jnp.pi)) * jnp.stack(
        [jnp.cos(angle), jnp.sin(angle)], -1
    )
    return truth, observations, smc.bootstrap(ssm), coords, start


@eqx.filter_jit
def _run_letkf(key, model, observations, coords, initial):
    """LETKF with the same stochastic forecast and radius, ensemble means."""
    letkf = LETKF(radius=3.0)
    noise = lx.DiagonalLinearOperator(jnp.ones(_L96_SIZE // 2))
    particles = initial + jr.normal(key, (200, _L96_SIZE))

    def step(particles, inputs):
        t, step_key, obs = inputs
        particles = eqx.filter_vmap(lambda k, x: model.kernel(k, t, x, obs))(
            jr.split(step_key, 200), particles
        )
        particles = letkf.analysis(
            particles,
            obs,
            lambda x: x[::2],
            noise,
            state_coords=coords,
            obs_coords=coords[::2],
        ).particles
        return particles, particles.mean(0)

    times = jnp.arange(1, _L96_CYCLES + 1)
    _, means = jax.lax.scan(
        step, particles, (times, jr.split(key, _L96_CYCLES), observations)
    )
    return means


def _rmse(means, truth) -> float:
    """Time-mean RMSE after the first fifth of the cycles."""
    errors = jnp.sqrt(jnp.mean((means - truth) ** 2, axis=-1))
    return float(errors[_L96_CYCLES // 5 :].mean())
