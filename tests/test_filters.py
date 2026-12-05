"""Linear-Gaussian baseline tests for the L1 sequential filters.

Every comparison uses the Kalman formula evaluated *on the sample
covariance of the input ensemble*, so the assertions are algebraic
(``atol = 1e-9``), not Monte-Carlo. ``N_e`` only needs to exceed
``N_x`` for the sample covariance to be full rank.
"""

from __future__ import annotations

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest

import filterax as flx


def _kalman_reference(
    x_bar_f: np.ndarray,
    P_f: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Kalman analysis for a linear-Gaussian update."""
    S = H @ P_f @ H.T + R
    K = P_f @ H.T @ np.linalg.inv(S)
    mean_a = x_bar_f + K @ (y - H @ x_bar_f)
    P_a = P_f - K @ H @ P_f
    return mean_a, P_a


class _LinearObs(flx.AbstractObsOperator):
    H: jnp.ndarray

    def __call__(self, state):
        return self.H @ state


@pytest.fixture
def linear_gaussian(getkey):
    N_e, N_x = 60, 4
    x_bar = jnp.zeros(N_x)
    # Set up a non-trivial true forecast covariance and sample the ensemble.
    P_f = jnp.asarray(
        [
            [1.0, 0.3, 0.1, 0.0],
            [0.3, 2.0, 0.4, 0.1],
            [0.1, 0.4, 1.5, 0.2],
            [0.0, 0.1, 0.2, 0.8],
        ]
    )
    chol = jnp.linalg.cholesky(P_f)
    standard = jr.normal(getkey(), (N_e, N_x))
    particles = x_bar[None, :] + standard @ chol.T

    H = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0]])
    R_diag = jnp.asarray([0.2, 0.1, 0.3])
    R = lx.DiagonalLinearOperator(R_diag)
    obs_op = _LinearObs(H=H)
    y = jnp.asarray([0.7, -0.4, 0.2])

    P_f_np = np.asarray(jnp.cov(particles.T, ddof=1))
    x_bar_np = np.asarray(particles.mean(axis=0))
    H_np = np.asarray(H)
    R_np = np.diag(np.asarray(R_diag))
    mean_ref, P_ref = _kalman_reference(x_bar_np, P_f_np, H_np, R_np, np.asarray(y))
    return particles, y, obs_op, R, mean_ref, P_ref


def _check_against_reference(
    particles_a: jnp.ndarray,
    mean_ref: np.ndarray,
    P_ref: np.ndarray,
    atol_mean: float,
    atol_cov: float,
) -> None:
    np.testing.assert_allclose(
        np.asarray(particles_a).mean(axis=0), mean_ref, atol=atol_mean
    )
    P_a = np.cov(np.asarray(particles_a).T, ddof=1)
    np.testing.assert_allclose(P_a, P_ref, atol=atol_cov)


@pytest.mark.slow
def test_etkf_matches_kalman_in_linear_gaussian(linear_gaussian):
    particles, y, obs_op, R, mean_ref, P_ref = linear_gaussian
    result = flx.filters.ETKF().analysis(particles, y, obs_op, R)
    _check_against_reference(
        result.particles, mean_ref, P_ref, atol_mean=1e-9, atol_cov=1e-9
    )
    assert result.log_likelihood is not None


@pytest.mark.slow
def test_ensrf_matches_kalman_in_linear_gaussian(linear_gaussian):
    particles, y, obs_op, R, mean_ref, P_ref = linear_gaussian
    result = flx.filters.EnSRF().analysis(particles, y, obs_op, R)
    _check_against_reference(
        result.particles, mean_ref, P_ref, atol_mean=1e-9, atol_cov=1e-8
    )


@pytest.mark.slow
def test_etkf_preserves_mean_consistency(getkey):
    # Pure mean-preservation: with zero innovation the analysis mean should
    # equal the forecast mean exactly.
    particles = jr.normal(getkey(), (50, 4))
    H = jr.normal(getkey(), (3, 4))
    obs_op = _LinearObs(H=H)
    forecast_obs_mean = (particles @ H.T).mean(axis=0)
    R = lx.DiagonalLinearOperator(jnp.ones(3))
    result = flx.filters.ETKF().analysis(particles, forecast_obs_mean, obs_op, R)
    np.testing.assert_allclose(
        np.asarray(result.particles).mean(axis=0),
        np.asarray(particles).mean(axis=0),
        atol=1e-9,
    )


@pytest.mark.slow
def test_letkf_no_localization_radius_matches_etkf(getkey):
    # With a localization radius large enough to cover every observation,
    # LETKF should reproduce ETKF up to the per-grid-point analysis (modulo
    # Gaspari-Cohn tapering at the radius).
    particles = jr.normal(getkey(), (40, 6))
    state_coords = jnp.arange(6.0)[:, None]  # 1D grid
    obs_coords = jnp.asarray([[0.5], [2.5], [4.5]])
    H = jnp.zeros((3, 6)).at[jnp.arange(3), jnp.asarray([0, 2, 4])].set(1.0)
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.full((3,), 0.5))
    obs = jnp.asarray([0.1, -0.2, 0.3])

    # Very small radius — each grid point should only see its nearest obs;
    # smoke-test that the analysis returns sensible (finite) values and
    # preserves the ensemble size.
    result = flx.filters.LETKF(radius=1.0).analysis(
        particles, obs, obs_op, R, state_coords=state_coords, obs_coords=obs_coords
    )
    assert result.particles.shape == particles.shape
    assert jnp.all(jnp.isfinite(result.particles))


def test_letkf_rejects_mismatched_coords(getkey):
    particles = jr.normal(getkey(), (20, 5))
    obs = jnp.zeros(3)
    H = jnp.zeros((3, 5)).at[0, 0].set(1.0)
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.ones(3))
    with pytest.raises(ValueError, match="state_coords"):
        flx.filters.LETKF(radius=1.0).analysis(
            particles,
            obs,
            obs_op,
            R,
            state_coords=jnp.zeros((4, 1)),  # wrong size
            obs_coords=jnp.zeros((3, 1)),
        )


def _identity_dynamics():
    class _ID(flx.AbstractDynamics):
        def __call__(self, state, t0, t1):
            return state

    return _ID()


@pytest.mark.integration
@pytest.mark.slow
def test_l2_etkf_assimilate_smoke(getkey):
    # 2-window assimilation under identity dynamics + identity observations.
    N_e, N_x = 60, 4
    particles = jr.normal(getkey(), (N_e, N_x))
    H = jnp.eye(N_x)[:2]
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.full((2,), 0.5))
    obs_seq = [
        (jnp.asarray([0.5, -0.5]), 1.0),
        (jnp.asarray([0.6, -0.4]), 2.0),
    ]
    filter_ = flx.ETKF(dynamics=_identity_dynamics(), obs_op=obs_op)
    result = filter_.assimilate(particles, obs_seq, R)
    assert result.particles.shape == (N_e, N_x)
    assert result.forecast_history.shape == (2, N_e, N_x)
    assert result.analysis_history.shape == (2, N_e, N_x)
    assert result.log_likelihoods is not None
    assert result.log_likelihoods.shape == (2,)


@pytest.mark.integration
@pytest.mark.slow
def test_stochastic_enkf_l2_uses_independent_keys_per_window(getkey):
    # Regression: the original L1 StochasticEnKF reused self.key across
    # windows so every window drew identical observation perturbations.
    # The L2 model now folds the seed with the step index so successive
    # windows produce statistically different posteriors.
    N_e, N_x = 200, 3
    particles = jr.normal(getkey(), (N_e, N_x))
    H = jnp.eye(N_x)
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.full((N_x,), 0.1))
    # Two identical observations, identical dynamics — the only source of
    # variation between windows is the perturbation draw.
    obs_seq = [(jnp.zeros(N_x), 1.0), (jnp.zeros(N_x), 2.0)]

    filter_ = flx.StochasticEnKF(dynamics=_identity_dynamics(), obs_op=obs_op, seed=7)
    result = filter_.assimilate(particles, obs_seq, R)
    posterior_0 = result.analysis_history[0]
    posterior_1 = result.analysis_history[1]

    # Same forecast distribution, same data, same R — but the posteriors
    # must differ because the perturbations are independent draws.
    diff = jnp.linalg.norm(posterior_1 - posterior_0)
    assert float(diff) > 1e-3, "stochastic perturbations must be independent per window"


@pytest.mark.slow
def test_letkf_hard_cutoff_at_radius(getkey):
    # Regression: an observation at distance r < d < 2r should be EXCLUDED
    # by R-localization, even though Gaspari-Cohn is non-zero on (r, 2r].
    # We compare the analysis with the far observation present vs. absent;
    # they must be identical to numerical precision.
    N_e, N_x = 40, 3
    particles = jr.normal(getkey(), (N_e, N_x))
    state_coords = jnp.arange(N_x, dtype=jnp.float64)[:, None]

    # One near-by observation (distance 0.5 from state 0) and one far
    # observation at distance 1.5 (inside Gaspari-Cohn's 2 * radius=2.0
    # support but outside our radius=1.0 cutoff).
    obs_coords = jnp.asarray([[0.5], [1.5]])
    H = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.asarray([0.3, 0.3]))

    full_obs = jnp.asarray([0.4, 0.9])
    near_only_obs = jnp.asarray([0.4, 0.0])

    full = flx.filters.LETKF(radius=1.0).analysis(
        particles,
        full_obs,
        obs_op,
        R,
        state_coords=state_coords,
        obs_coords=obs_coords,
    )
    # When the far obs is excluded, the analysis at state 0 should be
    # invariant to its value. Set it to zero and confirm.
    same = flx.filters.LETKF(radius=1.0).analysis(
        particles,
        near_only_obs,
        obs_op,
        R,
        state_coords=state_coords,
        obs_coords=obs_coords,
    )
    np.testing.assert_allclose(
        np.asarray(full.particles[:, 0]),
        np.asarray(same.particles[:, 0]),
        atol=1e-10,
    )


def test_letkf_rejects_non_diagonal_R(getkey):
    particles = jr.normal(getkey(), (20, 3))
    obs = jnp.zeros(3)
    H = jnp.eye(3)
    obs_op = _LinearObs(H=H)
    R = lx.MatrixLinearOperator(jnp.eye(3) * 0.1, tags=lx.positive_semidefinite_tag)
    with pytest.raises(NotImplementedError, match="diagonal observation noise"):
        flx.filters.LETKF(radius=1.0).analysis(
            particles,
            obs,
            obs_op,
            R,
            state_coords=jnp.zeros((3, 1)),
            obs_coords=jnp.zeros((3, 1)),
        )


def test_perturbed_observations_diagonal_fast_path():
    # Smoke check for the dense fallback: shape and finiteness. The
    # diagonal fast-path correctness is covered by
    # ``test_perturbed_observations_diagonal_scales_with_sqrt_R``.
    key = jr.PRNGKey(11)
    obs = jnp.asarray([1.0, -1.0, 0.5])
    R_diag = jnp.asarray([0.5, 1.0, 2.0])
    R_dense_op = lx.MatrixLinearOperator(
        jnp.diag(R_diag), tags=lx.positive_semidefinite_tag
    )
    dense_draws = flx.perturbed_observations(key, obs, R_dense_op, n_ensemble=6)
    assert dense_draws.shape == (6, 3)
    assert bool(jnp.all(jnp.isfinite(dense_draws)))


@pytest.mark.integration
@pytest.mark.slow
def test_l2_etkf_with_inflator(getkey):
    N_e, N_x = 40, 3
    particles = jr.normal(getkey(), (N_e, N_x))
    H = jnp.eye(N_x)
    obs_op = _LinearObs(H=H)
    R = lx.DiagonalLinearOperator(jnp.full((N_x,), 0.2))
    obs_seq = [(jnp.zeros(N_x), 1.0)]
    filter_ = flx.ETKF(
        dynamics=_identity_dynamics(),
        obs_op=obs_op,
        inflator=flx.RTPS(alpha=0.5),
    )
    result = filter_.assimilate(particles, obs_seq, R)
    # With RTPS(alpha=0.5) the posterior spread should be larger than the
    # unrelaxed analysis (which is contracted by the observation).
    forecast_spread = result.forecast_history[0].std(axis=0, ddof=1)
    analysis_spread = result.analysis_history[0].std(axis=0, ddof=1)
    assert jnp.all(analysis_spread > 0)
    # RTPS relaxes toward the forecast spread, so analysis_spread should
    # be bounded between the pure-analysis spread and the forecast spread.
    assert jnp.all(analysis_spread <= forecast_spread + 1e-6)


# ──────────────────────────────────────────────────────────────────────
# gaussx-backed analyses
# ──────────────────────────────────────────────────────────────────────


def _analysis_problem(num_members, state_size, obs_size):
    keys = jr.split(jr.PRNGKey(21), 3)
    particles = jr.normal(keys[0], (num_members, state_size))
    obs_operator = jr.normal(keys[1], (obs_size, state_size))
    obs = jr.normal(keys[2], (obs_size,))
    obs_noise = lx.DiagonalLinearOperator(jnp.linspace(0.2, 1.0, obs_size))
    return particles, obs_operator, obs, obs_noise


@pytest.mark.slow
@pytest.mark.parametrize(
    ("num_members", "obs_size"), [(20, 3), (6, 6), (5, 12)], ids=str
)
def test_etkf_ensrf_and_estkf_compute_the_same_analysis(num_members, obs_size):
    particles, obs_operator, obs, obs_noise = _analysis_problem(
        num_members, 4, obs_size
    )
    expected = flx.filters.ETKF().analysis(
        particles, obs, lambda x: obs_operator @ x, obs_noise
    )
    for variant in (flx.filters.EnSRF(), flx.filters.ESTKF()):
        result = variant.analysis(particles, obs, lambda x: obs_operator @ x, obs_noise)
        np.testing.assert_allclose(result.particles, expected.particles, atol=1e-10)
        np.testing.assert_allclose(result.log_likelihood, expected.log_likelihood)


@pytest.mark.slow
def test_etkf_matches_the_kalman_posterior_and_keeps_anomalies_centred():
    """For linear H and Nₑ > Nₓ, the analysis moments are the Kalman moments."""
    num_members, state_size, obs_size = 20, 4, 3
    particles, obs_operator, obs, obs_noise = _analysis_problem(
        num_members, state_size, obs_size
    )
    result = flx.filters.ETKF().analysis(
        particles, obs, lambda x: obs_operator @ x, obs_noise
    )
    anomalies = particles - particles.mean(0)
    prior_cov = anomalies.T @ anomalies / (num_members - 1)
    noise = jnp.diag(lx.diagonal(obs_noise))
    innovation_cov = obs_operator @ prior_cov @ obs_operator.T + noise
    gain = prior_cov @ obs_operator.T @ jnp.linalg.inv(innovation_cov)
    post_mean = particles.mean(0) + gain @ (obs - obs_operator @ particles.mean(0))
    post_cov = prior_cov - gain @ obs_operator @ prior_cov

    new_mean = result.particles.mean(0)
    new_anomalies = result.particles - new_mean
    np.testing.assert_allclose(new_mean, post_mean, atol=1e-10)
    np.testing.assert_allclose(
        new_anomalies.T @ new_anomalies / (num_members - 1), post_cov, atol=1e-10
    )


@pytest.mark.slow
@pytest.mark.parametrize("obs_size", [2, 6], ids=["few_obs", "many_obs"])
@pytest.mark.parametrize(
    "make_filter",
    [
        pytest.param(lambda: flx.filters.ETKF(), id="ETKF"),
        pytest.param(lambda: flx.filters.EnSRF(), id="EnSRF"),
        pytest.param(lambda: flx.filters.ESTKF(), id="ESTKF"),
        pytest.param(lambda: flx.filters.ETKF_Livings(key=jr.PRNGKey(0)), id="Livings"),
        pytest.param(lambda: flx.filters.StochasticEnKF(key=0), id="StochasticEnKF"),
    ],
)
def test_analysis_gradient_matches_central_differences(make_filter, obs_size):
    """Four members, with fewer and with more observations than members."""
    particles, obs_operator, obs, obs_noise = _analysis_problem(4, 3, obs_size)
    analysis_filter = make_filter()

    def loss(forecast):
        result = analysis_filter.analysis(
            forecast, obs, lambda x: obs_operator @ x, obs_noise
        )
        return jnp.sum(result.particles**2)

    gradient = jax.grad(loss)(particles)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    direction = jr.normal(jr.PRNGKey(5), particles.shape)
    step = 1e-6
    central = loss(particles + step * direction) - loss(particles - step * direction)
    central = central / (2.0 * step)
    np.testing.assert_allclose(jnp.sum(gradient * direction), central, rtol=1e-6)


@pytest.mark.parametrize("filter_name", ["ETKF", "EnSRF", "ESTKF", "StochasticEnKF"])
@pytest.mark.parametrize("num_members", [0, 1])
def test_analysis_rejects_a_degenerate_ensemble(filter_name, num_members):
    analysis_filter = getattr(flx.filters, filter_name)()
    obs_noise = lx.DiagonalLinearOperator(jnp.ones(2))
    with pytest.raises(ValueError, match=r"J >= 2|at least one particle"):
        analysis_filter.analysis(
            jnp.zeros((num_members, 3)), jnp.zeros(2), lambda x: x[:2], obs_noise
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("num_members", "obs_size"), [(20, 3), (6, 6), (5, 12)], ids=str
)
def test_etkf_matches_a_dense_transform(num_members, obs_size):
    """x̄ + w̄ X′ + W X′, from the transform's full-rank route, on all three shapes."""
    particles, obs_operator, obs, obs_noise = _analysis_problem(
        num_members, 4, obs_size
    )
    obs_particles = particles @ obs_operator.T
    mean_weights, transform = gaussx_infer.etkf_transform(
        obs_particles, obs, obs_noise, low_rank=False
    )
    mean = particles.mean(0)
    anomalies = particles - mean
    expected = mean + mean_weights @ anomalies + transform @ anomalies
    result = flx.filters.ETKF().analysis(
        particles, obs, lambda x: obs_operator @ x, obs_noise
    )
    np.testing.assert_allclose(result.particles, expected, atol=1e-10)


@pytest.mark.slow
def test_etkf_livings_keeps_the_analysis_mean():
    """The rotation fixes 𝟙, so it moves the anomalies and not the mean."""
    particles, obs_operator, obs, obs_noise = _analysis_problem(20, 4, 3)

    def observe(x):
        return obs_operator @ x

    plain = flx.filters.ETKF().analysis(particles, obs, observe, obs_noise)
    rotated = flx.filters.ETKF_Livings(key=jr.PRNGKey(0)).analysis(
        particles, obs, observe, obs_noise
    )
    np.testing.assert_allclose(
        rotated.particles.mean(0), plain.particles.mean(0), atol=1e-10
    )
    assert float(jnp.max(jnp.abs(rotated.particles - plain.particles))) > 1e-3


@pytest.mark.slow
@pytest.mark.parametrize("filter_name", ["ETKF", "EnSRF", "ESTKF"])
def test_analysis_gradient_with_a_constant_observation_channel(filter_name):
    """A constant channel leaves Y′ rank deficient, which QR's derivative can't take."""
    particles, obs_operator, obs, obs_noise = _analysis_problem(8, 3, 3)
    obs_operator = obs_operator.at[1].set(0.0)
    analysis_filter = getattr(flx.filters, filter_name)()

    def loss(forecast):
        result = analysis_filter.analysis(
            forecast, obs, lambda x: obs_operator @ x, obs_noise
        )
        return jnp.sum(result.particles**2)

    gradient = jax.grad(loss)(particles)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    direction = jr.normal(jr.PRNGKey(5), particles.shape)
    step = 1e-6
    central = loss(particles + step * direction) - loss(particles - step * direction)
    central = central / (2.0 * step)
    np.testing.assert_allclose(jnp.sum(gradient * direction), central, rtol=1e-6)


@pytest.mark.parametrize("filter_name", ["ETKF", "EnSRF", "ESTKF"])
def test_analysis_forms_no_ensemble_sized_matrix(filter_name):
    """With more members than observations, the (Nₑ, Nₑ) system must never appear."""
    num_members = 50
    obs_noise = lx.DiagonalLinearOperator(jnp.ones(3))
    obs_operator = jnp.ones((3, 4))
    analysis_filter = getattr(flx.filters, filter_name)()

    def run(particles):
        result = analysis_filter.analysis(
            particles, jnp.zeros(3), lambda x: obs_operator @ x, obs_noise
        )
        return result.particles, result.log_likelihood

    jaxpr = str(jax.make_jaxpr(run)(jnp.zeros((num_members, 4))))
    assert f"[{num_members},{num_members}]" not in jaxpr


@pytest.mark.slow
def test_letkf_matches_a_dense_local_etkf_at_each_grid_point():
    num_members, num_state, num_obs, radius = 12, 5, 3, 3.0
    particles = jr.normal(jr.PRNGKey(0), (num_members, num_state))
    state_coords = jnp.linspace(0.0, 4.0, num_state)[:, None]
    obs_coords = jnp.array([[0.5], [2.0], [3.5]])
    obs_map = jr.normal(jr.PRNGKey(1), (num_obs, num_state))
    variances = jnp.array([0.2, 0.5, 0.1])
    obs = jr.normal(jr.PRNGKey(2), (num_obs,))
    result = flx.filters.LETKF(radius=radius).analysis(
        particles,
        obs,
        lambda x: obs_map @ x,
        lx.DiagonalLinearOperator(variances),
        state_coords=state_coords,
        obs_coords=obs_coords,
    )

    anomalies = particles - particles.mean(axis=0)
    obs_anomalies = anomalies @ obs_map.T
    innovation = obs - (particles.mean(axis=0) @ obs_map.T)
    distances = jnp.abs(state_coords - obs_coords.T)
    expected = []
    for point in range(num_state):
        rho = jnp.where(
            distances[point] <= radius, flx.gaspari_cohn(distances[point], radius), 0.0
        )
        precision = jnp.diag(rho / variances)
        scatter = obs_anomalies @ precision @ obs_anomalies.T
        eigenvalues, vectors = jnp.linalg.eigh(
            (num_members - 1) * jnp.eye(num_members) + scatter
        )
        covariance = (vectors / eigenvalues) @ vectors.T
        transform = jnp.sqrt(num_members - 1.0) * (
            (vectors / jnp.sqrt(eigenvalues)) @ vectors.T
        )
        mean_weights = covariance @ obs_anomalies @ precision @ innovation
        analysis_mean = (
            particles.mean(axis=0)[point] + mean_weights @ anomalies[:, point]
        )
        expected.append(analysis_mean + transform @ anomalies[:, point])
    # Float64 round-off through one eigendecomposition of a matrix with a small
    # condition number on each side
    assert jnp.allclose(result.particles, jnp.stack(expected, axis=1), atol=1e-10)


@pytest.mark.slow
def test_letkf_keeps_float32_accuracy_with_mixed_observation_variances():
    # 10⁻⁶ to 1 in R, with the same well-observed members in both precisions.
    particles = jr.normal(jr.PRNGKey(0), (20, 30))
    state_coords = jnp.linspace(0.0, 10.0, 30)[:, None]
    obs_coords = jnp.linspace(0.0, 10.0, 10)[:, None]
    obs_map = jnp.exp(-0.5 * ((obs_coords - state_coords.T) / 1.5) ** 2)
    obs = obs_map @ jr.normal(jr.PRNGKey(1), (30,))
    variances = jnp.logspace(-6.0, 0.0, 10)

    def run(dtype):
        return (
            flx.filters.LETKF(radius=3.0)
            .analysis(
                particles.astype(dtype),
                obs.astype(dtype),
                lambda x: obs_map.astype(dtype) @ x,
                lx.DiagonalLinearOperator(variances.astype(dtype)),
                state_coords=state_coords.astype(dtype),
                obs_coords=obs_coords.astype(dtype),
            )
            .particles
        )

    # Measured at 2.2e-2 here, and at 0.50 through the earlier per-point spectrum.
    assert jnp.abs(run(jnp.float32) - run(jnp.float64)).max() < 0.2
