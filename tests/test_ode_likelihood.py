"""``KalmanSmoother.from_ode_solution``: the likelihood of data given an ODE (#219).

An integrix ``ODEFilter`` smoother leaves its posterior over ξ = [x; ẋ; …; x⁽q⁾] as
a backward Gauss-Markov chain; read from the last observed step to the first, it
is the prior of data at some of its steps (Fenrir, Tronarp, Bosch and Hennig 2022).
probdiffeq 0.9.3's ``loss_lml_timeseries`` is the oracle for data at every step, a
dense Gaussian conditional for the smoothed marginals, and the closed-form solution
of a linear ODE for the limit h → 0. integrix and probdiffeq are test dependencies;
filterax reads the solution's arrays and imports neither. x64 is on for the whole
suite (``conftest.py``).
"""

from __future__ import annotations

import diffrax as dfx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from integrix.march import ODEFilter, run
from jax.scipy.stats import multivariate_normal

import filterax as flx


Q = 3
X0 = jnp.array([1.0, 1.0, 1.0])
# y = x + ε: H picks x from ξ = [x; ẋ; ẍ; x⃛]
H = jnp.eye(3, 3 * (Q + 1))


def _lorenz63(t, x, rho):
    sigma, beta = 10.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


def _posterior(rhs, x0, step, num_steps, args=None, **options):
    solver = ODEFilter(num_derivatives=Q, strategy="smoother", **options)
    states = run(
        solver, rhs, 0.0, x0, step, num_steps, args=args, saveat=dfx.SaveAt(steps=True)
    )
    return solver.solution(states)


def _log_likelihood(solution, steps, observations, obs_var):
    obs_noise = obs_var * jnp.eye(observations.shape[1])
    smoother = flx.KalmanSmoother.from_ode_solution(solution, steps, H, obs_noise)
    return smoother.smooth(observations).log_likelihood


# --- the probdiffeq oracle ---


def _probdiffeq_log_likelihood(calibration, step, num_steps, observations, obs_std):
    """probdiffeq's log p(y_0:K) with data at every grid point, t₀ included."""
    pdq = pytest.importorskip("probdiffeq.probdiffeq")
    ivpsolve = pytest.importorskip("probdiffeq.ivpsolve")
    ode = pdq.ode(
        lambda y, *, t: _lorenz63(t, y, 28.0), jacobian=pdq.jacobian_materialize()
    )
    tcoeffs, _ = pdq.jetexpand_ode_unroll(num=Q)(ode, [X0], t=0.0)
    ssm = pdq.state_space_model_dense()
    prior = ssm.prior_wiener_integrated(tcoeffs, output_scale=jnp.ones(3))
    make_solver = {
        "none": pdq.solver,
        # probdiffeq's default divides σ̂ by √N; integrix keeps the plain estimate
        "mle": lambda **kw: pdq.solver_mle(
            **kw, correct_asymptotic_underconfidence=False
        ),
        "dynamic": pdq.solver_dynamic,
    }[calibration]
    solver = make_solver(
        constraint=ssm.constraint_ode_ts1(ode),
        strategy=pdq.strategy_smoother_fixedinterval(),
    )
    grid = jnp.linspace(0.0, step * num_steps, num_steps + 1)
    solution = ivpsolve.solve_fixed_grid(solver=solver)(prior, grid=grid)
    loss = pdq.loss_lml_timeseries(average_pdfs=False)
    std = obs_std * jnp.ones_like(observations)
    return loss(observations, posterior=solution.solution_full.posterior, std=std)


@pytest.mark.integration
@pytest.mark.parametrize("calibration", ["none", "mle", "dynamic"])
def test_matches_probdiffeq_on_lorenz63(calibration):
    step, num_steps, obs_std = 0.01, 40, 0.1
    noise = jr.normal(jr.key(1), (num_steps + 1, 3))
    solution = _posterior(_lorenz63, X0, step, num_steps, 28.0, calibration=calibration)
    observations = jnp.concatenate([X0[None], solution.mean[:, :3]]) + obs_std * noise
    reference = _probdiffeq_log_likelihood(
        calibration, step, num_steps, observations, obs_std
    )
    # x(t₀) = x₀ exactly, so probdiffeq's datum at t₀ adds log 𝒩(y₀; x₀, σ² I)
    first = multivariate_normal.logpdf(observations[0], X0, obs_std**2 * jnp.eye(3))
    ours = _log_likelihood(
        solution, jnp.arange(1, num_steps + 1), observations[1:], obs_std**2
    )
    assert jnp.allclose(ours, reference - first, rtol=1e-8, atol=0.0)


# --- composing the chain between observed steps ---


@pytest.mark.slow
def test_observing_some_steps_equals_masking_the_others():
    """The composed chain equals the full chain with the other steps unobserved."""
    num_steps = 30
    solution = _posterior(_lorenz63, X0, 0.01, num_steps, 28.0)
    steps = jnp.array([3, 10, 11, 24, 30])
    observations = solution.mean[steps - 1, :3] + 0.1 * jr.normal(jr.key(2), (5, 3))
    obs_noise = 0.01 * jnp.eye(3)

    some = flx.KalmanSmoother.from_ode_solution(solution, steps, H, obs_noise)
    composed = some.smooth(observations)
    every = flx.KalmanSmoother.from_ode_solution(
        solution, jnp.arange(1, num_steps + 1), H, obs_noise
    )
    padded = jnp.full((num_steps, 3), jnp.nan).at[steps - 1].set(observations)
    mask = jnp.zeros((num_steps, 3), bool).at[steps - 1].set(True)
    full = every.smooth(padded, mask)

    assert jnp.allclose(composed.log_likelihood, full.log_likelihood, rtol=1e-10)
    assert jnp.allclose(
        composed.smoothed_means, full.smoothed_means[steps - 1], atol=1e-8
    )


def _chain_joint(solution, positions):
    """Mean and covariance of ξ at ``positions`` from the backward chain, densely."""
    size = solution.mean.shape[1]
    variance = solution.output_scale**2
    positions = [int(p) for p in positions]
    last = positions[-1]
    # ξ_last ~ 𝒩(μ, σ² L Lᵀ)
    means = {last: solution.mean[last]}
    cross = {(last, last): variance[last] * solution.chol[last] @ solution.chol[last].T}
    order = [last]
    for k in range(last, 0, -1):
        gain, offset = solution.gain[k], solution.offset[k]
        noise = variance[k] * solution.chol_backward[k] @ solution.chol_backward[k].T
        # ξ_k−1 = G_k ξ_k + b_k + e_k
        means[k - 1] = gain @ means[k] + offset
        for j in order:
            cross[(k - 1, j)] = gain @ cross[(k, j)]
            cross[(j, k - 1)] = cross[(k - 1, j)].T
        cross[(k - 1, k - 1)] = gain @ cross[(k, k)] @ gain.T + noise
        order.append(k - 1)
    mean = jnp.concatenate([means[p] for p in positions])
    cov = jnp.block([[cross[(i, j)] for j in positions] for i in positions])
    assert cov.shape == (size * len(positions),) * 2
    return mean, cov


@pytest.mark.slow
def test_smoothed_marginals_match_the_dense_conditional():
    """The pseudo-inverse RTS pass over singular covariances is the exact one."""
    num_steps = 20
    solution = _posterior(_lorenz63, X0, 0.02, num_steps, 28.0)
    steps = jnp.array([4, 9, 15, 20])
    obs_var = 0.04
    observations = solution.mean[steps - 1, :3] + 0.2 * jr.normal(jr.key(3), (4, 3))

    mean, cov = _chain_joint(solution, steps - 1)
    stacked_obs = jnp.kron(jnp.eye(4), H)
    obs_cov = stacked_obs @ cov @ stacked_obs.T + obs_var * jnp.eye(12)
    gain = jnp.linalg.solve(obs_cov, stacked_obs @ cov).T
    posterior_mean = mean + gain @ (observations.reshape(-1) - stacked_obs @ mean)
    posterior_cov = cov - gain @ stacked_obs @ cov
    log_likelihood = multivariate_normal.logpdf(
        observations.reshape(-1), stacked_obs @ mean, obs_cov
    )

    result = flx.KalmanSmoother.from_ode_solution(
        solution, steps, H, obs_var * jnp.eye(3)
    ).smooth(observations)
    size = 3 * (Q + 1)
    scale = jnp.max(jnp.abs(posterior_cov))
    assert jnp.allclose(result.log_likelihood, log_likelihood, rtol=1e-10)
    for j in range(4):
        block = slice(j * size, (j + 1) * size)
        assert jnp.allclose(
            result.smoothed_means[j], posterior_mean[block], rtol=1e-8, atol=1e-8
        )
        assert jnp.allclose(
            result.smoothed_covs[j],
            posterior_cov[block, block],
            atol=1e-8 * scale,
        )


# --- the limit of small steps ---


@pytest.mark.slow
def test_linear_ode_approaches_the_exact_likelihood():
    """ẋ = A x is deterministic, so log p(y) = ∑_j log 𝒩(y_j; e^{A t_j} x₀, σ² I).

    The ODE filter's likelihood adds its own step error to σ² I and moves its
    means by the step error, so it converges to the exact one as h shrinks.
    """
    rate = jnp.array([[-0.5, 2.0], [-2.0, -0.5]])
    x0 = jnp.array([1.0, 0.0])
    obs_var = 1e-4
    final_time, num_obs = 2.0, 8
    times = jnp.linspace(0.0, final_time, num_obs + 1)[1:]
    exact = jnp.stack([jax.scipy.linalg.expm(rate * t) @ x0 for t in times])
    observations = exact + jnp.sqrt(obs_var) * jr.normal(jr.key(4), exact.shape)
    reference = jnp.sum(
        jax.vmap(lambda y, m: multivariate_normal.logpdf(y, m, obs_var * jnp.eye(2)))(
            observations, exact
        )
    )

    def error(num_steps):
        solution = _posterior(
            lambda t, x, args: rate @ x, x0, final_time / num_steps, num_steps
        )
        steps = jnp.arange(1, num_obs + 1) * (num_steps // num_obs)
        smoother = flx.KalmanSmoother.from_ode_solution(
            solution, steps, jnp.eye(2, 2 * (Q + 1)), obs_var * jnp.eye(2)
        )
        return jnp.abs(smoother.smooth(observations).log_likelihood - reference)

    coarse, fine = error(16), error(64)
    # measured: 1.3e-3 at h = 1/8 and 3.9e-6 at h = 1/32, about 2⁻⁴ per halving
    assert fine < coarse / 100
    assert fine < 1e-5


# --- gradients, jit and validation ---


@pytest.mark.slow
def test_grad_with_respect_to_the_parameter_matches_finite_differences():
    steps = jnp.arange(5, 41, 5)
    observations = _posterior(_lorenz63, X0, 0.01, 40, 28.0).mean[steps - 1, :3]
    observations = observations + 0.1 * jr.normal(jr.key(5), observations.shape)

    def log_likelihood(rho):
        solution = _posterior(_lorenz63, X0, 0.01, 40, rho)
        return _log_likelihood(solution, steps, observations, 0.01)

    rho, delta = jnp.asarray(28.3), 1e-5
    grad = jax.grad(log_likelihood)(rho)
    central = (log_likelihood(rho + delta) - log_likelihood(rho - delta)) / (2 * delta)
    assert jnp.isfinite(grad)
    assert jnp.allclose(grad, central, rtol=1e-6)


@pytest.mark.slow
def test_jit_matches_eager():
    solution = _posterior(_lorenz63, X0, 0.01, 20, 28.0)
    steps = jnp.array([5, 10, 20])
    observations = solution.mean[steps - 1, :3] + 0.05

    eager = _log_likelihood(solution, steps, observations, 0.01)
    jitted = jax.jit(_log_likelihood)(solution, steps, observations, 0.01)
    assert jnp.allclose(eager, jitted, rtol=1e-12)


@pytest.mark.slow
def test_time_varying_observation_model_follows_time_order():
    """Stacked H_j and Σ_ε,j are given in time order, as the observations are."""
    solution = _posterior(_lorenz63, X0, 0.01, 20, 28.0)
    steps = jnp.array([5, 12, 20])
    # observe x₁ at step 5, x₂ at 12 and x₃ at 20
    obs_model = jnp.stack([H[i : i + 1] for i in range(3)])
    obs_noise = jnp.array([[[0.01]], [[0.02]], [[0.03]]])
    observations = jnp.stack([solution.mean[s - 1, i] for i, s in enumerate(steps)])
    observations = observations[:, None] + 0.1

    stacked = flx.KalmanSmoother.from_ode_solution(
        solution, steps, obs_model, obs_noise
    ).smooth(observations)
    # the same data as three full observations, two entries of each masked
    full = flx.KalmanSmoother.from_ode_solution(
        solution, steps, H, jnp.diag(jnp.array([0.01, 0.02, 0.03]))
    )
    padded = jnp.zeros((3, 3)).at[jnp.arange(3), jnp.arange(3)].set(observations[:, 0])
    masked = full.smooth(padded, jnp.eye(3, dtype=bool))
    assert jnp.allclose(stacked.log_likelihood, masked.log_likelihood, rtol=1e-10)


@pytest.mark.slow
def test_rejects_a_filter_a_factorised_form_and_one_step():
    steps = jnp.array([5])
    obs_noise = 0.01 * jnp.eye(3)
    filtered = ODEFilter(num_derivatives=Q)
    states = run(
        filtered, _lorenz63, 0.0, X0, 0.01, 5, args=28.0, saveat=dfx.SaveAt(steps=True)
    )
    with pytest.raises(ValueError, match="no backward chain"):
        flx.KalmanSmoother.from_ode_solution(
            filtered.solution(states), steps, H, obs_noise
        )
    with pytest.raises(ValueError, match="'dense' covariance"):
        flx.KalmanSmoother.from_ode_solution(
            _posterior(
                _lorenz63,
                X0,
                0.01,
                5,
                28.0,
                linearisation="ek0",
                covariance="isotropic",
            ),
            steps,
            H,
            obs_noise,
        )
    final = run(filtered, _lorenz63, 0.0, X0, 0.01, 5, args=28.0)
    with pytest.raises(ValueError, match="every step"):
        flx.KalmanSmoother.from_ode_solution(final, steps, H, obs_noise)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("steps", "match"),
    [
        (jnp.array([5, 25]), "every observed step must be a saved step"),
        (jnp.array([10, 5]), "steps must increase"),
    ],
)
def test_rejects_steps_outside_the_solution(steps, match):
    solution = _posterior(_lorenz63, X0, 0.01, 20, 28.0)
    with pytest.raises(Exception, match=match):
        flx.KalmanSmoother.from_ode_solution(solution, steps, H, jnp.eye(3))


# --- the parameter gate ---


@pytest.mark.slow
@pytest.mark.integration
def test_recovers_rho_of_lorenz63_inside_its_laplace_interval():
    """ρ = 28 sits inside ρ̂ ± 1.96 se at the nominal 95 % rate over seeds.

    The data come from a classical solve at tight tolerance; the ODE filter's
    step is fine enough that its own error is far below the data noise. With
    40 seeds at 95 %, the count inside is Binomial(40, 0.95); the test accepts
    34 or more, which a calibrated interval fails with probability below 1 %.
    """
    step, num_steps, obs_std = 0.01, 100, 0.5
    steps = jnp.arange(10, num_steps + 1, 10)
    times = step * steps
    truth = dfx.diffeqsolve(
        dfx.ODETerm(_lorenz63),
        dfx.Tsit5(),
        0.0,
        float(times[-1]),
        1e-3,
        X0,
        args=28.0,
        saveat=dfx.SaveAt(ts=times),
        stepsize_controller=dfx.PIDController(rtol=1e-12, atol=1e-12),
        max_steps=100_000,
    ).ys

    def log_likelihood(rho, observations):
        solution = _posterior(_lorenz63, X0, step, num_steps, rho)
        return _log_likelihood(solution, steps, observations, obs_std**2)

    # compiled once, for every seed
    slope = jax.jit(jax.grad(log_likelihood))
    curvature = jax.jit(jax.grad(jax.grad(log_likelihood)))
    inside = 0
    num_seeds = 40
    for seed in range(num_seeds):
        observations = truth + obs_std * jr.normal(jr.key(seed), truth.shape)
        # Newton on log p(y ∣ ρ) from the truth, then se = √(−1 / ∂²_ρ log p)
        rho = jnp.asarray(28.0)
        for _ in range(6):
            rho = rho - slope(rho, observations) / curvature(rho, observations)
        std_error = jnp.sqrt(-1.0 / curvature(rho, observations))
        inside += int(jnp.abs(rho - 28.0) <= 1.96 * std_error)
    assert inside >= 34
