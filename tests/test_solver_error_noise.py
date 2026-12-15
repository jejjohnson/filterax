"""``SolverErrorNoise``: model error plus an ODE solver's step covariance (#220).

The covariance must be the dense sum Σ_η + E₀ Σ_ξ E₀ᵀ, the samples must have that
covariance, and ``from_ode_solution`` must read E₀ Σ_ξ E₀ᵀ off an integrix
``ODEFilter`` solution in each of its covariance forms. x64 is on for the whole
suite (``conftest.py``).
"""

from __future__ import annotations

import diffrax as dfx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from integrix.march import ODEFilter, run
from jaxtyping import Array, Float

import filterax as flx


class DiagonalNoise(flx.AbstractNoise):
    variance: Float[Array, " N"]

    def covariance(self) -> lx.AbstractLinearOperator:
        return lx.DiagonalLinearOperator(self.variance)

    def sample(self, key, shape):
        draws = jr.normal(key, (*shape, self.variance.shape[0]), self.variance.dtype)
        return jnp.sqrt(self.variance) * draws


def _lorenz63(t, x, args):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    return jnp.stack(
        [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
    )


MODEL_ERROR = DiagonalNoise(jnp.array([0.1, 0.2, 0.3]))
# a rank-two solver factor, so the solver's covariance is singular
FACTOR = jnp.array([[0.5, 0.0], [0.2, 0.4], [-0.3, 0.1]])


def test_covariance_is_the_dense_sum():
    noise = flx.SolverErrorNoise(MODEL_ERROR, FACTOR)
    expected = jnp.diag(MODEL_ERROR.variance) + FACTOR @ FACTOR.T
    covariance = noise.covariance()
    assert jnp.allclose(covariance.as_matrix(), expected, rtol=0.0, atol=1e-12)
    assert lx.is_positive_semidefinite(covariance)


def test_sample_covariance_matches_within_its_sampling_error():
    """Each entry of the sample covariance sits within 5 standard errors.

    For Gaussian draws the sample covariance S_ij over n draws has variance
    (Σ_ij² + Σ_ii Σ_jj) / n; 5 standard errors over 9 entries leave a chance
    below 1e-5 of a false failure.
    """
    noise = flx.SolverErrorNoise(MODEL_ERROR, FACTOR)
    num_draws = 100_000
    draws = noise.sample(jr.key(0), (num_draws,))
    assert draws.shape == (num_draws, 3)
    expected = noise.covariance().as_matrix()
    sample_cov = draws.T @ draws / num_draws
    diagonal = jnp.diag(expected)
    std_error = jnp.sqrt((expected**2 + jnp.outer(diagonal, diagonal)) / num_draws)
    assert jnp.all(jnp.abs(sample_cov - expected) < 5 * std_error)
    assert jnp.all(jnp.abs(jnp.mean(draws, axis=0)) < 5 * jnp.sqrt(diagonal / 1e5))


def test_sample_keeps_the_batch_shape():
    noise = flx.SolverErrorNoise(MODEL_ERROR, FACTOR)
    assert noise.sample(jr.key(1), (4, 5)).shape == (4, 5, 3)
    assert noise.sample(jr.key(1), ()).shape == (3,)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"linearisation": "ek0", "covariance": "isotropic"},
        pytest.param(
            {"linearisation": "diagonal_ek1", "covariance": "blockdiag"},
            marks=pytest.mark.slow,
        ),
    ],
    ids=["dense", "isotropic", "blockdiag"],
)
def test_from_ode_solution_reads_the_covariance_of_x(options):
    solver = ODEFilter(num_derivatives=3, **options)
    states = run(
        solver,
        _lorenz63,
        0.0,
        jnp.ones(3),
        0.01,
        30,
        saveat=dfx.SaveAt(steps=True),
    )
    solution = solver.solution(states)
    noise = flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, solution, step=20)
    # E₀ Σ_ξ E₀ᵀ: the x block of the dense covariance at step 20
    solver_cov = solution.cov[19][:3, :3]
    expected = jnp.diag(MODEL_ERROR.variance) + solver_cov
    scale = jnp.max(jnp.abs(solver_cov))
    assert jnp.allclose(noise.covariance().as_matrix(), expected, atol=1e-12 * scale)


def test_from_ode_solution_takes_the_final_state_alone():
    solver = ODEFilter(num_derivatives=3)
    final = run(solver, _lorenz63, 0.0, jnp.ones(3), 0.01, 30)
    every = solver.solution(
        run(
            solver, _lorenz63, 0.0, jnp.ones(3), 0.01, 30, saveat=dfx.SaveAt(steps=True)
        )
    )
    alone = flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, final)
    picked = flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, every, step=30)
    assert jnp.allclose(alone.solver_factor, picked.solver_factor, rtol=1e-12)
    assert jnp.all(jnp.diag(alone.covariance().as_matrix()) > MODEL_ERROR.variance)


@pytest.mark.slow
def test_from_ode_solution_validates_the_step():
    solver = ODEFilter(num_derivatives=2)
    final = run(solver, _lorenz63, 0.0, jnp.ones(3), 0.01, 10)
    every = run(
        solver, _lorenz63, 0.0, jnp.ones(3), 0.01, 10, saveat=dfx.SaveAt(steps=True)
    )
    with pytest.raises(ValueError, match="step is needed"):
        flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, every)
    with pytest.raises(ValueError, match="only for a solution of every step"):
        flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, final, step=10)
    with pytest.raises(Exception, match="step must be a saved step"):
        flx.SolverErrorNoise.from_ode_solution(MODEL_ERROR, every, step=11)


def test_jit_and_grad_through_the_factor():
    def total_variance(factor):
        noise = flx.SolverErrorNoise(MODEL_ERROR, factor)
        return jnp.trace(noise.covariance().as_matrix())

    # tr(Σ_η + L Lᵀ) has gradient 2 L
    grad = jax.jit(jax.grad(total_variance))(FACTOR)
    assert jnp.allclose(grad, 2 * FACTOR)
