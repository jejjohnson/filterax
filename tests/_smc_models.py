"""Shared state-space models for the SMC tests.

The AR(1) model is the oracle of the design page (§5): xₜ = ρ xₜ₋₁ + ηₜ,
yₜ = xₜ + εₜ, ηₜ ~ 𝒩(0, 1), εₜ ~ 𝒩(0, 0.5²), x₀ ~ 𝒩(0, 1), T = 100,
data from ``jax.random.key(0)``; its exact log-evidence is −147.5667.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float

import filterax as flx
import filterax.smc as smc


AR1_RHO = 0.9
AR1_OBS_STD = 0.5
AR1_STEPS = 100
AR1_LOG_EVIDENCE = -147.5667


class Linear(flx.AbstractDynamics):
    """xₜ = A xₜ₋₁."""

    matrix: Float[Array, "N_x N_x"]

    def __call__(self, state, t0, t1):
        return self.matrix @ state


class GaussianNoise(flx.AbstractNoise):
    """η ~ 𝒩(0, Σ) with a dense covariance."""

    cov: Float[Array, "N_x N_x"]

    def covariance(self):
        return lx.MatrixLinearOperator(self.cov, lx.positive_semidefinite_tag)

    def sample(self, key, shape):
        chol = jnp.linalg.cholesky(self.cov)
        z = jax.random.normal(key, (*shape, self.cov.shape[0]), dtype=self.cov.dtype)
        return z @ chol.T


def linear_gaussian_ssm(
    transition: Float[Array, "N_x N_x"],
    model_cov: Float[Array, "N_x N_x"],
    obs_matrix: Float[Array, "N_y N_x"],
    obs_cov: Float[Array, "N_y N_y"],
    init_mean: Float[Array, " N_x"],
    init_cov: Float[Array, "N_x N_x"],
) -> smc.StateSpaceModel:
    """A linear-Gaussian state-space model from its matrices."""
    return smc.StateSpaceModel(
        init=smc.GaussianInit(
            init_mean, lx.MatrixLinearOperator(init_cov, lx.positive_semidefinite_tag)
        ),
        transition=smc.AdditiveNoiseTransition(
            Linear(transition), GaussianNoise(model_cov)
        ),
        obs=smc.GaussianObs(
            lambda x: obs_matrix @ x,
            lx.MatrixLinearOperator(obs_cov, lx.positive_semidefinite_tag),
        ),
    )


def ar1_ssm(rho: float | Float[Array, ""] = AR1_RHO) -> smc.StateSpaceModel:
    """The scalar AR(1) model of the design page."""
    one = jnp.ones((1, 1))
    return linear_gaussian_ssm(
        rho * one, one, one, AR1_OBS_STD**2 * one, jnp.zeros(1), one
    )


def ar1_data(rho: float = AR1_RHO, steps: int = AR1_STEPS) -> Float[Array, "T 1"]:
    """Observations y₁:T of the AR(1) model, simulated from ``key(0)``."""
    key_init, key_model, key_obs = jax.random.split(jax.random.key(0), 3)
    x0 = jax.random.normal(key_init)
    model_noise = jax.random.normal(key_model, (steps,))

    def step(state, noise):
        state = rho * state + noise
        return state, state

    _, states = jax.lax.scan(step, x0, model_noise)
    obs = states + AR1_OBS_STD * jax.random.normal(key_obs, (steps,))
    return obs[:, None]


def ar1_log_evidence(rho: float, obs: Float[Array, "T 1"]) -> Float[Array, ""]:
    """log p(y₁:T) of the AR(1) model by a scalar Kalman filter."""

    def step(carry, y):
        mean, var, loglik = carry
        mean, var = rho * mean, rho**2 * var + 1.0
        innovation_var = var + AR1_OBS_STD**2
        loglik += jax.scipy.stats.norm.logpdf(y, mean, jnp.sqrt(innovation_var))
        gain = var / innovation_var
        return (mean + gain * (y - mean), (1 - gain) * var, loglik), None

    (_, _, loglik), _ = jax.lax.scan(step, (0.0, 1.0, 0.0), obs[:, 0])
    return loglik
