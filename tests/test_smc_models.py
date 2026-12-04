"""Tests for the state-space and Feynman–Kac models of `filterax.smc` (#227).

Oracles: the additive Gaussian transition's log-density equals SciPy's
multivariate normal; its draws have the right mean and covariance within
Monte Carlo error; a masked Gaussian likelihood equals the density of the
observed sub-vector; a Student-t likelihood tends to the Gaussian as ν grows.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _smc_models import GaussianNoise, Linear, ar1_ssm, linear_gaussian_ssm
from scipy import stats

import filterax.smc as smc


def _random_spd(key, size):
    factor = jax.random.normal(key, (size, size))
    return factor @ factor.T + size * jnp.eye(size)


@pytest.fixture
def linear_model():
    keys = jax.random.split(jax.random.key(0), 4)
    transition = 0.3 * jax.random.normal(keys[0], (3, 3))
    model_cov = _random_spd(keys[1], 3)
    obs_matrix = jax.random.normal(keys[2], (2, 3))
    obs_cov = _random_spd(keys[3], 2)
    return linear_gaussian_ssm(
        transition, model_cov, obs_matrix, obs_cov, jnp.zeros(3), jnp.eye(3)
    ), (transition, model_cov, obs_matrix, obs_cov)


class TestAdditiveNoiseTransition:
    def test_log_prob_matches_scipy(self, linear_model) -> None:
        ssm, (transition, model_cov, _, _) = linear_model
        state = jnp.array([0.5, -1.0, 2.0])
        next_state = jnp.array([1.0, 0.0, -0.5])
        value = ssm.transition.log_prob(next_state, state, 0.0, 1.0)
        expected = stats.multivariate_normal.logpdf(
            np.asarray(next_state),
            np.asarray(transition @ state),
            np.asarray(model_cov),
        )
        np.testing.assert_allclose(value, expected, rtol=1e-10)

    def test_draws_have_the_transition_moments(self, linear_model) -> None:
        ssm, (transition, model_cov, _, _) = linear_model
        state = jnp.array([0.5, -1.0, 2.0])
        keys = jax.random.split(jax.random.key(1), 20_000)
        draws = jax.vmap(lambda k: ssm.transition.sample(k, state, 0.0, 1.0))(keys)
        mean = transition @ state
        # mean within 4 standard errors of √(Σᵢᵢ / n)
        stderr = np.sqrt(np.diag(model_cov) / 20_000)
        np.testing.assert_array_less(np.abs(draws.mean(0) - mean), 4 * stderr)
        # sample covariance within 5 % of Σ_η (relative sd ≈ √(2/n) ≈ 1 %)
        np.testing.assert_allclose(
            np.cov(np.asarray(draws).T), model_cov, rtol=0.05, atol=0.05
        )

    def test_has_log_prob(self, linear_model) -> None:
        assert smc.has_log_prob(linear_model[0].transition)


class TestGaussianObs:
    def test_unmasked_matches_scipy(self, linear_model) -> None:
        ssm, (_, _, obs_matrix, obs_cov) = linear_model
        state = jnp.array([0.5, -1.0, 2.0])
        obs = jnp.array([0.3, 1.7])
        expected = stats.multivariate_normal.logpdf(
            np.asarray(obs), np.asarray(obs_matrix @ state), np.asarray(obs_cov)
        )
        np.testing.assert_allclose(ssm.obs.log_prob(obs, state), expected, rtol=1e-10)

    def test_every_entry_masked_gives_zero(self, linear_model) -> None:
        ssm, _ = linear_model
        value = ssm.obs.log_prob(jnp.ones(2), jnp.ones(3), mask=jnp.zeros(2, bool))
        np.testing.assert_allclose(value, 0.0, atol=1e-12)

    def test_a_subset_masked_is_the_marginal(self, linear_model) -> None:
        ssm, (_, _, obs_matrix, obs_cov) = linear_model
        state = jnp.array([0.5, -1.0, 2.0])
        obs = jnp.array([0.3, 1.7])
        value = ssm.obs.log_prob(obs, state, mask=jnp.array([False, True]))
        expected = stats.norm.logpdf(
            float(obs[1]), float((obs_matrix @ state)[1]), np.sqrt(float(obs_cov[1, 1]))
        )
        np.testing.assert_allclose(value, expected, rtol=1e-10)

    def test_diagonal_noise_masks_too(self) -> None:
        obs = smc.GaussianObs(
            lambda x: x, lx.DiagonalLinearOperator(jnp.array([1.0, 4.0]))
        )
        value = obs.log_prob(
            jnp.array([5.0, 1.0]), jnp.zeros(2), mask=jnp.array([False, True])
        )
        np.testing.assert_allclose(value, stats.norm.logpdf(1.0, 0.0, 2.0), rtol=1e-12)


def test_student_t_tends_to_the_gaussian() -> None:
    scale = jnp.array([0.5, 2.0])
    student = smc.StudentTObs(lambda x: x, scale, 1e6)
    gaussian = smc.GaussianObs(lambda x: x, lx.DiagonalLinearOperator(scale**2))
    state, obs = jnp.array([0.1, -0.4]), jnp.array([0.6, 1.5])
    np.testing.assert_allclose(
        student.log_prob(obs, state), gaussian.log_prob(obs, state), atol=1e-4
    )
    mask = jnp.array([True, False])
    np.testing.assert_allclose(
        student.log_prob(obs, state, mask=mask),
        gaussian.log_prob(obs, state, mask=mask),
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "likelihood",
    [
        smc.StudentTObs(lambda x: x, jnp.ones(2), 4.0),
        smc.GaussianObs(lambda x: x, lx.DiagonalLinearOperator(jnp.ones(2))),
        smc.GaussianObs(
            lambda x: x,
            lx.MatrixLinearOperator(jnp.eye(2), lx.positive_semidefinite_tag),
        ),
    ],
)
def test_nan_in_a_masked_entry_leaves_finite_gradients(likelihood) -> None:
    obs = jnp.array([jnp.nan, 1.0])
    mask = jnp.array([False, True])
    grad = jax.grad(lambda x: likelihood.log_prob(obs, x, mask=mask))(jnp.zeros(2))
    assert bool(jnp.isfinite(grad).all())
    np.testing.assert_allclose(grad[0], 0.0)


class TestFeynmanKac:
    def test_bootstrap_potential_is_the_likelihood(self, linear_model) -> None:
        ssm, _ = linear_model
        model = smc.bootstrap(ssm)
        previous, current, obs = jnp.ones(3), jnp.arange(3.0), jnp.array([0.2, -0.1])
        np.testing.assert_allclose(
            model.log_potential(1, previous, current, obs),
            ssm.obs.log_prob(obs, current),
        )
        np.testing.assert_allclose(model.log_lookahead(1, current, obs), 0.0)

    def test_transition_density_is_the_ssm_transition(self, linear_model) -> None:
        ssm, _ = linear_model
        model = smc.bootstrap(ssm)
        previous, current = jnp.ones(3), jnp.arange(3.0)
        np.testing.assert_allclose(
            model.log_transition_density(2, previous, current),
            ssm.transition.log_prob(current, previous, 1.0, 2.0),
        )

    def test_a_transition_without_log_prob_raises(self) -> None:
        class SampleOnly(smc.AbstractTransition):
            def sample(self, key, state, t0, t1):
                return state + jax.random.normal(key, state.shape)

        base = ar1_ssm()
        ssm = smc.StateSpaceModel(base.init, SampleOnly(), base.obs)
        model = smc.bootstrap(ssm)
        assert not smc.has_log_prob(ssm.transition)
        with pytest.raises(TypeError, match="log_prob"):
            model.log_transition_density(1, jnp.zeros(1), jnp.zeros(1))
        with pytest.raises(NotImplementedError, match="log_prob"):
            ssm.transition.log_prob(jnp.zeros(1), jnp.zeros(1), 0.0, 1.0)
        # the bootstrap filter itself never needs it
        x1 = model.kernel(jax.random.key(0), 1, jnp.zeros(1), jnp.zeros(1))
        assert x1.shape == (1,)

    def test_jit_and_vmap_over_particles_agree_with_a_loop(self, linear_model) -> None:
        model = smc.bootstrap(linear_model[0])
        keys = jax.random.split(jax.random.key(3), 64)
        previous = jax.random.normal(jax.random.key(4), (64, 3))
        obs = jnp.array([0.2, -0.1])

        def step(key, prev):
            current = model.kernel(key, 1, prev, obs)
            return current, model.log_potential(1, prev, current, obs)

        batched = jax.jit(jax.vmap(step))(keys, previous)
        looped = [step(k, p) for k, p in zip(keys, previous, strict=True)]
        np.testing.assert_allclose(batched[0], jnp.stack([c for c, _ in looped]))
        np.testing.assert_allclose(batched[1], jnp.stack([w for _, w in looped]))


class TestProtocols:
    @pytest.mark.parametrize(
        "cls",
        [
            smc.AbstractInitialDistribution,
            smc.AbstractTransition,
            smc.AbstractObsLikelihood,
            smc.AbstractFeynmanKac,
        ],
    )
    def test_abstract_classes_cannot_instantiate(self, cls) -> None:
        with pytest.raises(TypeError):
            cls()

    def test_concrete_classes_satisfy_their_protocols(self, linear_model) -> None:
        ssm, _ = linear_model
        assert isinstance(ssm, smc.AbstractStateSpaceModel)
        assert isinstance(ssm.init, smc.AbstractInitialDistribution)
        assert isinstance(ssm.transition, smc.AbstractTransition)
        assert isinstance(ssm.obs, smc.AbstractObsLikelihood)
        assert isinstance(smc.bootstrap(ssm), smc.AbstractFeynmanKac)
        assert isinstance(
            smc.StudentTObs(lambda x: x, 1.0, 3.0), smc.AbstractObsLikelihood
        )


def test_serialisation_round_trips(tmp_path) -> None:
    ssm = smc.StateSpaceModel(
        init=smc.GaussianInit(jnp.zeros(2), lx.DiagonalLinearOperator(jnp.ones(2))),
        transition=smc.AdditiveNoiseTransition(
            Linear(0.5 * jnp.eye(2)), GaussianNoise(jnp.eye(2))
        ),
        obs=smc.StudentTObs(lambda x: x, jnp.ones(2), 3.0),
    )
    history = smc.ParticleHistory(
        jnp.arange(24.0).reshape(3, 4, 2), jnp.zeros((3, 4)), jnp.zeros((3, 4), int)
    )
    zeros = lambda tree: jax.tree.map(
        lambda leaf: jnp.zeros_like(leaf) if eqx.is_array(leaf) else leaf, tree
    )
    for tree in [ssm, history]:
        like = zeros(tree)
        path = tmp_path / "tree.eqx"
        eqx.tree_serialise_leaves(path, tree)
        loaded = eqx.tree_deserialise_leaves(path, like)
        arrays = eqx.filter(tree, eqx.is_array)
        loaded_arrays = eqx.filter(loaded, eqx.is_array)
        for a, b in zip(
            jax.tree.leaves(arrays), jax.tree.leaves(loaded_arrays), strict=True
        ):
            np.testing.assert_array_equal(a, b)
