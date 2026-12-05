"""Tests for the localization tapers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import filterax as flx


def test_gaspari_cohn_compact_support():
    d = jnp.linspace(0.0, 3.0, 100)
    rho = np.asarray(flx.gaspari_cohn(d, radius=1.0))
    # Compact support at 2 * radius == 2.0
    assert np.all(rho[np.asarray(d) > 2.0] == 0.0)


def test_gaspari_cohn_at_zero_is_one():
    rho = float(flx.gaspari_cohn(jnp.zeros(()), radius=1.0))
    assert rho == pytest.approx(1.0, abs=1e-12)


def test_gaspari_cohn_continuity_at_branch_points():
    # Should be C^2; we check zeroth-order continuity at z = 1 and z = 2.
    eps = 1e-6
    for z in (1.0, 2.0):
        rho_lo = float(flx.gaspari_cohn(jnp.asarray(z - eps), radius=1.0))
        rho_hi = float(flx.gaspari_cohn(jnp.asarray(z + eps), radius=1.0))
        np.testing.assert_allclose(rho_lo, rho_hi, atol=1e-5)


def test_gaspari_cohn_monotone_decreasing():
    d = jnp.linspace(0.0, 1.5, 30)
    rho = np.asarray(flx.gaspari_cohn(d, radius=1.0))
    assert np.all(np.diff(rho) <= 1e-10)


def test_gaussian_taper_at_zero_is_one():
    val = float(flx.gaussian_taper(jnp.zeros(()), radius=1.0))
    assert val == pytest.approx(1.0)


def test_gaussian_taper_decay():
    d = jnp.asarray([0.0, 1.0, 2.0, 3.0])
    rho = np.asarray(flx.gaussian_taper(d, radius=1.0))
    expected = np.exp(-(np.asarray(d) ** 2) / 2.0)
    np.testing.assert_allclose(rho, expected, atol=1e-12)


def test_hard_cutoff_binary():
    d = jnp.asarray([0.0, 0.5, 1.0, 1.5])
    out = np.asarray(flx.hard_cutoff(d, radius=1.0))
    np.testing.assert_array_equal(out, np.asarray([1.0, 1.0, 1.0, 0.0]))


def test_localize_schur_product():
    cov = jnp.arange(12.0).reshape(3, 4)
    taper = jnp.ones((3, 4)) * 0.5
    np.testing.assert_allclose(
        np.asarray(flx.localize(cov, taper)), np.asarray(cov) * 0.5
    )


class TestLocalizationMatrix:
    """localization_matrix and the distance metrics."""

    @pytest.mark.slow
    def test_matches_gaspari_cohn_on_pairwise_distances(self):
        from filterax import euclidean_distance, gaspari_cohn, localization_matrix

        coords = jnp.linspace(0.0, 3.0, 5)[:, None]
        rho = localization_matrix(coords, coords, radius=1.0)
        expected = gaspari_cohn(euclidean_distance(coords, coords), radius=1.0)
        assert jnp.allclose(rho, expected)

    @pytest.mark.slow
    def test_unit_diagonal_and_compact_support(self):
        from filterax import localization_matrix

        coords = jnp.arange(4.0)[:, None]
        rho = localization_matrix(coords, coords, radius=1.0)
        assert jnp.allclose(jnp.diag(rho), 1.0)
        # |d| >= 2r is exactly zero (points 0 and 3 are 3 apart).
        assert rho[0, 3] == 0.0

    def test_haversine_metric_antipodal(self):
        from filterax import haversine_distance

        pole_n = jnp.array([[jnp.pi / 2, 0.0]])
        pole_s = jnp.array([[-jnp.pi / 2, 0.0]])
        d = haversine_distance(pole_n, pole_s, radius=1.0)
        assert jnp.allclose(d, jnp.pi, atol=1e-6)


@pytest.mark.parametrize("taper", [flx.gaussian_taper, flx.soar_taper])
def test_taper_is_zero_with_zero_slopes_beyond_the_floating_point_range(taper):
    distance = jnp.asarray(1e30, dtype=jnp.float32)
    radius = jnp.asarray(1e-10, dtype=jnp.float32)
    assert taper(distance, radius) == 0.0
    slopes = jax.grad(taper, argnums=(0, 1))(distance, radius)
    assert all(slope == 0.0 for slope in slopes)


def test_gaspari_cohn_is_never_negative_in_float32():
    # filterax#182: the second branch rounded to about -1.2e-6 near the edge of
    # the support before kernellib clamped the taper at zero.
    scaled = jnp.linspace(1.5, 2.0, 20_001, dtype=jnp.float32)
    weights = flx.gaspari_cohn(scaled, jnp.float32(1.0))
    assert weights.dtype == jnp.float32
    assert float(weights.min()) >= 0.0


class TestDistances:
    """euclidean_distance (filterax's own) and haversine_distance (on geophysix)."""

    def test_euclidean_matches_the_norm_of_the_difference(self):
        a = jnp.array([[0.0, 0.0], [1.0, 2.0], [-3.0, 0.5]])
        b = jnp.array([[3.0, 4.0], [1.0, 2.0]])
        expected = np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None], axis=-1)
        np.testing.assert_allclose(
            np.asarray(flx.euclidean_distance(a, b)), expected, rtol=1e-12
        )

    def test_euclidean_self_distance_has_an_exact_zero_diagonal(self):
        a = jnp.array([[0.1, 0.2, 0.3], [1e3, -2e3, 3e3], [1e-8, 2e-8, 3e-8]])
        assert jnp.all(jnp.diag(flx.euclidean_distance(a, a)) == 0.0)

    def test_euclidean_gradient_is_finite_at_coincident_points(self):
        a = jnp.array([[0.0, 1.0], [2.0, 3.0]])
        slope = jax.grad(lambda p: flx.euclidean_distance(p, p).sum())(a)
        assert jnp.all(jnp.isfinite(slope))

    def test_empty_sets_give_empty_matrices(self):
        points = jnp.zeros((3, 2))
        assert flx.euclidean_distance(jnp.zeros((0, 2)), points).shape == (0, 3)
        assert flx.haversine_distance(jnp.zeros((0, 2)), points).shape == (0, 3)

    def test_haversine_rows_are_latitude_then_longitude_in_radians(self):
        # a quarter circle along a meridian, then along the equator
        origin = jnp.zeros((1, 2))
        north = jnp.array([[jnp.pi / 2, 0.0]])
        east = jnp.array([[0.0, jnp.pi / 2]])
        for other in (north, east):
            d = flx.haversine_distance(origin, other, radius=1.0)
            np.testing.assert_allclose(np.asarray(d), np.pi / 2, rtol=1e-12)

    def test_haversine_coincident_antipodal_and_polar_pairs(self):
        latitude = jnp.array([-1.2, -0.3, 0.0, 0.4, 1.1])
        longitude = jnp.array([-3.0, -1.0, 0.0, 2.0, 3.1])
        points = jnp.stack([latitude, longitude], axis=-1)
        same = jnp.diag(flx.haversine_distance(points, points, radius=1.0))
        assert jnp.all(same == 0.0)
        antipodes = jnp.stack([-latitude, longitude + jnp.pi], axis=-1)
        opposite = jnp.diag(flx.haversine_distance(points, antipodes, radius=1.0))
        np.testing.assert_allclose(np.asarray(opposite), np.pi, rtol=1e-12)
        pole = jnp.array([[jnp.pi / 2, 0.7]])
        from_pole = flx.haversine_distance(pole, points, radius=1.0)[0]
        np.testing.assert_allclose(
            np.asarray(from_pole), np.pi / 2 - np.asarray(latitude), rtol=1e-12
        )

    def test_haversine_default_radius_is_the_mean_earth_radius_in_metres(self):
        origin = jnp.zeros((1, 2))
        east = jnp.array([[0.0, jnp.pi / 2]])
        d = flx.haversine_distance(origin, east)
        np.testing.assert_allclose(
            np.asarray(d), 6_371_008.771415059 * np.pi / 2, rtol=1e-12
        )

    def test_haversine_gradient_is_finite_at_coincident_points(self):
        points = jnp.array([[0.2, 0.3], [-0.5, 1.0]])
        slope = jax.grad(lambda p: flx.haversine_distance(p, p, radius=1.0).sum())(
            points
        )
        assert jnp.all(jnp.isfinite(slope))

    def test_haversine_keeps_float32_and_runs_under_jit(self):
        points = jnp.array([[0.2, 0.3], [-0.5, 1.0]], dtype=jnp.float32)
        d = jax.jit(flx.haversine_distance)(points, points)
        assert d.dtype == jnp.float32
        assert d.shape == (2, 2)
