"""Resampling strategies and the triggers that decide when to resample.

The schemes themselves live in ``integrix.expect`` (decision D19); these
modules only carry the choice into a filter as a setting.
"""

from __future__ import annotations

import abc

import equinox as eqx
import integrix.expect as ie
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray


__all__ = [
    "AbstractResampler",
    "AbstractTrigger",
    "AlwaysResample",
    "ESSTrigger",
    "Multinomial",
    "Residual",
    "Stratified",
    "Systematic",
]


class AbstractResampler(eqx.Module, strict=True):
    """A resampling scheme: ancestor indices from unnormalised log-weights.

    Every scheme is unbiased, 𝔼[copies of e] = M W⁽ᵉ⁾ with W = softmax(log w).
    """

    @abc.abstractmethod
    def __call__(
        self,
        key: PRNGKeyArray,
        log_weights: Float[Array, " N_e"],
        num_samples: int,
    ) -> Int[Array, " num_samples"]:
        """Draw ``num_samples`` ancestor indices."""


class Systematic(AbstractResampler, strict=True):
    """Systematic resampling, aᵐ = F⁻¹((m − 1 + U)/M), the default.

    Wraps `integrix.expect.resample_systematic`.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> Systematic()(jax.random.key(0), jnp.zeros(3), 3).tolist()
        [0, 1, 2]
    """

    def __call__(
        self,
        key: PRNGKeyArray,
        log_weights: Float[Array, " N_e"],
        num_samples: int,
    ) -> Int[Array, " num_samples"]:
        """Draw ancestors with one shared uniform."""
        return ie.resample_systematic(key, log_weights, num_samples)


class Stratified(AbstractResampler, strict=True):
    """Stratified resampling, one uniform per stratum.

    Wraps `integrix.expect.resample_stratified`.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> Stratified()(jax.random.key(0), jnp.zeros(3), 3).shape
        (3,)
    """

    def __call__(
        self,
        key: PRNGKeyArray,
        log_weights: Float[Array, " N_e"],
        num_samples: int,
    ) -> Int[Array, " num_samples"]:
        """Draw ancestors with one uniform per stratum."""
        return ie.resample_stratified(key, log_weights, num_samples)


class Multinomial(AbstractResampler, strict=True):
    """Multinomial resampling, i.i.d. draws from Cat(W).

    Wraps `integrix.expect.resample_multinomial`.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> Multinomial()(jax.random.key(0), jnp.zeros(3), 3).shape
        (3,)
    """

    def __call__(
        self,
        key: PRNGKeyArray,
        log_weights: Float[Array, " N_e"],
        num_samples: int,
    ) -> Int[Array, " num_samples"]:
        """Draw i.i.d. ancestors."""
        return ie.resample_multinomial(key, log_weights, num_samples)


class Residual(AbstractResampler, strict=True):
    """Residual resampling, ⌊M W⁽ᵉ⁾⌋ copies then multinomial residuals.

    Wraps `integrix.expect.resample_residual`.

    Examples:
        >>> import jax, jax.numpy as jnp
        >>> Residual()(jax.random.key(0), jnp.zeros(3), 3).shape
        (3,)
    """

    def __call__(
        self,
        key: PRNGKeyArray,
        log_weights: Float[Array, " N_e"],
        num_samples: int,
    ) -> Int[Array, " num_samples"]:
        """Draw ancestors with deterministic copies first."""
        return ie.resample_residual(key, log_weights, num_samples)


class AbstractTrigger(eqx.Module, strict=True):
    """Decides from the current log-weights whether to resample."""

    @abc.abstractmethod
    def __call__(self, log_weights: Float[Array, " N_e"]) -> Bool[Array, ""]:
        """True to resample."""


class ESSTrigger(AbstractTrigger, strict=True):
    """Resample when ESS < κ N_𝓔, ESS = (∑ₑ w⁽ᵉ⁾)² / ∑ₑ (w⁽ᵉ⁾)².

    Attributes:
        threshold: The fraction κ ∈ (0, 1] of the particle count; a value
            above 1 resamples at every step.

    Examples:
        >>> import jax.numpy as jnp
        >>> bool(ESSTrigger(0.5)(jnp.zeros(4)))
        False
        >>> bool(ESSTrigger(0.5)(jnp.array([0.0, -50.0, -50.0, -50.0])))
        True
    """

    threshold: float = 0.5

    def __check_init__(self) -> None:
        """The threshold is positive."""
        if not self.threshold > 0:
            raise ValueError(f"'threshold' must be positive, got {self.threshold}")

    def __call__(self, log_weights: Float[Array, " N_e"]) -> Bool[Array, ""]:
        """ESS < κ N_𝓔."""
        ess = ie.effective_sample_size(log_weights)
        return ess < self.threshold * log_weights.shape[0]


class AlwaysResample(AbstractTrigger, strict=True):
    """Resample at every step.

    Examples:
        >>> import jax.numpy as jnp
        >>> bool(AlwaysResample()(jnp.zeros(4)))
        True
    """

    def __call__(self, log_weights: Float[Array, " N_e"]) -> Bool[Array, ""]:
        """Always True."""
        del log_weights
        return jnp.asarray(True)
