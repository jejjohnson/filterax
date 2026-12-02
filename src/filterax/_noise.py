"""Noise models built on `AbstractNoise`.

`SolverErrorNoise` adds the time-stepping covariance an ODE filter estimates to a
forecast's model error, so the part of the forecast error that comes from the step
size is estimated rather than tuned by hand.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float, Int, PRNGKeyArray

from filterax._protocols import AbstractNoise


class SolverErrorNoise(AbstractNoise, strict=True):
    """Model error plus an ODE solver's time-stepping covariance.

        Σ = Σ_η + E₀ Σ_ξ E₀ᵀ,   E₀ Σ_ξ E₀ᵀ = L_s L_sᵀ

    An ODE filter (``integrix.march.ODEFilter``) carries a Gaussian over
    ξ = [x; ẋ; …; x⁽q⁾], and E₀ picks x out of it, so E₀ Σ_ξ E₀ᵀ is the solver's
    covariance of the forecast state: its estimate of the error that the step size
    leaves. The two parts are independent, so `covariance` adds them and `sample`
    adds a draw of each. The solver's part covers the time-stepping error only, not
    the model's structural error, so it is added to Σ_η, never substituted for it:
    a consumer that keeps only the solver's part is overconfident.

    Attributes:
        model_error: The noise model of the model error Σ_η, on the state x.
        solver_factor: A factor L_s of the solver's covariance of x,
            E₀ Σ_ξ E₀ᵀ = L_s L_sᵀ, with one row per entry of x and any number of
            columns, so a singular covariance needs no Cholesky factor.

    Examples:
        Unit model error plus a solver variance of 0.25 on each entry:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import filterax as flx
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(2))
        ...     def sample(self, key, shape):
        ...         return jr.normal(key, (*shape, 2))
        >>> noise = flx.SolverErrorNoise(UnitNoise(), 0.5 * jnp.eye(2))
        >>> bool(jnp.allclose(noise.covariance().as_matrix(), 1.25 * jnp.eye(2)))
        True
        >>> noise.sample(jr.key(0), (100,)).shape
        (100, 2)
    """

    model_error: AbstractNoise
    solver_factor: Float[Array, "N K"]

    @classmethod
    def from_ode_solution(
        cls,
        model_error: AbstractNoise,
        solution: Any,
        step: int | Int[Array, ""] | None = None,
    ) -> SolverErrorNoise:
        """The solver's covariance of x at one step of an ODE filter's solution.

            L_s = σ E₀ L                (dense)
            L_s = σ ‖e₀ᵀ L‖ I           (isotropic)
            L_s = ⊕_d σ_d ‖e₀ᵀ L_d‖     (blockdiag)

        Args:
            model_error: The noise model of the model error Σ_η; its size is the
                size of x.
            solution: An ``integrix.march.ODEFilterState``: one step (the final
                state of ``run``, say), or every step saved with
                ``SaveAt(steps=True)`` and passed through ``ODEFilter.solution``.
                filterax reads its arrays and imports nothing from integrix.
            step: The step count n of the forecast time t₀ + n h, for a solution
                that holds every step; ``None`` for a solution of one step.

        Returns:
            The noise model at that step.

        Raises:
            ValueError: If ``step`` is missing for a solution of every step, or
                given for a solution of one.

        Examples:
            The solver's covariance after ten steps of ẋ = −x:

            >>> import diffrax as dfx
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import lineax as lx
            >>> import filterax as flx
            >>> from integrix.march import ODEFilter, run
            >>> class Quiet(flx.AbstractNoise):
            ...     def covariance(self):
            ...         return lx.DiagonalLinearOperator(1e-6 * jnp.ones(1))
            ...     def sample(self, key, shape):
            ...         return 1e-3 * jr.normal(key, (*shape, 1))
            >>> solver = ODEFilter(num_derivatives=2)
            >>> final = run(solver, lambda t, x, args: -x, 0.0, jnp.ones(1), 0.5, 10)
            >>> noise = flx.SolverErrorNoise.from_ode_solution(Quiet(), final)
            >>> noise.solver_factor.shape
            (1, 3)
        """
        state_size = model_error.covariance().in_size()
        stacked = solution.mean.ndim == 2
        if stacked and step is None:
            raise ValueError(
                "step is needed for a solution of every step: pass the step count "
                "of the forecast time."
            )
        if not stacked and step is not None:
            raise ValueError("step is only for a solution of every step.")
        mean_dtype = solution.mean.dtype
        chol, scale = solution.chol, jnp.asarray(solution.output_scale, mean_dtype)
        if stacked:
            # the saved step whose count is n
            matches = solution.num_steps == step
            position = jnp.argmax(matches)
            position = eqx.error_if(
                position, ~jnp.any(matches), "step must be a saved step"
            )
            chol, scale = chol[position], scale[position]

        if solution.structure == "dense":
            # σ E₀ L: the rows of x
            factor = scale * chol[:state_size]
        else:
            # ‖e₀ᵀ L_d‖: the standard deviation of x_d in units of σ_d
            first_row = chol[..., 0, :]
            norm = jnp.sqrt(einx.sum("... k -> ...", first_row**2))
            # σ ‖e₀ᵀ L‖ I, or σ_d ‖e₀ᵀ L_d‖ on the diagonal
            std = jnp.broadcast_to(scale * norm, (state_size,))
            factor = jnp.diag(std)
        return cls(model_error=model_error, solver_factor=factor)

    def covariance(self) -> lx.AbstractLinearOperator:
        """The covariance Σ = Σ_η + L_s L_sᵀ, as a lineax operator.

        Returns:
            The sum of the model error's operator and the solver's covariance,
            tagged positive semi-definite and symmetric.
        """
        # L_s L_sᵀ
        solver_cov = einx.dot(
            "row k, col k -> row col", self.solver_factor, self.solver_factor
        )
        solver_operator = lx.MatrixLinearOperator(
            solver_cov, lx.positive_semidefinite_tag
        )
        total = self.model_error.covariance() + solver_operator
        # a sum of two covariances is one, whatever the model error's tags say
        return lx.TaggedLinearOperator(
            total, (lx.symmetric_tag, lx.positive_semidefinite_tag)
        )

    def sample(
        self,
        key: PRNGKeyArray,
        shape: tuple[int, ...],
    ) -> Float[Array, "..."]:
        """Draw η + L_s z, with η from the model error and z ~ 𝒩(0, I) independent.

        Args:
            key: PRNG key.
            shape: The batch shape in front of the state's axis.

        Returns:
            Draws of shape ``(*shape, N)``.
        """
        model_key, solver_key = jr.split(key)
        model_draws = self.model_error.sample(model_key, shape)
        # z ~ 𝒩(0, I), one per column of L_s
        width = self.solver_factor.shape[1]
        standard = jr.normal(solver_key, (*shape, width), self.solver_factor.dtype)
        # L_s z
        solver_draws = einx.dot("... k, row k -> ... row", standard, self.solver_factor)
        return model_draws + solver_draws
