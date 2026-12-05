"""Parametric Kalman filters, which carry one Gaussian 𝒩(μ_x, Σ_x), not an ensemble.

They sit beside the ensemble filters as linear-Gaussian baselines, as the ground truth
of twin experiments and as square-root references, without leaving filterax.

`SquareRootKF` wraps `gaussx_infer.parallel_kalman_filter` with ``square_root=True``,
which
carries a factor L_x with Σ_x = L_x L_xᵀ through the scan, so every covariance stays
positive semi-definite under rounding (Yaghoobi et al. 2022). `KalmanSmoother` is the
exact counterpart of the ensemble smoothers: the Kalman filter and the
Rauch-Tung-Striebel smoother over irregular observation times, through
`gaussx_infer.kalman_filter` and `gaussx_infer.rts_smoother`.
"""

from __future__ import annotations

import math
from typing import Any

import einx
import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int


class SquareRootKF(eqx.Module, strict=True):
    """Square-root Kalman filter for a time-invariant linear-Gaussian model.

        x_t = F x_t−1 + η_t,   η_t ~ 𝒩(0, Σ_η)
        y_t = H x_t + ε_t,     ε_t ~ 𝒩(0, Σ_ε)

    with x₀ ~ 𝒩(μ_x,0, Σ_x,0) and t = 1, …, T. Both the prediction and the update are
    written on factors L_x with Σ_x = L_x L_xᵀ, so every covariance is positive
    semi-definite by construction. The filter is `gaussx_infer.parallel_kalman_filter`
    with
    ``square_root=True``, an associative scan over time at O(log T (D_x² D_y + D_x³))
    depth on parallel hardware; the class adds the stored model and a result type of
    its own. The factors stay inside gaussx, and the result reports L_x L_xᵀ.

    It matches the covariance form to rounding in float64 on a well-conditioned model.
    In float32 it stays closer to a float64 reference than the covariance form under
    strong conditioning, and stays positive definite where the covariance form does
    not. For a time-varying model, pass stacked arrays to
    `gaussx_infer.parallel_kalman_filter` directly.

    Attributes:
        transition: Linear dynamics F, as a matrix or a lineax operator.
        obs_model: Observation operator H.
        process_noise: Model-error covariance Σ_η.
        obs_noise: Observation-error covariance Σ_ε.

    Examples:
        A random walk observed four times:

        >>> import jax.numpy as jnp
        >>> from filterax.filters import SquareRootKF
        >>> filter_ = SquareRootKF(
        ...     transition=jnp.eye(1),
        ...     obs_model=jnp.eye(1),
        ...     process_noise=0.1 * jnp.eye(1),
        ...     obs_noise=0.5 * jnp.eye(1),
        ... )
        >>> observations = jnp.array([[1.0], [1.2], [0.9], [1.1]])
        >>> result = filter_.filter(observations, jnp.zeros(1), jnp.eye(1))
        >>> result.filtered_means.shape, result.filtered_covs.shape
        ((4, 1), (4, 1, 1))

        The filtered variance never exceeds the predicted one:

        >>> filtered = result.filtered_covs[:, 0, 0]
        >>> bool(jnp.all(filtered <= result.predicted_covs[:, 0, 0]))
        True

    References:
        Yaghoobi, Corenflos, Hassan & Särkkä (2022), *Parallel square-root
        statistical linear regression for inference in nonlinear state space
        models*, arXiv:2207.00426.
    """

    transition: Float[Array, "N N"] | lx.AbstractLinearOperator
    obs_model: Float[Array, "M N"] | lx.AbstractLinearOperator
    process_noise: Float[Array, "N N"] | lx.AbstractLinearOperator
    obs_noise: Float[Array, "M M"] | lx.AbstractLinearOperator

    def filter(
        self,
        observations: Float[Array, "T M"],
        init_mean: Float[Array, " N"],
        init_cov: Float[Array, "N N"],
    ) -> "SquareRootFilterResult":
        """Run the square-root Kalman filter over the observations.

        Args:
            observations: Observations y_1:T, one row per step.
            init_mean: Prior mean μ_x,0 of x₀, one transition before y_1.
            init_cov: Prior covariance Σ_x,0 of x₀.

        Returns:
            The filtered and predicted moments at every step and the log-likelihood
            log p(y_1:T).
        """
        # μ_x,t|t, Σ_x,t|t = L_x,t|t L_x,t|tᵀ, through the factor scan
        state = gaussx_infer.parallel_kalman_filter(
            self.transition,
            self.obs_model,
            self.process_noise,
            self.obs_noise,
            observations,
            init_mean,
            init_cov,
            square_root=True,
        )
        return SquareRootFilterResult(
            filtered_means=state.filtered_means,
            filtered_covs=state.filtered_covs,
            predicted_means=state.predicted_means,
            predicted_covs=state.predicted_covs,
            log_likelihood=state.log_likelihood,
        )


class SquareRootFilterResult(eqx.Module, strict=True):
    """Output of `SquareRootKF.filter`, the moments of x_t at every step.

    It mirrors `gaussx_infer.FilterState`, so that callers do not depend on gaussx's
    internals: the filtered and predicted moments along a leading time axis, and the
    log-likelihood of the whole sequence.

    Attributes:
        filtered_means: Filtered means μ_x,t|t for t = 1, …, T.
        filtered_covs: Filtered covariances Σ_x,t|t.
        predicted_means: Predicted means μ_x,t|t−1, before each update.
        predicted_covs: Predicted covariances Σ_x,t|t−1.
        log_likelihood: Log-likelihood log p(y_1:T).
    """

    filtered_means: Float[Array, "T N"]
    filtered_covs: Float[Array, "T N N"]
    predicted_means: Float[Array, "T N"]
    predicted_covs: Float[Array, "T N N"]
    log_likelihood: Float[Array, ""]


class KalmanSmoothingResult(eqx.Module, strict=True):
    """Output of `KalmanSmoother.smooth`, the marginals of x_k at every time.

    The Gaussian marginals of the state at every observation time, filtered on the
    past and smoothed on the whole record, along a leading time axis. Covariances
    across times are not kept.

    Attributes:
        filtered_means: Filtered means μ_x,k|k for k = 1, …, T.
        filtered_covs: Filtered covariances Σ_x,k|k.
        smoothed_means: Smoothed means μ_x,k|T.
        smoothed_covs: Smoothed covariances Σ_x,k|T.
        log_likelihood: Log-likelihood log p(y_1:T) of the observed entries; masked
            entries do not contribute.
    """

    filtered_means: Float[Array, "T N"]
    filtered_covs: Float[Array, "T N N"]
    smoothed_means: Float[Array, "T N"]
    smoothed_covs: Float[Array, "T N N"]
    log_likelihood: Float[Array, ""]


class KalmanSmoother(eqx.Module, strict=True):
    """Exact Kalman filter and Rauch-Tung-Striebel smoother over irregular times.

        x_k = F_k x_k−1 + c_k + η_k,   η_k ~ 𝒩(0, Σ_η,k)
        y_k = H_k x_k + ε_k,           ε_k ~ 𝒩(0, Σ_ε,k)

    The linear-Gaussian counterpart of `filterax.EnKS` and `filterax.EnsembleRTS`: a
    state observed at the times t_1 < … < t_T evolves as a Gauss-Markov process between
    them, with x_1 ~ 𝒩(μ_x, Σ_x) at the first observation time, and `smooth` returns
    the exact marginals p(x_k ∣ y_1:k) and p(x_k ∣ y_1:T). F_k and Σ_η,k span the
    actual gap t_k − t_k−1, so irregular times need no regridding; `from_sde`
    builds them from a gaussx SDE kernel, and `from_ode_solution` from an ODE filter's
    posterior, for the likelihood of an ODE's parameters. The filter and smoother are
    `gaussx_infer.kalman_filter` and `gaussx_infer.rts_smoother`; the class adds the
    prior at the
    first observation, the exact treatment of masked entries and their share of the
    log-likelihood.

    Unlike `SquareRootKF`, whose prior sits one transition before the first
    observation, the prior here is the state at t_1, so there are T − 1 transitions for
    T observation times. The cost is O(T (D_x³ + D_y³)), sequential in T.

    Algorithm:
        1. Prepend F_1 = I and Σ_η,1 = 0, so that gaussx's predict-then-update filter
           observes x_1 under the prior 𝒩(μ_x, Σ_x) itself.
        2. Make masked entries inert, with a zero row of H_k, unit variance in Σ_ε,k
           and a zero datum, which equals deleting them; a time with every entry
           masked only predicts.
        3. Subtract the mean without data, d_1 = μ_x and d_k = F_k d_k−1 + c_k,
           which leaves a model with no offset, and add it back at the end.
        4. Filter forward with `gaussx_infer.kalman_filter`.
        5. Smooth backward with `gaussx_infer.rts_smoother`,
           μ_x,k|T = μ_x,k|k + G_smooth,k (μ_x,k+1|T − μ_x,k+1|k), with the smoother
           gain G_smooth,k = Σ_x,k|k F_k+1ᵀ Σ_x,k+1|k⁻¹.

    Attributes:
        transition: Linear dynamics F_k from t_k−1 to t_k, stacked over the T − 1
            gaps, or one matrix for every gap.
        process_noise: Model-error covariance Σ_η,k, in the shapes of
            ``transition``.
        obs_model: Observation operator H_k, stacked over the T times, or one matrix
            for every time.
        obs_noise: Observation-error covariance Σ_ε,k, in the shapes of
            ``obs_model``.
        init_mean: Prior mean μ_x of x_1.
        init_cov: Prior covariance Σ_x of x_1.
        offset: Offset c_k in x_k = F_k x_k−1 + c_k + η_k, stacked over the gaps or
            one vector for every gap; ``None`` is zero.
        reverse: Whether the chain runs from the last time to the first, as
            `from_ode_solution` builds it: the prior is then the state at t_T, the
            stacked fields run from t_T back to t_1, the filtered marginals
            condition on y_k:T, and `smooth` still takes and returns everything in
            time order. The smoother gain then uses the pseudo-inverse of
            Σ_x,k+1|k, which the singular covariances of an ODE posterior need.

    Raises:
        ValueError: If a model field is neither one matrix nor a stack of them, or
            ``offset`` neither one vector nor a stack of them.

    Examples:
        A random walk observed at three times, the middle one missing;
        the smoother fills the gap from both neighbours:

        >>> import jax.numpy as jnp
        >>> from filterax import KalmanSmoother
        >>> smoother = KalmanSmoother(
        ...     transition=jnp.eye(1),
        ...     process_noise=jnp.eye(1),
        ...     obs_model=jnp.eye(1),
        ...     obs_noise=0.01 * jnp.eye(1),
        ...     init_mean=jnp.zeros(1),
        ...     init_cov=jnp.eye(1),
        ... )
        >>> obs = jnp.array([[1.0], [jnp.nan], [3.0]])
        >>> mask = jnp.array([[True], [False], [True]])
        >>> result = smoother.smooth(obs, mask)
        >>> result.smoothed_means.shape
        (3, 1)
        >>> bool(jnp.isclose(result.smoothed_means[1, 0], 2.0, atol=0.05))
        True

        A vector where a matrix belongs is rejected:

        >>> KalmanSmoother(
        ...     transition=jnp.ones(1),
        ...     process_noise=jnp.eye(1),
        ...     obs_model=jnp.eye(1),
        ...     obs_noise=jnp.eye(1),
        ...     init_mean=jnp.zeros(1),
        ...     init_cov=jnp.eye(1),
        ... )  # doctest: +NORMALIZE_WHITESPACE
        Traceback (most recent call last):
        ...
        ValueError: transition must be one matrix or a (T, …) stack of them;
        got 1 dimensions.

    References:
        Rauch, Tung & Striebel (1965), AIAA Journal 3(8), 1445–1450.
        Särkkä (2013), Bayesian Filtering and Smoothing, ch. 8.
    """

    transition: Float[Array, "*G N N"]
    process_noise: Float[Array, "*G N N"]
    obs_model: Float[Array, "*T M N"]
    obs_noise: Float[Array, "*T M M"]
    init_mean: Float[Array, " N"]
    init_cov: Float[Array, "N N"]
    offset: Float[Array, "*G N"] | None = None
    reverse: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        for name in ("transition", "process_noise", "obs_model", "obs_noise"):
            ndim = getattr(self, name).ndim
            if ndim not in (2, 3):
                raise ValueError(
                    f"{name} must be one matrix or a (T, …) stack of them; "
                    f"got {ndim} dimensions."
                )
        if self.offset is not None and self.offset.ndim not in (1, 2):
            raise ValueError(
                "offset must be one vector or a (T − 1, N) stack of them; "
                f"got {self.offset.ndim} dimensions."
            )

    @classmethod
    def from_sde(
        cls,
        sde: gaussx_infer.SDEKernel,
        times: Float[Array, " T"],
        obs_model: Float[Array, "*T M N"],
        obs_noise: Float[Array, "*T M M"],
        init_mean: Float[Array, " N"] | None = None,
    ) -> KalmanSmoother:
        """Discretise a gaussx SDE kernel over the gaps between the times.

            F_k = exp(F_c Δt_k),   Σ_η,k = Σ_x,∞ − F_k Σ_x,∞ F_kᵀ,   Δt_k = t_k − t_k−1

        where F_c is the drift of the SDE and Σ_x,∞ its stationary covariance, which is
        also the prior covariance Σ_x of x_1.

        Args:
            sde: A gaussx SDE kernel, such as `gaussx_infer.MaternSDE`.
            times: Observation times t_1 < … < t_T.
            obs_model: Observation operator H_k on the SDE state, stacked over the
                times or one matrix for all.
            obs_noise: Observation-error covariance Σ_ε,k, stacked or one matrix.
            init_mean: Prior mean μ_x of x_1; ``None`` is zero.

        Returns:
            The smoother for those times.

        Raises:
            ValueError: If the SDE has no stationary covariance.

        Examples:
            An Ornstein-Uhlenbeck process at three uneven times:

            >>> import gaussx_infer
            >>> import gaussx_linalg
            >>> import jax.numpy as jnp
            >>> from filterax import KalmanSmoother
            >>> sde = gaussx_infer.MaternSDE(
            ...     variance=jnp.asarray(0.64), lengthscale=jnp.asarray(1.5), order=0
            ... )
            >>> smoother = KalmanSmoother.from_sde(
            ...     sde, jnp.array([0.0, 0.4, 1.5]), jnp.ones((1, 1)), 0.1 * jnp.eye(1)
            ... )
            >>> smoother.transition.shape, smoother.init_cov.shape
            ((2, 1, 1), (1, 1))
            >>> bool(jnp.allclose(smoother.init_cov, 0.64))
            True
        """
        # Δt_k = t_k − t_{k−1}
        gaps = jnp.diff(times)
        # F_k = exp(F_c Δt_k), Σ_η,k = Σ_x,∞ − F_k Σ_x,∞ F_kᵀ
        transition, process_noise = sde.discretise_sequence(gaps)
        # Σ_x = Σ_x,∞
        init_cov = sde.sde_params().P_inf
        if init_cov is None:
            raise ValueError(
                f"{type(sde).__name__}.sde_params() reports P_inf=None (no "
                "stationary covariance), so from_sde cannot set the prior."
            )
        if init_mean is None:
            init_mean = jnp.zeros(init_cov.shape[0], init_cov.dtype)
        return cls(
            transition=transition,
            process_noise=process_noise,
            obs_model=obs_model,
            obs_noise=obs_noise,
            init_mean=init_mean,
            init_cov=init_cov,
        )

    @classmethod
    def from_ode_solution(
        cls,
        solution: Any,
        steps: Int[Array, " T"],
        obs_model: Float[Array, "*T M N"],
        obs_noise: Float[Array, "*T M M"],
    ) -> KalmanSmoother:
        """An ODE filter's posterior as the prior of data at some of its steps.

            p(ξ_k−1 ∣ ξ_k) = 𝒩(G_k ξ_k + b_k, Σ_b,k),   y_j = H_j ξ(t_j) + ε_j

        An ODE filter's smoother (``integrix.march.ODEFilter`` with
        ``strategy="smoother"``) leaves its posterior over the state ξ = [x; ẋ; …; x⁽q⁾]
        as a Gauss-Markov chain run backwards in time, one conditional per step. Read
        from the last observed step to the first, the chain is a linear-Gaussian
        state-space model, and `smooth` returns log p(y_1:T ∣ θ), the likelihood of
        the data given whatever θ the ODE depends on, with the solver's error inside
        it: a coarse step widens the likelihood instead of biasing it (Tronarp, Bosch
        and Hennig 2022).

        Algorithm:
            1. Take the prior of the last observed step from the posterior's
               marginal there, 𝒩(μ_ξ, σ² L Lᵀ).
            2. Compose the backward conditionals between two observed steps into
               one, G = G_k G', b = G_k b' + b_k, Σ = G_k Σ' G_kᵀ + Σ_b,k.
            3. Return a smoother with ``reverse=True`` that runs that chain from the
               last observed step to the first, with the offsets b.

        Args:
            solution: The posterior at every step, ``ODEFilter.solution(states)``
                of a ``strategy="smoother"`` march saved with
                ``SaveAt(steps=True)``, in the ``"dense"`` covariance. filterax
                reads its arrays and imports nothing from integrix.
            steps: The step counts n_j at which y_j was observed, so that
                t_j = t₀ + n_j h; increasing, and each a saved step.
            obs_model: Observation operator H_j on ξ, stacked over the T observed
                steps or one matrix for all.
            obs_noise: Observation-error covariance Σ_ε,j, stacked or one matrix.

        Returns:
            The smoother for those steps, with ``reverse=True``: `smooth` takes the
            observations in time order and returns its marginals in time order.

        Raises:
            ValueError: If ``solution`` holds one step, carries no backward chain or
                factors its covariance other than densely.

        Examples:
            ẋ = −x observed twice, at steps 5 and 10:

            >>> import diffrax as dfx
            >>> import jax.numpy as jnp
            >>> from filterax import KalmanSmoother
            >>> from integrix.march import ODEFilter, run
            >>> solver = ODEFilter(num_derivatives=2, strategy="smoother")
            >>> states = run(
            ...     solver, lambda t, x, args: -x, 0.0, jnp.ones(1), 0.1, 10,
            ...     saveat=dfx.SaveAt(steps=True),
            ... )
            >>> smoother = KalmanSmoother.from_ode_solution(
            ...     solver.solution(states),
            ...     jnp.array([5, 10]),
            ...     jnp.array([[1.0, 0.0, 0.0]]),
            ...     0.01 * jnp.eye(1),
            ... )
            >>> result = smoother.smooth(jnp.array([[0.6], [0.37]]))
            >>> result.smoothed_means.shape, result.log_likelihood.shape
            ((2, 3), ())

        References:
            Tronarp, Bosch & Hennig (2022), Fenrir: physics-enhanced regression for
            initial value problems, ICML, PMLR 162, 21776–21794.
        """
        if solution.mean.ndim != 2:
            raise ValueError(
                "solution must hold every step: march with SaveAt(steps=True)."
            )
        if solution.gain is None:
            raise ValueError(
                "solution carries no backward chain: march it with "
                "ODEFilter(strategy='smoother')."
            )
        if solution.structure != "dense":
            raise ValueError(
                f"solution must use the 'dense' covariance; got {solution.structure!r}."
            )
        steps = jnp.asarray(steps)
        num_saved = solution.mean.shape[0]

        # --- the observed steps among the saved ones ---
        positions = jnp.searchsorted(solution.num_steps, steps)
        positions = jnp.clip(positions, 0, num_saved - 1)
        missing = jnp.any(solution.num_steps[positions] != steps)
        positions = eqx.error_if(
            positions, missing, "every observed step must be a saved step"
        )
        unordered = jnp.any(jnp.diff(steps) <= 0)
        positions = eqx.error_if(positions, unordered, "steps must increase")
        observed = jnp.zeros(num_saved, bool).at[positions].set(True)

        # --- covariances ---
        variance = solution.output_scale**2
        # Σ_b,k = σ² L_b,k L_b,kᵀ
        backward_gram = einx.dot(
            "K row k, K col k -> K row col",
            solution.chol_backward,
            solution.chol_backward,
        )
        backward_cov = einx.multiply(
            "K, K row col -> K row col", variance, backward_gram
        )
        # Σ_ξ,k = σ² L_k L_kᵀ
        gram = einx.dot("K row k, K col k -> K row col", solution.chol, solution.chol)
        cov = einx.multiply("K, K row col -> K row col", variance, gram)

        # --- compose the chain between observed steps ---
        size = solution.mean.shape[1]
        identity = jnp.eye(size, dtype=solution.mean.dtype)
        start = (identity, jnp.zeros(size, identity.dtype), jnp.zeros_like(identity))

        def compose(carry, conditional):
            gain, offset, noise = carry
            step_gain, step_offset, step_noise, is_observed = conditional
            # from an observed step the composition starts afresh
            gain = jnp.where(is_observed, identity, gain)
            offset = jnp.where(is_observed, 0.0, offset)
            noise = jnp.where(is_observed, 0.0, noise)
            # ξ_k−1 = G_k (G ξ_obs + b + e) + b_k + e_k
            gain = einx.dot("row k, k col -> row col", step_gain, gain)
            offset = einx.dot("row k, k -> row", step_gain, offset) + step_offset
            spread = einx.dot(
                "row k, k l, col l -> row col", step_gain, noise, step_gain
            )
            noise = spread + step_noise
            return (gain, offset, noise), (gain, offset, noise)

        # the conditional saved at step k points back to step k − 1
        chain = (
            solution.gain[1:],
            solution.offset[1:],
            backward_cov[1:],
            observed[1:],
        )
        _, (gains, offsets, noises) = jax.lax.scan(compose, start, chain, reverse=True)
        # entry k of the scan reaches step k from the next observed step
        reversed_positions = positions[::-1]
        last, targets = reversed_positions[0], reversed_positions[1:]
        if obs_model.ndim == 3:
            obs_model = obs_model[::-1]
        if obs_noise.ndim == 3:
            obs_noise = obs_noise[::-1]
        return cls(
            transition=gains[targets],
            process_noise=noises[targets],
            obs_model=obs_model,
            obs_noise=obs_noise,
            init_mean=solution.mean[last],
            init_cov=cov[last],
            offset=offsets[targets],
            reverse=True,
        )

    def smooth(
        self,
        observations: Float[Array, "T M"],
        mask: Bool[Array, "T M"] | None = None,
    ) -> KalmanSmoothingResult:
        """Run the Kalman filter forward and the RTS smoother backward.

        Algorithm:
            1. Broadcast the model to T steps and prepend F_1 = I and Σ_η,1 = 0;
               with ``reverse``, flip the observations into the chain's order.
            2. Make the masked entries inert.
            3. Subtract the mean without data from the observations.
            4. Filter forward, then smooth backward, and add that mean back.
            5. Remove the −½ log 2π that each inert entry adds to the log-likelihood.

        Args:
            observations: Observations y_1, …, y_T, one row per time. Masked entries
                are never read, so they may be NaN.
            mask: ``True`` where an entry was observed; ``None`` observes every
                entry.

        Returns:
            The filtered and smoothed marginals at every time and the log-likelihood
            log p(y_1:T) of the observed entries.

        Raises:
            ValueError: If a stacked field's time axis does not have T entries, or
                T − 1 for ``transition`` and ``process_noise``.

        Examples:
            A stack of the wrong length is rejected:

            >>> import jax.numpy as jnp
            >>> from filterax import KalmanSmoother
            >>> smoother = KalmanSmoother(
            ...     transition=jnp.stack([jnp.eye(1)] * 3),
            ...     process_noise=jnp.eye(1),
            ...     obs_model=jnp.eye(1),
            ...     obs_noise=jnp.eye(1),
            ...     init_mean=jnp.zeros(1),
            ...     init_cov=jnp.eye(1),
            ... )
            >>> smoother.smooth(jnp.ones((2, 1)))
            Traceback (most recent call last):
            ...
            ValueError: transition must stack 1 matrices along the time axis; got 3.

            With every entry observed, the mask changes nothing:

            >>> smoother = KalmanSmoother(
            ...     transition=jnp.eye(1),
            ...     process_noise=jnp.eye(1),
            ...     obs_model=jnp.eye(1),
            ...     obs_noise=jnp.eye(1),
            ...     init_mean=jnp.zeros(1),
            ...     init_cov=jnp.eye(1),
            ... )
            >>> plain = smoother.smooth(jnp.ones((2, 1)))
            >>> masked = smoother.smooth(jnp.ones((2, 1)), jnp.ones((2, 1), bool))
            >>> bool(jnp.allclose(plain.log_likelihood, masked.log_likelihood))
            True
        """
        num_steps = observations.shape[0]
        if mask is None:
            mask = jnp.ones(observations.shape, dtype=bool)
        if self.reverse:
            # the chain runs from t_T back to t_1
            observations = observations[::-1]
            mask = mask[::-1]

        # --- sequences over T steps ---
        transition = _over(self.transition, num_steps - 1, "transition")
        process_noise = _over(self.process_noise, num_steps - 1, "process_noise")
        identity = jnp.eye(self.init_mean.shape[0], dtype=transition.dtype)
        # F_1 = I, Σ_η,1 = 0: x_1 is observed under the prior itself
        first_transition = einx.id("row col -> 1 row col", identity)
        transition = jnp.concatenate([first_transition, transition])
        first_noise = jnp.zeros_like(first_transition)
        process_noise = jnp.concatenate([first_noise, process_noise])
        obs_model = _over(self.obs_model, num_steps, "obs_model")
        obs_noise = _over(self.obs_noise, num_steps, "obs_noise")

        # --- missing data ---
        obs_model, obs_noise, observations = _inert_masked_entries(
            obs_model, obs_noise, observations, mask
        )
        # a time with no observed entry only predicts
        step_observed = einx.any("T M -> T", mask)

        # --- offsets ---
        init_mean = self.init_mean
        drift = jnp.zeros((num_steps, init_mean.shape[0]), init_mean.dtype)
        if self.offset is not None:
            # d_1 = μ_x, d_k = F_k d_k−1 + c_k: the mean without data
            drift = _drift(transition[1:], self.offset, init_mean)
            # y_k − H_k d_k observes z_k = x_k − d_k, which has no offset
            observed_drift = einx.dot("T M N, T N -> T M", obs_model, drift)
            observations = observations - observed_drift
            init_mean = jnp.zeros_like(init_mean)

        # --- filter and smoother ---
        state = gaussx_infer.kalman_filter(
            transition,
            obs_model,
            process_noise,
            obs_noise,
            observations,
            init_mean,
            self.init_cov,
            mask=step_observed,
            solver=gaussx_linalg.DenseSolver(),
        )
        # an ODE posterior's covariances are singular (its filter conditions on the
        # residual exactly), so its reversed chain smooths with a pseudo-inverse
        rts_solver: gaussx_linalg.AbstractSolverStrategy = gaussx_linalg.DenseSolver()
        if self.reverse:
            # the smoother gain needs a solve only, by the SVD's pseudo-inverse
            rts_solver = gaussx_linalg.ComposedSolver(
                solve_strategy=gaussx_linalg.LineaxSolver(lx.SVD()),
                logdet_strategy=gaussx_linalg.DenseLogdet(),
            )
        smoothed_means, smoothed_covs = gaussx_infer.rts_smoother(
            state, transition, solver=rts_solver
        )
        # x_k = z_k + d_k
        filtered_means = state.filtered_means + drift
        smoothed_means = smoothed_means + drift

        # --- log-likelihood ---
        # each inert entry of an updated step adds −½ log 2π to gaussx's sum
        missing_per_step = einx.sum("T M -> T", ~mask)
        missing_updated = jnp.where(step_observed, missing_per_step, 0)
        num_missing = einx.sum("T ->", missing_updated)
        # ½ log 2π
        half_log_two_pi = 0.5 * math.log(2 * math.pi)
        # ½ log 2π per inert entry
        inert_log_density = half_log_two_pi * num_missing
        # log p(y_1:T) of the observed entries
        log_likelihood = state.log_likelihood + inert_log_density
        result = KalmanSmoothingResult(
            filtered_means=filtered_means,
            filtered_covs=state.filtered_covs,
            smoothed_means=smoothed_means,
            smoothed_covs=smoothed_covs,
            log_likelihood=log_likelihood,
        )
        if self.reverse:
            # back to time order
            result = KalmanSmoothingResult(
                filtered_means=result.filtered_means[::-1],
                filtered_covs=result.filtered_covs[::-1],
                smoothed_means=result.smoothed_means[::-1],
                smoothed_covs=result.smoothed_covs[::-1],
                log_likelihood=log_likelihood,
            )
        return result


def _drift(
    transition: Float[Array, "G N N"],
    offset: Float[Array, "*G N"],
    init_mean: Float[Array, " N"],
) -> Float[Array, "T N"]:
    """The mean of x_k without data, d_1 = μ_x and d_k = F_k d_k−1 + c_k.

    Args:
        transition: Linear dynamics F_k, stacked over the T − 1 gaps.
        offset: Offsets c_k, stacked over the gaps or one vector for every gap.
        init_mean: Prior mean μ_x of x_1.

    Returns:
        The means d_1, …, d_T.

    Raises:
        ValueError: If a stacked ``offset`` does not have T − 1 entries.
    """
    num_gaps = transition.shape[0]
    if offset.ndim == 1:
        offset = jnp.broadcast_to(offset, (num_gaps, *offset.shape))
    elif offset.shape[0] != num_gaps:
        raise ValueError(
            f"offset must stack {num_gaps} vectors along the time axis; "
            f"got {offset.shape[0]}."
        )

    def step(previous, gap):
        gap_transition, gap_offset = gap
        # d_k = F_k d_k−1 + c_k
        current = einx.dot("row col, col -> row", gap_transition, previous) + gap_offset
        return current, current

    _, later = jax.lax.scan(step, init_mean, (transition, offset))
    first = einx.id("N -> 1 N", init_mean)
    return jnp.concatenate([first, later])


def _over(
    stack: Float[Array, "*T R C"], length: int, name: str
) -> Float[Array, "T R C"]:
    """A model field with a leading time axis of ``length``, broadcasting one matrix.

    Args:
        stack: One matrix, or a stack of them over time.
        length: Number of steps the stack must have.
        name: Field name, for the error message.

    Returns:
        The stack, with ``length`` matrices.

    Raises:
        ValueError: If a stack does not have ``length`` matrices.
    """
    if stack.ndim == 2:
        return jnp.broadcast_to(stack, (length, *stack.shape))
    if stack.shape[0] != length:
        raise ValueError(
            f"{name} must stack {length} matrices along the time axis; "
            f"got {stack.shape[0]}."
        )
    return stack


def _inert_masked_entries(
    obs_model: Float[Array, "T M N"],
    obs_noise: Float[Array, "T M M"],
    observations: Float[Array, "T M"],
    mask: Bool[Array, "T M"],
) -> tuple[Float[Array, "T M N"], Float[Array, "T M M"], Float[Array, "T M"]]:
    """Substitute H_k, Σ_ε,k and y_k so that masked entries carry no information.

        Σ_y,k = blockdiag(Σ_y,k,obs, I)

    Zeroing row i of H_k, replacing row and column i of Σ_ε,k by the unit vector and
    zeroing y_k,i splits the innovation covariance Σ_y,k = H_k Σ_x,k|k−1 H_kᵀ + Σ_ε,k
    as above. Column i of the gain G_k = Σ_x,k|k−1 H_kᵀ Σ_y,k⁻¹ then vanishes, so the
    update is exactly the one with entry i deleted.

    Args:
        obs_model: Observation operators H_k, stacked over time.
        obs_noise: Observation-error covariances Σ_ε,k, stacked over time.
        observations: Observations y_k, one row per time.
        mask: ``True`` where an entry was observed.

    Returns:
        Tuple ``(obs_model, obs_noise, observations)`` with the masked entries inert.
    """
    # H_k,i = 0 for a masked entry i
    obs_model = einx.where("T M, T M N, -> T M N", mask, obs_model, 0.0)
    # Σ_ε,k keeps an entry only where both its row and column are observed
    both_observed = einx.logical_and("T row, T col -> T row col", mask, mask)
    identity = jnp.eye(mask.shape[1], dtype=obs_noise.dtype)
    obs_noise = einx.where(
        "T row col, T row col, row col -> T row col",
        both_observed,
        obs_noise,
        identity,
    )
    # where, not a product, so a NaN at a masked entry never enters
    observations = jnp.where(mask, observations, 0.0)
    return obs_model, obs_noise, observations


# Silence unused-import warning — jnp is imported for the eqx.field
# defaults if we ever add scalar dtype fields. Keep the import so the
# module is self-contained for future extension.
_ = jnp
