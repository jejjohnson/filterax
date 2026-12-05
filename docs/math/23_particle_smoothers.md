---
numbering:
  enumerator: "23.%s"
---

# Particle smoothers: genealogy, backward sampling and fixed lag

A filter answers what the sea-surface temperature anomaly at the mooring is now, given the readings so far.
A reanalysis of the mooring's four-year record asks a different question: what was the anomaly in each month, given every reading, including the ones that came after it?
A warm reading in month 20 says something about month 19, because the anomaly persists, and a reanalysis should use it.
For the linear-Gaussian model of [chapter 21](21_feynman_kac.md) the Rauch–Tung–Striebel smoother answers exactly; for a Student-t sensor or a nonlinear model the particle filter's history has to answer instead.

This chapter derives three particle smoothers from the history of [chapter 22](22_particle_filter.md)'s filter.
The genealogy reads the smoothing distribution off the ancestors at no extra cost and degenerates at early times; backward sampling redraws the ancestry with the transition density and does not; fixed-lag smoothing bounds both memory and degeneracy by looking only $L$ steps ahead.

## The target

The smoothing distribution is the posterior over the whole path,

$$p(\vect{x}_{0:T} \mid \vect{y}_{1:T}) \propto p(\vect{x}_0) \prod_{t=1}^{T} p(\vect{x}_t \mid \vect{x}_{t-1}) p(\vect{y}_t \mid \vect{x}_t),$$ (eq-ps-target)

where $\vect{x}_{0:T} \in \mathbb{R}^{(T+1) \times D_x}$.
For the bootstrap and guided models it is $\mathbb{Q}_T$ of [](#eq-fk-path), and the marginal at time $t$ is the smoothed belief $p(\vect{x}_t \mid \vect{y}_{1:T})$ that a reanalysis reports.

## The genealogy

Each final particle of the filter has an ancestor at every earlier step, through the ancestor indices of [](#eq-pf-resample).
For final particle $e$, set $b_T = e$ and follow the indices back,

$$b_{t-1} = a_t^{(b_t)}, \qquad t = T, \dots, 1,$$ (eq-ps-genealogy)

where $b_t \in \{1, \dots, N_\mathcal{E}\}$ is the index of the path's particle at step $t$.
The path $\vect{x}_{0:T}^{(b_{0:T})}$ with the final filtering weight $W_T^{(e)}$ is a weighted sample of [](#eq-ps-target) {cite:p}`kitagawa1996monte`, so the filter's history is already a smoother.
Its weakness is that every resampling step copies some particles and drops others, so the number of distinct ancestors shrinks going back in time, and after enough resamplings all paths share one ancestor.
The early part of the smoothing distribution is then represented by a handful of points, however many particles the filter ran.

## Backward sampling

Forward-filtering backward-sampling {cite:p}`godsill2004monte` keeps the filter's clouds and redraws the ancestry.
It draws $b_T \sim \mathrm{Cat}(W_T)$ and then, for $t = T - 1, \dots, 0$, chooses the particle at step $t$ by how well it explains the state already drawn at $t + 1$:

$$\mathbb{P}(b_t = e \mid b_{t+1}) \propto W_t^{(e)} p(\vect{x}_{t+1}^{(b_{t+1})} \mid \vect{x}_t^{(e)}),$$ (eq-ps-backward)

where $W_t^{(e)}$ are the filtering weights at step $t$ and $p(\vect{x}_{t+1} \mid \vect{x}_t)$ is the state-space transition density.
This follows from Bayes' rule, $p(\vect{x}_t \mid \vect{x}_{t+1}, \vect{y}_{1:T}) \propto p(\vect{x}_t \mid \vect{y}_{1:t}) p(\vect{x}_{t+1} \mid \vect{x}_t)$, with the filter's weighted cloud in place of the filtering density: by the Markov property, the later observations reach $\vect{x}_t$ only through $\vect{x}_{t+1}$.
Any particle at step $t$ can be chosen, not only an ancestor of the survivors, so the early times keep all $N_\mathcal{E}$ points of the filter.

Two details matter for the other constructors of [chapter 21](21_feynman_kac.md).
The density in [](#eq-ps-backward) is the target transition, not the proposal a guided or auxiliary filter moved with, so the model supplies it separately as `log_transition_density`.
And the weights are filtering weights: an auxiliary filter's look-ahead $\eta_t$ must be removed first, which `ParticleHistory` already does.
Drawing $S$ trajectories costs $\mathcal{O}(T S N_\mathcal{E})$ density evaluations, so $S = N_\mathcal{E}$ costs $\mathcal{O}(T N_\mathcal{E}^2)$.

## Fixed lag

A fixed-lag smoother approximates the smoothed marginal at $t$ by conditioning on the readings up to $s = \min(t + L, T)$ only:

$$p(\vect{x}_t \mid \vect{y}_{1:T}) \approx p(\vect{x}_t \mid \vect{y}_{1:s}), \qquad s = \min(t + L, T),$$ (eq-ps-fixed-lag)

where $L \geq 0$ is the lag.
The approximation is good when the model forgets its state within $L$ steps; for the mooring, the persistence $\theta = 0.9$ per month leaves $0.9^5 \approx 0.59$ of an anomaly after five months, so a lag of five keeps much but not all of the later information.
`fixed_lag_smooth` follows the ancestors back from step $s$ to step $t$ only, so the paths degenerate over $L$ resamplings rather than over $T - t$, and a streaming run needs to keep only the last $L$ steps.
$L = 0$ is the filter and $L \geq T$ the genealogy.

## Implementation in filterax

The three smoothers read the `ParticleHistory` that `particle_filter(..., store_history=True)` returns, whose rows are the steps $t = 0, \dots, T$, so every path has $T + 1$ states.

:::{table} The three particle smoothers.
:label: tbl-ps-smoothers

| Function | Returns | Weights to use | Cost beyond the filter |
| --- | --- | --- | --- |
| `genealogy(history)` | one path per final particle, $(N_\mathcal{E}, T + 1, D_x)$ | $W_T$ | none |
| `backward_sample(key, model, history, S)` | $S$ equally weighted paths, $(S, T + 1, D_x)$ | equal | $\mathcal{O}(T S N_\mathcal{E})$ densities |
| `fixed_lag_smooth(history, L)` | one cloud per step, $(T + 1, N_\mathcal{E}, D_x)$ | $W_s$, $s = \min(t + L, T)$ | none |
:::

```{code-block} python
:caption: The filter with its history on the mooring's record, and the three smoothers on that history.
:label: code-ps-run
import equinox as eqx
import filterax as flx
import filterax.smc as smc
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm
from jaxtyping import Array, Float

jax.config.update("jax_enable_x64", True)

# Shapes: T = 48 months; N_𝓔 = 200 particles; S = 200 trajectories; D_x = 1 (K)

# the toy values of chapter 21
persistence = 0.9  # θ, per month
model_sd = 0.4  # σ_η, K
obs_sd = 0.2  # σ_ε, K
months = 48  # T


# user
# f(x) = θ x
class Damped(flx.AbstractDynamics):
    persistence: Float[Array, ""]

    def __call__(self, state, t0, t1):
        return self.persistence * state


# user
# a month's new anomaly, 𝒩(0, σ_η²)
class NewAnomaly(flx.AbstractNoise):
    sd: float

    def covariance(self):
        return lx.DiagonalLinearOperator(jnp.full(1, self.sd**2))

    def sample(self, key, shape):
        return self.sd * jr.normal(key, (*shape, 1))


# user
# x₀ ~ 𝒩(0, 1 K²), xₜ ~ 𝒩(θ xₜ₋₁, σ_η²), yₜ ~ 𝒩(xₜ, σ_ε²)
def build_ssm(theta: float | Float[Array, ""]) -> smc.StateSpaceModel:
    return smc.StateSpaceModel(
        init=smc.GaussianInit(jnp.zeros(1), lx.DiagonalLinearOperator(jnp.ones(1))),
        transition=smc.AdditiveNoiseTransition(
            Damped(jnp.asarray(theta)), NewAnomaly(model_sd)
        ),
        obs=smc.GaussianObs(
            lambda state: state, lx.DiagonalLinearOperator(jnp.full(1, obs_sd**2))
        ),
    )


# user
# the true anomalies x₀:T and the readings y₁:T
# → (T + 1, D_x), (T, D_y)
def simulate(key, theta, steps):
    key_init, key_model, key_obs = jr.split(key, 3)
    start = jr.normal(key_init, (1,))

    def month(state, shock):
        state = theta * state + model_sd * shock
        return state, state

    _, later = jax.lax.scan(month, start, jr.normal(key_model, (steps, 1)))
    readings = later + obs_sd * jr.normal(key_obs, (steps, 1))
    return jnp.concatenate([start[None], later]), readings


anomaly, readings = simulate(jr.key(0), persistence, months)
# today (filterax)
model = smc.bootstrap(build_ssm(persistence))
# today (filterax)
# particles (T + 1, N_𝓔, D_x), log-weights (T + 1, N_𝓔), ancestors (T + 1, N_𝓔)
result = eqx.filter_jit(smc.particle_filter)(
    jr.key(1), model, readings, 200, store_history=True
)
history = result.history

# today (filterax)
# b_{t−1} = aₜ⁽ᵇᵗ⁾ from each final particle
# → (N_𝓔, T + 1, D_x)
paths = smc.genealogy(history)
# today (filterax)
# ℙ(bₜ = e | bₜ₊₁) ∝ Wₜ⁽ᵉ⁾ p(xₜ₊₁ | xₜ⁽ᵉ⁾)
# → (S, T + 1, D_x)
draws = eqx.filter_jit(smc.backward_sample)(jr.key(2), model, history, 200)
# today (filterax)
# the ancestors at t of the cloud at min(t + 5, T)
# → (T + 1, N_𝓔, D_x)
lagged = smc.fixed_lag_smooth(history, 5)
print(paths.shape, draws.shape, lagged.shape)
```

```text
(200, 49, 1) (200, 49, 1) (49, 200, 1)
```

The genealogy and the backward draws are paths, one per row; the fixed-lag result is one cloud per month, each to be weighted by the filtering weights $L$ steps later.

## Algorithm

[](#code-ps-algorithm) writes backward sampling by hand for the mooring's model, with the transition density $\mathcal{N}(x_{t+1}; \theta x_t, \sigma_\eta^2)$ in place of `log_transition_density`.
It splits the key exactly as `backward_sample` does, so the two can be compared draw for draw.

```{code-block} python
:caption: Forward-filtering backward-sampling by hand, one categorical draw per step and trajectory.
:label: code-ps-algorithm
# Shapes: S trajectories; N_𝓔 particles; T = 48 months


# user
# b_T ~ Cat(W_T), then ℙ(bₜ = e | bₜ₊₁) ∝ Wₜ⁽ᵉ⁾ 𝒩(xₜ₊₁⁽ᵇ⁾; θ xₜ⁽ᵉ⁾, σ_η²)
# → (S, T + 1)
def backward_by_hand(key, history, count):
    # → (T + 1, N_𝓔), (T + 1, N_𝓔)
    particles = history.particles[..., 0]
    log_weights = history.log_weights
    key_final, key_steps = jr.split(key)
    # b_T
    # → (S,)
    final = jr.categorical(key_final, log_weights[-1], shape=(count,))

    def step(next_index, inputs):
        row, step_key = inputs
        # xₜ₊₁⁽ᵇᵗ⁺¹⁾ for each trajectory
        # → (S,)
        next_state = particles[row + 1][next_index]
        # log Wₜ⁽ᵉ⁾ + log p(xₜ₊₁ | xₜ⁽ᵉ⁾)
        # → (S, N_𝓔)
        logits = log_weights[row][None, :] + norm.logpdf(
            next_state[:, None], persistence * particles[row][None, :], model_sd
        )
        index = jr.categorical(step_key, logits, axis=-1)
        return index, index

    rows = jnp.arange(months - 1, -1, -1)
    _, earlier = jax.lax.scan(step, final, (rows, jr.split(key_steps, months)))
    # (T + 1, S) indices in time order
    indices = jnp.concatenate([earlier[::-1], final[None]])
    return jax.vmap(lambda cloud, index: cloud[index])(particles, indices).T


by_hand = jax.jit(backward_by_hand, static_argnums=2)(jr.key(2), history, 200)
print(by_hand.shape, bool(jnp.array_equal(by_hand, draws[..., 0])))
```

```text
(200, 49) True
```

The by-hand draws are the library's, index for index.

## Agreement with the Rauch–Tung–Striebel smoother

For the mooring's linear-Gaussian model the exact smoothed means and variances come from a Kalman filter and a backward Rauch–Tung–Striebel pass.
[](#code-ps-agreement) computes them and measures each particle estimate of the smoothed mean by its root-mean-square error in units of the exact smoothed standard deviation, over the 49 months $t = 0, \dots, 48$.

```{code-block} python
:caption: Each smoother's mean against the exact Rauch–Tung–Striebel mean, in units of the exact smoothed standard deviation.
:label: code-ps-agreement
# user
# the exact smoothed means and variances of x₀:T, by Kalman and RTS
# → (T + 1,), (T + 1,)
def rts_smoother(theta, observations):
    def forward(carry, reading):
        mean, var = carry
        predicted_mean, predicted_var = theta * mean, theta**2 * var + model_sd**2
        gain = predicted_var / (predicted_var + obs_sd**2)
        filtered = (
            predicted_mean + gain * (reading - predicted_mean),
            (1 - gain) * predicted_var,
        )
        return filtered, (*filtered, predicted_mean, predicted_var)

    start = (jnp.zeros(()), jnp.ones(()))
    _, (means, variances, predicted_means, predicted_vars) = jax.lax.scan(
        forward, start, observations[:, 0]
    )
    means = jnp.concatenate([jnp.zeros(1), means])
    variances = jnp.concatenate([jnp.ones(1), variances])

    def backward(carry, t):
        smoothed_mean, smoothed_var = carry
        # the smoother gain Pₜ|ₜ θ / Pₜ₊₁|ₜ
        gain = variances[t] * theta / predicted_vars[t]
        smoothed_mean = means[t] + gain * (smoothed_mean - predicted_means[t])
        smoothed_var = variances[t] + gain**2 * (smoothed_var - predicted_vars[t])
        return (smoothed_mean, smoothed_var), (smoothed_mean, smoothed_var)

    last = (means[-1], variances[-1])
    _, (smoothed_means, smoothed_vars) = jax.lax.scan(
        backward, last, jnp.arange(months - 1, -1, -1)
    )
    return (
        jnp.concatenate([smoothed_means[::-1], means[-1:]]),
        jnp.concatenate([smoothed_vars[::-1], variances[-1:]]),
    )


exact_mean, exact_var = rts_smoother(persistence, readings)
exact_sd = jnp.sqrt(exact_var)


# user
# √(mean over t of ((x̂ₜ − μₜ|T) / σₜ|T)²)
# → ()
def standardised_error(means):
    return jnp.sqrt(jnp.mean(((means - exact_mean) / exact_sd) ** 2))


# Wₜ⁽ᵉ⁾, the filtering weights of every step
# → (T + 1, N_𝓔)
weights = jax.nn.softmax(history.log_weights, axis=-1)
# s = min(t + 5, T)
lag_source = jnp.minimum(jnp.arange(months + 1) + 5, months)
estimates = {
    "filter": jnp.einsum("te,te->t", weights, history.particles[..., 0]),
    "genealogy": weights[-1] @ paths[..., 0],
    "fixed lag 5": jnp.einsum("te,te->t", weights[lag_source], lagged[..., 0]),
    "backward sampling": draws[..., 0].mean(axis=0),
}
for name, means in estimates.items():
    print(f"{name}: {standardised_error(means):.3f}")
spread = draws[..., 0].std(axis=0).mean()
print(f"smoothed sd: exact {exact_sd.mean():.3f} K, backward sampling {spread:.3f} K")
```

```text
filter: 0.548
genealogy: 0.472
fixed lag 5: 0.232
backward sampling: 0.122
smoothed sd: exact 0.176 K, backward sampling 0.177 K
```

The filtering mean is half a smoothed standard deviation from the smoothed mean on average, which is how much the later readings change the picture of each month.
The genealogy removes little of that gap, 0.472, because its early months rest on a handful of ancestors.
Fixed lag with five months halves the error to 0.232, and backward sampling brings it to 0.122, close to the Monte Carlo error of a mean over 200 draws.
The backward draws also have the right spread: 0.177 K on average against the exact 0.176 K.

### The auxiliary filter's history

Backward sampling on an auxiliary filter's history is right only if the look-ahead has been taken out of the weights and the transition density is the model's own and not the proposal's.
[](#code-ps-auxiliary) runs the auxiliary filter of [chapter 21](21_feynman_kac.md) and samples backwards from its history.

```{code-block} python
:caption: Backward sampling on the auxiliary filter's history, against the same exact smoother.
:label: code-ps-auxiliary
# today (filterax)
auxiliary_model = smc.auxiliary(build_ssm(persistence), smc.KalmanProposal())
# today (filterax)
auxiliary_result = eqx.filter_jit(smc.particle_filter)(
    jr.key(1), auxiliary_model, readings, 200, store_history=True
)
# today (filterax)
# → (S, T + 1, D_x)
auxiliary_draws = eqx.filter_jit(smc.backward_sample)(
    jr.key(2), auxiliary_model, auxiliary_result.history, 200
)
auxiliary_error = standardised_error(auxiliary_draws[..., 0].mean(axis=0))
print(f"auxiliary, backward sampling: {auxiliary_error:.3f}")
```

```text
auxiliary, backward sampling: 0.119
```

The error is 0.119, the same as the bootstrap filter's 0.122, so the auxiliary history's weights are filtering weights and the smoother used the model's transition, not the Kalman proposal the filter moved with.

## When it breaks

The genealogy degenerates, and [](#code-ps-breaks) shows how fast.
It counts the distinct states the 200 genealogical paths pass through in each year of the record, and compares the paths' worst error in the first year with that in the last.

```{code-block} python
:caption: The number of distinct ancestors in the genealogy, going back from the last month, and its error early and late in the record.
:label: code-ps-breaks
for month in [0, 12, 24, 36, 48]:
    distinct = len(jnp.unique(paths[:, month, 0]))
    resampled = len(jnp.unique(draws[:, month, 0]))
    print(f"month {month}: genealogy {distinct}, backward sampling {resampled}")

# |x̂ₜ − μₜ|T| in the first and the last 12 months, K
# → (T + 1,)
genealogy_gap = jnp.abs(estimates["genealogy"] - exact_mean)
backward_gap = jnp.abs(estimates["backward sampling"] - exact_mean)
print(f"first year: genealogy {genealogy_gap[:12].max():.3f} K, ", end="")
print(f"backward sampling {backward_gap[:12].max():.3f} K")
print(f"last year: genealogy {genealogy_gap[-12:].max():.3f} K, ", end="")
print(f"backward sampling {backward_gap[-12:].max():.3f} K")
```

```text
month 0: genealogy 5, backward sampling 63
month 12: genealogy 5, backward sampling 81
month 24: genealogy 5, backward sampling 86
month 36: genealogy 21, backward sampling 46
month 48: genealogy 200, backward sampling 45
first year: genealogy 0.273 K, backward sampling 0.060 K
last year: genealogy 0.084 K, backward sampling 0.038 K
```

The 200 genealogical paths pass through only 5 distinct states in every month of the first three years, so for those months the genealogy is a five-point estimate of the smoothed distribution, and its worst error in the first year is 0.273 K, more than the sensor's 0.2 K.
Backward sampling keeps between 46 and 86 distinct states in each month and an early error of 0.060 K.
In the last month both are limited by the final weights, which is why backward sampling has only 45 distinct states there: its 200 draws of $b_T$ come from $\mathrm{Cat}(W_T)$.
A longer record makes the genealogy worse, since every extra resampling can only remove ancestors.

Other limits:

- **Cost.** Backward sampling with $S = N_\mathcal{E}$ trajectories costs $\mathcal{O}(T N_\mathcal{E}^2)$ density evaluations; for thousands of particles, draw fewer trajectories.
- **No transition density.** A stochastic simulator that can be sampled but not evaluated has no `log_transition_density`, and `backward_sample` raises `TypeError`; only the genealogy and fixed lag are then available.
- **A localized filter.** Its merged particles have no single ancestor, so none of the three smoothers applies to it ([chapter 22](22_particle_filter.md)).
- **A lag that is too short.** Fixed lag ignores what the readings after $t + L$ say about $\vect{x}_t$; it is biased when the model's memory is longer than $L$.

## When each smoother is the right answer

Use `backward_sample` for a reanalysis when the transition has a density: it is the most accurate of the three and samples whole paths, which is what [chapter 25](25_particle_mcmc.md)'s particle Gibbs needs.
Use `fixed_lag_smooth` for a long or streaming record, with a lag a few times the model's memory, when memory or the quadratic cost rules out backward sampling.
Use `genealogy` only for the last few steps, or as a free diagnostic of how degenerate the filter is.
For a linear-Gaussian model, the Rauch–Tung–Striebel smoother of [chapter 17](17_exact_references.md) is exact.

## See also

- [Chapter 22](22_particle_filter.md): the filter whose history the smoothers read
- [Chapter 10](10_smoothers.md): the ensemble smoothers, the Gaussian counterpart
- [Chapter 17](17_exact_references.md): `KalmanSmoother`, the exact reference
- [Chapter 25](25_particle_mcmc.md): particle Gibbs, built on backward sampling
- [API: Sequential Monte Carlo](https://jejjohnson.github.io/filterax/reference/smc/)
