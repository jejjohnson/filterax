---
numbering:
  enumerator: "22.%s"
---

# The particle filter: evidence, resampling and gradients

The mooring of [chapter 21](21_feynman_kac.md) has a four-year record of monthly sea-surface temperature anomalies, and two numbers are wanted from it.
One is the anomaly this month, with its uncertainty, given every reading so far.
The other is the probability of the whole record under the model, the evidence $p(y_{1:T}; \theta)$, which decides between two persistences or between a Gaussian and a heavy-tailed sensor error.
For this linear-Gaussian model a Kalman filter gives both exactly, and that is why it is the test case.
For a nonlinear model or a Student-t sensor no closed form exists, and the particle filter is the method that still gives both, from weighted samples, with an evidence estimate that is unbiased at any number of particles.

This chapter writes one step of the particle filter on a Feynman–Kac model and shows how the evidence accumulates from it.
It then explains why the logarithm of an unbiased estimate is biased low, how resampling works and when it runs, how gradients cross the discrete resampling step, and how a localized filter survives where the plain one collapses.

## One step of the filter

Write the particles as $\vect{x}_t^{(e)} \in \mathbb{R}^{D_x}$ for $e = 1, \dots, N_\mathcal{E}$, their unnormalised log-weights as $\log w_t^{(e)}$, the normalised weights as $W_t^{(e)} = w_t^{(e)} / \sum_{e'} w_t^{(e')}$, and the ancestor of particle $e$ as $a_t^{(e)} \in \{1, \dots, N_\mathcal{E}\}$.
Step $t$ of the filter on a model $(M_0, M_t, \Psi_t)$ resamples, moves and weights:

$$a_t^{(e)} \sim \mathcal{R}(W_{t-1}^{(1:N_\mathcal{E})}) \ \text{if} \ \mathrm{ESS}_{t-1} < \kappa N_\mathcal{E}, \ \text{else} \ a_t^{(e)} = e,$$ (eq-pf-resample)

$$\vect{x}_t^{(e)} \sim M_t(\vect{x}_{t-1}^{(a_t^{(e)})}, \cdot),$$ (eq-pf-move)

$$\log w_t^{(e)} = \log \bar{w}_{t-1}^{(e)} + \log \Psi_t(\vect{x}_{t-1}^{(a_t^{(e)})}, \vect{x}_t^{(e)}),$$ (eq-pf-weight)

where $\mathcal{R}$ is a resampling scheme, $\kappa \in (0, 1]$ the threshold, and $\log \bar{w}_{t-1}^{(e)}$ is $\log w_{t-1}^{(e)}$ if nothing was resampled and the log of the mean weight $\log(\frac{1}{N_\mathcal{E}} \sum_{e'} w_{t-1}^{(e')})$ if it was.
Every particle carries the mean weight after resampling, rather than a weight of one, so that the total weight is unchanged by the resampling and only the next potential changes it.
The filter starts from $\vect{x}_0^{(e)} \sim M_0$ with $\log w_0^{(e)} = \log \eta_0(\vect{x}_0^{(e)})$, which is zero for every model but the auxiliary one ([chapter 21](21_feynman_kac.md)).

## The evidence from the increments

The ratio of the total weight after a step to the total before it estimates the conditional evidence of that step's observation, and the log-evidence accumulates one increment per step:

$$\log \hat{L}_t = \log \hat{L}_{t-1} + \mathrm{logsumexp}_e \log w_t^{(e)} - \mathrm{logsumexp}_e \log \bar{w}_{t-1}^{(e)},$$ (eq-pf-evidence)

where every term is a scalar and $\log \hat{L}_0 = \mathrm{logsumexp}_e \log w_0^{(e)} - \log N_\mathcal{E}$.
$\hat{L}_T$ is an unbiased estimator of $L_T$ for any $N_\mathcal{E}$ {cite:p}`delmoral2004feynman,chopin2020introduction`, which is what particle MCMC rests on in [chapter 25](25_particle_mcmc.md).
`particle_filter` returns the increments as `log_evidence_increments`, and they sum to `log_evidence`.
For an auxiliary model it removes the look-ahead from the step-$t$ increment, so that each prefix $\log \hat{L}_t$ estimates $\log p(\vect{y}_{1:t})$ for every model.

### The Jensen gap

The estimate is unbiased, but its logarithm is not.
Since the logarithm is concave, Jensen's inequality gives

$$\mathbb{E}[\log \hat{L}_T] \leq \log \mathbb{E}[\hat{L}_T] = \log L_T,$$ (eq-pf-jensen)

where the expectation is over the filter's random numbers.
When $\log \hat{L}_T$ is close to Gaussian with variance $\sigma^2$, unbiasedness of $\hat{L}_T = \exp(\log \hat{L}_T)$ forces its mean to be $\log L_T - \sigma^2 / 2$.
So the mean error of the log-evidence should be minus half its variance, a check that needs only the exact answer and many seeds, and the Agreement section runs it.
It is a better test than averaging $\hat{L}_T / L_T$ itself, which is heavy-tailed once $\sigma$ passes one, so its sample mean falls short of one for any affordable number of seeds.

## Resampling

### The effective sample size and the trigger

The effective sample size says how many equally weighted particles the weights are worth:

$$\mathrm{ESS} = \frac{\left(\sum_e w^{(e)}\right)^2}{\sum_e \left(w^{(e)}\right)^2} \in [1, N_\mathcal{E}],$$ (eq-pf-ess)

computed in the log domain as $\exp(2 \, \mathrm{logsumexp}_e \log w^{(e)} - \mathrm{logsumexp}_e 2 \log w^{(e)})$, which is `integrix.expect.effective_sample_size`.
`ESSTrigger(threshold=κ)` resamples when $\mathrm{ESS} < \kappa N_\mathcal{E}$, with $\kappa = 0.5$ by default, and `AlwaysResample` resamples at every step.
Resampling throws away information, since a particle copied twice is no better than one, so resampling only when the weights have degenerated keeps the variance of the evidence down.

### Every scheme is an inverse CDF

A resampling scheme draws ancestors with $\mathbb{E}[\#\{e : a^{(e)} = k\}] = N_\mathcal{E} W^{(k)}$.
Every scheme in filterax applies the inverse of the weights' cumulative distribution to $N_\mathcal{E}$ sorted uniforms,

$$a^{(e)} = F^{-1}(u^{(e)}), \qquad F(k) = \sum_{k' \leq k} W^{(k')},$$ (eq-pf-inverse-cdf)

where $u^{(e)} \in [0, 1)$ and $F^{-1}$ is one `searchsorted` on the cumulative weights.
The schemes differ only in how the uniforms are drawn {cite:p}`douc2005comparison`.

:::{table} The resampling schemes, which live in `integrix.expect` and reach the filter as settings.
:label: tbl-pf-schemes

| Scheme | Uniforms $u^{(e)}$ | Note |
| --- | --- | --- |
| `Multinomial` | $N_\mathcal{E}$ independent uniforms, sorted | the reference, with the most variance in theory |
| `Stratified` | $(e - 1 + U^{(e)}) / N_\mathcal{E}$, one uniform per stratum | less variance than multinomial |
| `Systematic` | $(e - 1 + U) / N_\mathcal{E}$, one uniform in total | the default |
| `Residual` | $\lfloor N_\mathcal{E} W^{(k)} \rfloor$ copies of $k$, then multinomial on the remainders | deterministic copies first |
:::

## Gradients through resampling

$\log \hat{L}_T(\gvect{\theta})$ is differentiable in $\gvect{\theta}$ through the moves and the potentials, but not through the ancestors, which are integers.
Differentiating the code as written treats them as constants, and the gradient then misses how a change in $\gvect{\theta}$ would have changed which particles survive.
{cite:t}`scibior2021differentiable` keep the forward pass and change only the weights after each resampling:

$$\log w^{(e)} \leftarrow \log w^{(a^{(e)})} - \bot\left(\log w^{(a^{(e)})}\right) + \bot\left(\log \bar{w}\right),$$ (eq-pf-stop-gradient)

where $\bot$ is `jax.lax.stop_gradient` and $\log \bar{w}$ the log mean weight.
The value is $\log \bar{w}$, exactly what [](#eq-pf-weight) carries, but the gradient of each new weight is that of its ancestor's old weight, which is the score of the resampling step.
The result is a consistent estimator of $\nabla_{\gvect{\theta}} \log L_T$, and it is the default policy `StopGradient`.
`ConstantIndices` sets $\log w^{(e)} \leftarrow \bot(\log \bar{w})$ and is kept for comparison.

## The localized particle filter

Weight degeneracy is the obstacle in high dimension: the variance of the log-weights grows with the number of independent observations, and the number of particles needed grows exponentially with it {cite:p}`snyder2008obstacles`.
The localized filter of {cite:t}`poterjoy2016localized` lets each observation $y_k$ at location $\vect{s}_k$ reweight only the nearby state, through the taper $\rho_i = \rho(d(\vect{s}_i, \vect{s}_k); r) \in [0, 1]$ between state variable $i$ and the observation, with the Gaspari–Cohn taper and radius $r$ of the LETKF ([chapter 8](08_letkf.md)).
With the likelihood relative to the best particle, $\hat{p}^{(e)} = p(y_k \mid \vect{x}^{(e)}) / \max_{e'} p(y_k \mid \vect{x}^{(e')})$, and a mixing coefficient $\alpha \in (0, 1]$, the local weight of particle $e$ at variable $i$ is

$$\omega_i^{(e)} = \alpha \rho_i \hat{p}^{(e)} + 1 - \alpha \rho_i,$$ (eq-pf-local-weight)

which is uniform where $\rho_i = 0$ and the global weight $\alpha \hat{p}^{(e)} + 1 - \alpha$ at the observation.
The filter resamples once with the global weights and then sets each variable to a mix of the resampled and the prior particles, with coefficients chosen so that the mean and variance under the local weights are kept; `localized_particle_filter` follows the restatement of {cite:t}`farchi2018review` (Appendix B there), one scalar observation at a time.
Because a merged particle has no single ancestor and the update is not an importance-sampling step, the localized filter returns no evidence (its `log_evidence` is `NaN`) and no genealogy.

:::{table} The pieces of the particle filter, and where each comes from.
:label: tbl-pf-pieces

| Piece | Rung | Kind | Used by |
| --- | --- | --- | --- |
| `ParticleCloud`, `ParticleHistory` | structure | the particles, weights and ancestors | every algorithm |
| `effective_sample_size`, the resampling schemes | primitive | functions in `integrix.expect` | the trigger and the resamplers |
| `Systematic`, `Stratified`, `Multinomial`, `Residual` | strategy | which uniforms [](#eq-pf-inverse-cdf) uses | `particle_filter`, `TemperedSMC` |
| `ESSTrigger`, `AlwaysResample` | strategy | when [](#eq-pf-resample) runs | `particle_filter` |
| `StopGradient`, `ConstantIndices` | strategy | the gradient of [](#eq-pf-weight) after resampling | `particle_filter` |
| `FeynmanKac`, `GuidedFeynmanKac` | model | $(M_0, M_t, \Psi_t)$ | `particle_filter` |
| `particle_filter`, `localized_particle_filter` | algorithm | the scan over steps | the smoothers, PMMH |
:::

## Implementation in filterax

`particle_filter(key, model, observations, num_particles)` runs [](#eq-pf-resample) to [](#eq-pf-evidence) under one `jax.lax.scan` with a fixed number of particles.
It holds the particles, the log-weights and the running log-evidence between steps; `store_history=True` also keeps every step's particles and filtering weights for the smoothers of [chapter 23](23_particle_smoothers.md).
The function is not jitted, so the caller jits once around it, here with `eqx.filter_jit` because the model holds a Python function.

```{code-block} python
:caption: The bootstrap filter on four years of the mooring's readings, with 200 particles.
:label: code-pf-run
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

# Shapes: T = 48 months; N_𝓔 = 200 particles; D_x = 1 anomaly (K); D_y = 1 reading (K)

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
run_filter = eqx.filter_jit(smc.particle_filter)

# today (filterax)
# log L̂_T (), increments (T,), ESS (T,), resampled (T,), ancestors (T, N_𝓔)
result = run_filter(jr.key(1), model, readings, 200)
total = result.log_evidence_increments.sum()
print(f"log L̂_T = {result.log_evidence:.3f}")
print(f"increments sum to it: {bool(jnp.isclose(total, result.log_evidence))}")
print(f"{int(result.resampled.sum())} resamples; ESS {result.ess.min():.1f} or more")
# x̂_T = ∑ₑ W_T⁽ᵉ⁾ x_T⁽ᵉ⁾
# → ()
final_mean = jax.nn.softmax(result.log_weights) @ result.particles[:, 0]
print(f"last month {final_mean:.2f} K, truth {anomaly[-1, 0]:.2f} K")
```

```text
log L̂_T = -29.476
increments sum to it: True
32 resamples; ESS 10.0 or more
last month -0.16 K, truth -0.11 K
```

The filter resampled in 32 of 48 months, and its estimate of the last month's anomaly, $-0.16$ K, is within 0.05 K of the truth.
The increments sum to the log-evidence, $-29.476$, which the Agreement section compares with the exact value.

## Algorithm

[](#code-pf-algorithm) writes the bootstrap filter on the mooring's model by hand in plain JAX, with systematic resampling as one `searchsorted`, the ESS trigger, and the evidence increments of [](#eq-pf-evidence).

```{code-block} python
:caption: The bootstrap filter by hand, with systematic resampling as one searchsorted and the evidence from the increments.
:label: code-pf-algorithm
# Shapes: N_𝓔 particles; T = 48 months


# user
# ESS = exp(2 logsumexp(log w) − logsumexp(2 log w))
# (N_𝓔,) → ()
def effective_sample_size(log_weights):
    return jnp.exp(2 * logsumexp(log_weights) - logsumexp(2 * log_weights))


# user
# aᵉ = F⁻¹((e − 1 + U) / N_𝓔), F the CDF of W = softmax(log w)
# (N_𝓔,) → (N_𝓔,)
def resample_systematic(key, log_weights):
    count = log_weights.shape[0]
    cdf = jnp.cumsum(jax.nn.softmax(log_weights))
    uniforms = (jnp.arange(count) + jr.uniform(key)) / count
    return jnp.minimum(jnp.searchsorted(cdf, uniforms), count - 1)


# user
# the bootstrap particle filter on the mooring's model
# → log L̂_T (), resampled (T,)
def bootstrap_filter(key, observations, count, threshold=0.5):
    key_init, key_steps = jr.split(key)
    # x₀⁽ᵉ⁾ ~ 𝒩(0, 1), log w₀ = 0
    # → (N_𝓔,), (N_𝓔,)
    particles = jr.normal(key_init, (count,))
    log_weights = jnp.zeros(count)

    def step(carry, inputs):
        particles, log_weights, log_evidence = carry
        step_key, reading = inputs
        key_resample, key_move = jr.split(step_key)
        # aₜ ~ ℛ(Wₜ₋₁) if ESS < κ N_𝓔, else aₜ⁽ᵉ⁾ = e
        # → (N_𝓔,)
        resample = effective_sample_size(log_weights) < threshold * count
        ancestors = jnp.where(
            resample, resample_systematic(key_resample, log_weights), jnp.arange(count)
        )
        # log w̄ₜ₋₁, the mean weight after resampling
        # → (N_𝓔,)
        mean_log_weight = logsumexp(log_weights) - jnp.log(count)
        log_weights = jnp.where(resample, mean_log_weight, log_weights)
        before = logsumexp(log_weights)
        # xₜ ~ 𝒩(θ xₜ₋₁⁽ᵃ⁾, σ_η²)
        # → (N_𝓔,)
        particles = persistence * particles[ancestors]
        particles = particles + model_sd * jr.normal(key_move, (count,))
        # log wₜ = log w̄ₜ₋₁ + log 𝒩(yₜ; xₜ, σ_ε²)
        # → (N_𝓔,)
        log_weights = log_weights + norm.logpdf(reading, particles, obs_sd)
        # log L̂ₜ = log L̂ₜ₋₁ + logsumexp log wₜ − logsumexp log w̄ₜ₋₁
        # → ()
        log_evidence = log_evidence + logsumexp(log_weights) - before
        return (particles, log_weights, log_evidence), resample

    steps = observations.shape[0]
    (_, _, log_evidence), resampled = jax.lax.scan(
        step,
        (particles, log_weights, jnp.zeros(())),
        (jr.split(key_steps, steps), observations[:, 0]),
    )
    return log_evidence, resampled


by_hand, by_hand_resampled = jax.jit(bootstrap_filter, static_argnums=2)(
    jr.key(1), readings, 200
)
print(f"log L̂_T = {by_hand:.3f}, {int(by_hand_resampled.sum())} resamples")
```

```text
log L̂_T = -29.007, 33 resamples
```

The by-hand filter draws different random numbers from the library's, so its single estimate differs, $-29.007$ against $-29.476$, and it resampled 33 times against 32.
Single runs cannot be compared; their distributions over many seeds can, and that is the next section.

## Agreement with the Kalman filter

For the linear-Gaussian mooring model, a scalar Kalman filter gives the exact log-evidence as a sum of predictive log-densities.
[](#code-pf-agreement) runs each filter with 400 seeds and prints the mean and the standard deviation of $\log \hat{L}_T - \log L_T$, together with minus half its variance, which [](#eq-pf-jensen) says the mean should match.

```{code-block} python
:caption: The error of the log-evidence over 400 seeds, against the exact value from a Kalman filter.
:label: code-pf-agreement
# Shapes: 400 runs; T = 48 months


# user
# log p(y₁:T; θ) = ∑ₜ log 𝒩(yₜ; θ μₜ₋₁, θ² Pₜ₋₁ + σ_η² + σ_ε²)
# → ()
def kalman_log_evidence(theta, observations):
    def step(carry, reading):
        mean, var, total = carry
        mean, var = theta * mean, theta**2 * var + model_sd**2
        total = total + norm.logpdf(reading, mean, jnp.sqrt(var + obs_sd**2))
        gain = var / (var + obs_sd**2)
        return (mean + gain * (reading - mean), (1 - gain) * var, total), None

    start = (jnp.zeros(()), jnp.ones(()), jnp.zeros(()))
    (_, _, total), _ = jax.lax.scan(step, start, observations[:, 0])
    return total


exact = kalman_log_evidence(persistence, readings)
print(f"exact log L_T = {exact:.3f}")
seeds = jr.split(jr.key(2), 400)


# user
# log L̂_T for every seed
# → (400,)
@eqx.filter_jit
def library_runs(fk_model, count):
    return eqx.filter_vmap(
        lambda key: smc.particle_filter(key, fk_model, readings, count).log_evidence
    )(seeds)


runs = {
    "by hand, 100": jax.jit(
        jax.vmap(lambda key: bootstrap_filter(key, readings, 100)[0])
    )(seeds),
    "bootstrap, 100": library_runs(model, 100),
    "bootstrap, 1000": library_runs(model, 1000),
    # today (filterax)
    "guided, 100": library_runs(
        smc.guided(build_ssm(persistence), smc.KalmanProposal()), 100
    ),
}
for name, estimates in runs.items():
    # log L̂_T − log L_T
    # → (400,)
    error = estimates - exact
    print(
        f"{name}: mean {error.mean():+.3f}, sd {error.std():.3f}, "
        f"−var/2 {-0.5 * error.var():+.3f}"
    )
```

```text
exact log L_T = -28.647
by hand, 100: mean -0.680, sd 1.266, −var/2 -0.802
bootstrap, 100: mean -0.781, sd 1.258, −var/2 -0.792
bootstrap, 1000: mean -0.094, sd 0.370, −var/2 -0.068
guided, 100: mean -0.039, sd 0.346, −var/2 -0.060
```

The exact log-evidence of the record is $-28.647$.
The library's bootstrap filter at 100 particles has a mean error of $-0.781$ against $-0.792$ for minus half its variance, so the Jensen gap is what [](#eq-pf-jensen) predicts, and the by-hand filter has the same spread, 1.266 against 1.258.
Ten times more particles cut the spread from 1.258 to 0.370, a factor of 3.4, close to the $\sqrt{10} \approx 3.2$ of Monte Carlo.
The guided filter with the Kalman proposal gets the same accuracy at 100 particles as the bootstrap filter at 1,000, because its potential does not depend on where a particle lands.
Each mean is within about two standard errors of minus half the variance; the standard error of a mean over 400 seeds is the sd divided by 20.

### The schemes against each other

[](#code-pf-schemes) resamples at every step, so that the scheme matters as much as it can, and compares the spread of the log-evidence across the four schemes of [](#tbl-pf-schemes).

```{code-block} python
:caption: The spread of the log-evidence for each resampling scheme, resampling at every step, at 100 particles over 400 seeds.
:label: code-pf-schemes
for scheme in [smc.Multinomial(), smc.Stratified(), smc.Systematic(), smc.Residual()]:
    # today (filterax)
    # log L̂_T for every seed
    # → (400,)
    estimates = eqx.filter_jit(
        eqx.filter_vmap(
            lambda key, scheme=scheme: smc.particle_filter(
                key,
                model,
                readings,
                100,
                resampler=scheme,
                trigger=smc.AlwaysResample(),
            ).log_evidence
        )
    )(seeds)
    print(f"{type(scheme).__name__}: sd {estimates.std():.3f}")
```

```text
Multinomial: sd 1.191
Stratified: sd 1.089
Systematic: sd 1.166
Residual: sd 1.200
```

The four spreads lie between 1.09 and 1.20; the standard error of each is about $1.1 / \sqrt{800} \approx 0.04$, so stratified resampling is slightly better here and the other three are indistinguishable.
The choice of scheme moves the spread by about 10 %, where the Kalman proposal of [](#code-pf-agreement) cut it by a factor of 3.6.
That is why filterax keeps systematic resampling as the default and puts its effort into proposals.

### The gradient against the exact score

[](#code-pf-gradients) differentiates the log-evidence with respect to the persistence $\theta$ under both gradient policies, with 200 particles and 400 seeds, and compares the mean with the exact score, the gradient of the Kalman log-evidence.

```{code-block} python
:caption: The score ∂ log L̂_T / ∂θ under the stop-gradient estimator and with constant indices, against the exact score.
:label: code-pf-gradients
# ∂ log L_T / ∂θ, exact
# → ()
exact_score = jax.grad(kalman_log_evidence)(persistence, readings)
print(f"exact score {exact_score:+.2f}")

for policy in [smc.StopGradient(), smc.ConstantIndices()]:
    # user
    # log L̂_T(θ) with the policy's gradient through resampling
    # → ()
    def particle_log_evidence(theta, key, policy=policy):
        # today (filterax)
        fk_model = smc.bootstrap(build_ssm(theta))
        return smc.particle_filter(
            key, fk_model, readings, 200, gradients=policy
        ).log_evidence

    # ∂ log L̂_T / ∂θ for every seed
    # → (400,)
    scores = eqx.filter_jit(
        jax.vmap(jax.grad(particle_log_evidence), in_axes=(None, 0))
    )(jnp.asarray(persistence), seeds)
    standard_error = scores.std() / jnp.sqrt(scores.shape[0])
    print(
        f"{type(policy).__name__}: {scores.mean():+.2f} ± {standard_error:.2f}, "
        f"sd {scores.std():.1f}"
    )
```

```text
exact score +72.01
StopGradient: +73.77 ± 11.76, sd 235.1
ConstantIndices: +351.44 ± 4.04, sd 80.8
```

The stop-gradient estimator averages $+73.8 \pm 11.8$ against the exact $+72.0$, within one standard error.
Constant indices give $+351.4 \pm 4.0$, nearly five times the exact score, and more particles do not cure it, because the missing term is the resampling's own score and not Monte Carlo noise.
The unbiased estimator pays for its correctness with spread: one run's score has a standard deviation of 235 for a score of 72, so gradient-based fitting needs many particles or averages over runs.

## The localized filter on a field

A single mooring has a one-dimensional state.
A line of 40 moorings along the equator, each reading its own anomaly, has a 40-dimensional state and 40 independent readings per month, and that is where a plain particle filter fails.
[](#code-pf-local) simulates such a line, with anomalies that diffuse to their neighbours as they decay, and compares three estimates of the field: the exact Kalman filter, the bootstrap filter and the localized filter, both with 200 particles and the localized one with a taper radius of two moorings.

```{code-block} python
:caption: A line of 40 moorings: the global bootstrap filter collapses and the localized filter stays close to the Kalman filter.
:label: code-pf-local
# Shapes: D_x = 40 moorings; D_y = 40 readings; N_𝓔 = 200 particles; T = 30 months

moorings = 40
field_months = 30
# sᵢ, the position of each mooring along the line
# → (D_x, 1)
positions = jnp.arange(moorings, dtype=jnp.float64)[:, None]
# F = θ S, with S averaging each mooring with its two neighbours
# → (D_x, D_x)
spreading = (
    0.5 * jnp.eye(moorings)
    + 0.25 * jnp.roll(jnp.eye(moorings), 1, axis=0)
    + 0.25 * jnp.roll(jnp.eye(moorings), -1, axis=0)
)
field_map = persistence * spreading


# user
# f(x) = θ S x
class Spreading(flx.AbstractDynamics):
    def __call__(self, state, t0, t1):
        return field_map @ state


# user
# a month's new anomalies, 𝒩(0, σ_η² I)
class FieldAnomaly(flx.AbstractNoise):
    def covariance(self):
        return lx.DiagonalLinearOperator(jnp.full(moorings, model_sd**2))

    def sample(self, key, shape):
        return model_sd * jr.normal(key, (*shape, moorings))


# today (filterax)
field_ssm = smc.StateSpaceModel(
    init=smc.GaussianInit(
        jnp.zeros(moorings), lx.DiagonalLinearOperator(jnp.ones(moorings))
    ),
    transition=smc.AdditiveNoiseTransition(Spreading(), FieldAnomaly()),
    obs=smc.GaussianObs(
        lambda state: state, lx.DiagonalLinearOperator(jnp.full(moorings, obs_sd**2))
    ),
)
field_model = smc.bootstrap(field_ssm)

key_start, key_shocks, key_noise = jr.split(jr.key(3), 3)


# user
# xₜ = θ S xₜ₋₁ + 𝒩(0, σ_η² I)
def field_month(state, key):
    state = field_map @ state + model_sd * jr.normal(key, (moorings,))
    return state, state


# → (T, D_x), (T, D_y)
_, field_truth = jax.lax.scan(
    field_month, jr.normal(key_start, (moorings,)), jr.split(key_shocks, field_months)
)
field_readings = field_truth + obs_sd * jr.normal(key_noise, field_truth.shape)


# user
# the Kalman filter means, the exact reference
# → (T, D_x)
def kalman_step(carry, reading):
    mean, cov = carry
    mean = field_map @ mean
    cov = field_map @ cov @ field_map.T + model_sd**2 * jnp.eye(moorings)
    gain = cov @ jnp.linalg.inv(cov + obs_sd**2 * jnp.eye(moorings))
    mean = mean + gain @ (reading - mean)
    cov = (jnp.eye(moorings) - gain) @ cov
    return (mean, cov), mean


_, kalman_means = jax.lax.scan(
    kalman_step, (jnp.zeros(moorings), jnp.eye(moorings)), field_readings
)


# user
# √(mean (x̂ − x)²) over months and moorings, K
def rmse(means):
    return jnp.sqrt(jnp.mean((means - field_truth) ** 2))


# today (filterax)
global_run = run_filter(jr.key(4), field_model, field_readings, 200, store_history=True)
# x̂ₜ = ∑ₑ Wₜ⁽ᵉ⁾ xₜ⁽ᵉ⁾
# → (T, D_x)
global_weights = jax.nn.softmax(global_run.history.log_weights[1:], axis=-1)
global_means = jnp.einsum(
    "te,tex->tx", global_weights, global_run.history.particles[1:]
)
# today (filterax)
local_run = eqx.filter_jit(smc.localized_particle_filter)(
    jr.key(4),
    field_model,
    field_readings,
    200,
    radius=2.0,
    state_coords=positions,
    obs_coords=positions,
    store_history=True,
)
# the localized filter's particles are equally weighted
# → (T, D_x)
local_means = local_run.history.particles[1:].mean(axis=1)
print(f"RMSE: Kalman {rmse(kalman_means):.3f} K, bootstrap {rmse(global_means):.3f} K")
print(f"RMSE: localized {rmse(local_means):.3f} K")
print(f"median ESS of the bootstrap filter: {jnp.median(global_run.ess):.1f} of 200")
```

```text
RMSE: Kalman 0.182 K, bootstrap 0.503 K
RMSE: localized 0.199 K
median ESS of the bootstrap filter: 1.0 of 200
```

The bootstrap filter's median ESS is one particle: every month, one of the 200 particles explains the 40 readings far better than the rest, and the filter's error of 0.503 K is more than twice the sensor's 0.2 K.
The localized filter, with the same 200 particles, has an error of 0.199 K, within 10 % of the exact Kalman filter's 0.182 K, because each mooring's particles are weighted only by the readings within four moorings, with tapered weights, and not by all forty.
For this linear-Gaussian line the Kalman filter is the right tool; the localized filter earns its place when the readings have heavy-tailed errors or the dynamics are strongly nonlinear.

## Numerics

- **Log weights only.** Weights are never exponentiated outside a `logsumexp` or a softmax, and the ESS is computed in the log domain, so a log-evidence in the hundreds does not overflow.
- **Fixed shapes.** The number of particles is static and every array keeps its shape, so the filter runs under `jit`, `vmap` and `grad`.
- **Resampling under `vmap`.** The trigger uses `lax.cond`, which skips the gather in a single run; under `vmap`, as in [](#code-pf-agreement), it becomes a select and both branches run, so the threshold changes the statistics but not the cost.
- **A collapsed cloud.** If every weight is zero the evidence is $-\infty$, never `NaN`, and the remaining increments are zero.

## When it breaks

The weights of a bootstrap filter degenerate exponentially in the number of independent observations.
[](#code-pf-breaks) measures it directly: 500 particles drawn from a unit Gaussian prior, one update by $D_y$ independent readings of unit noise, and the median ESS over 100 draws of data and cloud.

```{code-block} python
:caption: The ESS after one bootstrap update collapses as the number of independent readings grows.
:label: code-pf-breaks
# Shapes: N_𝓔 = 500 particles; D_y readings; 100 draws


# user
# ESS of the weights 𝒩(y; x⁽ᵉ⁾, I) for x⁽ᵉ⁾ ~ 𝒩(0, I), y = x + 𝒩(0, I)
# → ()
def one_update_ess(key, size, count=500):
    key_truth, key_noise, key_cloud = jr.split(key, 3)
    truth = jr.normal(key_truth, (size,))
    reading = truth + jr.normal(key_noise, (size,))
    cloud = jr.normal(key_cloud, (count, size))
    log_weights = norm.logpdf(reading, cloud, 1.0).sum(axis=-1)
    return effective_sample_size(log_weights)


draws = jr.split(jr.key(5), 100)
for size in [1, 5, 10, 50]:
    ess = jax.jit(jax.vmap(lambda key, size=size: one_update_ess(key, size)))(draws)
    print(f"D_y = {size}: median ESS {jnp.median(ess):.1f} of 500")
```

```text
D_y = 1: median ESS 390.6 of 500
D_y = 5: median ESS 65.8 of 500
D_y = 10: median ESS 9.2 of 500
D_y = 50: median ESS 1.5 of 500
```

One reading leaves 391 of 500 particles' worth of information, ten readings leave 9, and fifty leave one or two.
A better proposal delays this, and the localized filter of [](#code-pf-local) avoids it by never letting more than a few readings weight any one variable; [chapter 21](21_feynman_kac.md) and the section above cover both.
Other limits:

- **A large Jensen gap.** When the sd of $\log \hat{L}_T$ passes about 1.5, the log-evidence is biased low by more than a nat and single runs are unreliable for model comparison. Add particles, use a proposal, or average $\hat{L}_T$ (not its log) over runs.
- **Noisy gradients.** The stop-gradient score is unbiased but, as [](#code-pf-gradients) shows, its spread can be several times its size.
- **No evidence from the localized filter.** Its `log_evidence` is `NaN`, so it cannot drive [chapter 25](25_particle_mcmc.md).

## When the particle filter is the right answer

Use `particle_filter` when the state is small enough, or the observations few enough per step, that a few hundred to a few thousand particles keep the ESS healthy, and the model is nonlinear or the errors non-Gaussian, so that a Kalman filter's moments would mislead.
Use it whenever the evidence itself is the goal, for model comparison or for [chapter 25](25_particle_mcmc.md).
Use `localized_particle_filter` for a geophysical field with many local observations and a non-Gaussian error, where the LETKF of [chapter 8](08_letkf.md) is the alternative.
For a linear-Gaussian model, use the Kalman filter of [chapter 17](17_exact_references.md): it is exact and cheaper.

## See also

- [Chapter 21](21_feynman_kac.md): the Feynman–Kac model and its constructors
- [Chapter 23](23_particle_smoothers.md): smoothing from the filter's history
- [Chapter 25](25_particle_mcmc.md): parameters from the evidence estimate
- [Chapter 8](08_letkf.md): the LETKF and the Gaspari–Cohn taper the localized filter shares
- [Chapter 14](14_differentiable.md): gradients through the ensemble filters
- [API: Sequential Monte Carlo](https://jejjohnson.github.io/filterax/reference/smc/)
