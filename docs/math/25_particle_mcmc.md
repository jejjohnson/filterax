---
numbering:
  enumerator: "25.%s"
---

# Particle MCMC: PMMH and particle Gibbs

The persistence of the mooring's anomaly, $\theta$ in [](#eq-fk-ar1), sets how many months a warm event lasts, and it is the number a climate study wants from the record, with its uncertainty.
The posterior $p(\theta \mid y_{1:T}) \propto p(\theta) p(y_{1:T}; \theta)$ needs the likelihood of the whole record at each $\theta$, with the hidden anomalies integrated out.
For this linear-Gaussian model a Kalman filter gives it exactly.
For a Student-t sensor or a nonlinear model only the particle filter's estimate $\hat{L}_T(\theta)$ is available, and it is noisy.

The surprise of particle MCMC {cite:p}`andrieu2010particle` is that a noisy likelihood is enough: a Metropolis–Hastings chain that uses $\hat{L}_T(\theta)$ in place of the likelihood samples the exact posterior, for any number of particles, provided one rule is kept.
This chapter derives particle marginal Metropolis–Hastings (PMMH) and the rule, then particle Gibbs, which alternates a conditional particle filter with a draw of $\theta$, and ends with how to choose the number of particles.

## Particle marginal Metropolis–Hastings

PMMH proposes $\gvect{\theta}' = \gvect{\theta} + \mat{C} \gvect{\xi}$ with $\gvect{\xi} \sim \mathcal{N}(\vect{0}, \mat{I})$, runs one particle filter at $\gvect{\theta}'$, and accepts with probability

$$\alpha(\gvect{\theta}, \gvect{\theta}') = \min\left(1, \frac{p(\gvect{\theta}') \hat{L}_T(\gvect{\theta}')}{p(\gvect{\theta}) \hat{L}_T(\gvect{\theta})}\right),$$ (eq-pmcmc-accept)

where $\mat{C} \in \mathbb{R}^{D_\theta \times D_\theta}$ is the lower Cholesky factor of the random walk's covariance and $\hat{L}_T(\gvect{\theta})$ is the estimate stored when the current $\gvect{\theta}$ was accepted.

### Why a noisy likelihood gives the exact posterior

Write $\vect{u}$ for all the random numbers one filter run uses, with density $m(\vect{u})$, so that $\hat{L}_T(\gvect{\theta}, \vect{u})$ is a deterministic function of both.
PMMH is then an ordinary Metropolis–Hastings chain on the pair $(\gvect{\theta}, \vect{u})$, with proposal $q(\gvect{\theta}' \mid \gvect{\theta}) m(\vect{u}')$ and target

$$\bar{\pi}(\gvect{\theta}, \vect{u}) \propto p(\gvect{\theta}) \hat{L}_T(\gvect{\theta}, \vect{u}) m(\vect{u}),$$ (eq-pmcmc-extended)

whose acceptance ratio is exactly [](#eq-pmcmc-accept), because $m$ cancels.
Integrating over $\vect{u}$, unbiasedness $\int \hat{L}_T(\gvect{\theta}, \vect{u}) m(\vect{u}) \mathrm{d}\vect{u} = L_T(\gvect{\theta})$ ([chapter 22](22_particle_filter.md)) leaves the $\gvect{\theta}$-marginal $p(\gvect{\theta}) L_T(\gvect{\theta})$, the exact posterior.
The argument needs the current $\vect{u}$ to stay with the current $\gvect{\theta}$ until a move is accepted.

**The stored-estimate rule.** The chain must reuse the stored $\hat{L}_T(\gvect{\theta})$ and never run a fresh filter at the current $\gvect{\theta}$.
Recomputing it draws a new $\vect{u}$ for the current state, which is no longer a Metropolis–Hastings move on [](#eq-pmcmc-extended), and the chain then targets a different distribution.
`pmmh` keeps $(\gvect{\theta}, \log \hat{L}_T(\gvect{\theta}))$ in its `lax.scan` carry, so a chain of $S$ steps runs $S + 1$ filters, and [](#code-pmcmc-algorithm) measures what breaking the rule costs.

### Choosing the number of particles

The number of particles does not change the target, only how well the chain mixes.
When $\log \hat{L}_T$ is noisy, a lucky overestimate at the current $\gvect{\theta}$ makes every proposal look worse, and the chain sticks.
{cite:t}`doucet2015efficient` balance that against the cost of more particles and recommend choosing $N_\mathcal{E}$ so that the standard deviation of $\log \hat{L}_T$ near the posterior mode is about 1.0 to 1.7.
`log_evidence_sd(key, model, observations, num_particles)` measures it from independent filter runs.

## Particle Gibbs

Particle Gibbs alternates two draws: a state path given $\gvect{\theta}$, from a conditional particle filter, and $\gvect{\theta}$ given that path, from its full conditional:

$$\vect{x}_{0:T} \sim \mathrm{CSMC}(\cdot \mid \vect{x}_{0:T}^\text{ref}, \gvect{\theta}), \qquad \gvect{\theta} \sim p(\gvect{\theta} \mid \vect{x}_{0:T}, \vect{y}_{1:T}),$$ (eq-pmcmc-gibbs)

where $\vect{x}_{0:T}^\text{ref} \in \mathbb{R}^{(T+1) \times D_x}$ is the previous sweep's path.
Conditional SMC is a particle filter in which one particle is pinned to the reference path at every step: resampling keeps its ancestor (`integrix.expect.resample_conditional`), and its move is overwritten by the reference state.
A new path is then drawn from the filter's history by backward sampling ([chapter 23](23_particle_smoothers.md)), which leaves $p(\vect{x}_{0:T} \mid \vect{y}_{1:T}, \gvect{\theta})$ invariant for any number of particles {cite:p}`andrieu2010particle` and mixes much better than tracing the genealogy, because the new path is not tied to the reference at early times {cite:p}`chopin2015particle`.

For the mooring, with a prior $\theta \sim \mathcal{N}(0, 1)$, the full conditional of the persistence given a path is Gaussian, since the path is a regression of $x_t$ on $x_{t-1}$:

$$\theta \mid x_{0:T} \sim \mathcal{N}\left(\frac{\sum_t x_t x_{t-1} / \sigma_\eta^2}{\Lambda_\theta}, \frac{1}{\Lambda_\theta}\right), \qquad \Lambda_\theta = 1 + \frac{\sum_t x_{t-1}^2}{\sigma_\eta^2},$$ (eq-pmcmc-conjugate)

where the sums run over $t = 1, \dots, T$ and $\Lambda_\theta$ is a scalar precision.
Particle Gibbs needs such a draw, from the caller's `update_params`, and needs the model's transition density for backward sampling; PMMH needs neither, only the filter.

## Implementation in filterax

`pmmh(key, log_prior, build_model, observations, init_params, num_particles=, num_samples=, proposal_scale=)` takes a function from $\gvect{\theta}$ to a Feynman–Kac model, so any constructor of [chapter 21](21_feynman_kac.md) works.
`particle_gibbs(key, build_model, update_params, observations, init_params, num_particles=, num_samples=)` takes the full-conditional draw as `update_params(key, path, params)`.
Both run under one `lax.scan` and are not jitted; the caller jits once.
Neither differentiates, so both run their filters with `ConstantIndices`.

```{code-block} python
:caption: The exact posterior of the persistence on a grid, and the spread of the log-evidence at its mean for three particle counts.
:label: code-pmcmc-setup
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

# Shapes: T = 48 months; D_θ = 1 persistence; D_x = 1 anomaly (K); D_y = 1 reading (K)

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


# user
# log p(y₁:T; θ) by a scalar Kalman filter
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


# p(θ | y₁:T) ∝ 𝒩(θ; 0, 1) p(y₁:T; θ) on a grid
# → (G,)
grid = jnp.linspace(-3.0, 3.0, 6001)
log_joint = jax.vmap(lambda theta: kalman_log_evidence(theta, readings))(grid)
grid_weights = jax.nn.softmax(log_joint + norm.logpdf(grid))
exact_mean = grid_weights @ grid
exact_sd = jnp.sqrt(grid_weights @ (grid - exact_mean) ** 2)
print(f"exact posterior: θ = {exact_mean:.3f} ± {exact_sd:.3f}")


# user
# the bootstrap model at θ
def build_model(params: Float[Array, " param"]) -> smc.FeynmanKac:
    return smc.bootstrap(build_ssm(params[0]))


# user
# log p(θ) = log 𝒩(θ; 0, 1)
def log_prior(params: Float[Array, " param"]) -> Float[Array, ""]:
    return norm.logpdf(params[0])


mode_model = build_model(jnp.array([exact_mean]))
for count in [10, 50, 200]:
    # today (filterax)
    # sd of log L̂_T over 32 runs
    spread = eqx.filter_jit(smc.log_evidence_sd)(jr.key(3), mode_model, readings, count)
    print(f"{count} particles: sd of log L̂_T {spread:.2f}")
```

```text
exact posterior: θ = 0.975 ± 0.032
10 particles: sd of log L̂_T 6.90
50 particles: sd of log L̂_T 0.93
200 particles: sd of log L̂_T 0.62
```

The four-year record puts the persistence at $0.975 \pm 0.032$ per month, higher than the 0.9 the data were simulated with, which is what 48 noisy months can say.
At the posterior mean, 10 particles give a log-evidence spread of 6.9, far above the recommended 1.0 to 1.7, while 50 particles give 0.93, just below it, and 200 give 0.62.
Any count from about 50 up mixes well; the chain below uses 100, and the extra particles cost little on a 48-month record.
A real mooring's readings drop in for `readings`, and a Student-t `obs` in `build_ssm` changes nothing else in the chapter.

```{code-block} python
:caption: PMMH with 100 particles per filter, against the exact posterior.
:label: code-pmcmc-pmmh
# Shapes: S = 3000 steps; D_θ = 1

# today (filterax)
# α = min(1, p(θ′) L̂(θ′) / p(θ) L̂(θ)), L̂(θ) stored
chain = eqx.filter_jit(smc.pmmh)(
    jr.key(4),
    log_prior,
    build_model,
    readings,
    jnp.array([0.5]),
    num_particles=100,
    num_samples=3000,
    proposal_scale=jnp.array([[0.1]]),
)
# drop the first 500 steps as burn-in
# → (2500,)
kept = chain.samples[500:, 0]
print(f"PMMH: θ = {kept.mean():.3f} ± {kept.std():.3f}, ", end="")
print(f"acceptance {chain.accepted[500:].mean():.3f}")
```

```text
PMMH: θ = 0.979 ± 0.031, acceptance 0.207
```

PMMH puts the persistence at $0.979 \pm 0.031$ against the exact $0.975 \pm 0.032$, with 21 % of proposals accepted, from 3,001 particle filters and no Kalman filter.

## Algorithm

[](#code-pmcmc-algorithm) writes PMMH by hand around `particle_filter`, with a switch that breaks the stored-estimate rule by running a fresh filter at the current $\theta$ at every step.
Both chains use 20 particles, where the spread of $\log \hat{L}_T$ is large enough for the difference to show.

```{code-block} python
:caption: PMMH by hand, keeping the stored estimate and recomputing it, at 20 particles.
:label: code-pmcmc-algorithm
# user
# log L̂_T(θ) from one bootstrap filter
# → ()
def particle_log_evidence(key, theta, count):
    return smc.particle_filter(
        key,
        smc.bootstrap(build_ssm(theta)),
        readings,
        count,
        gradients=smc.ConstantIndices(),
    ).log_evidence


# user
# random-walk PMMH; recompute=True breaks the stored-estimate rule
# → (S,)
def pmmh_by_hand(key, count, steps, recompute):
    key_first, key_steps = jr.split(key)

    def step(carry, step_key):
        theta, log_likelihood = carry
        key_propose, key_filter, key_current, key_accept = jr.split(step_key, 4)
        # θ′ = θ + 0.1 ξ
        proposal = theta + 0.1 * jr.normal(key_propose)
        proposal_log_likelihood = particle_log_evidence(key_filter, proposal, count)
        if recompute:
            # wrong: a fresh estimate at the current θ
            log_likelihood = particle_log_evidence(key_current, theta, count)
        log_ratio = (
            norm.logpdf(proposal)
            + proposal_log_likelihood
            - norm.logpdf(theta)
            - log_likelihood
        )
        accept = jnp.log(jr.uniform(key_accept)) < log_ratio
        theta = jnp.where(accept, proposal, theta)
        log_likelihood = jnp.where(accept, proposal_log_likelihood, log_likelihood)
        return (theta, log_likelihood), theta

    start = jnp.asarray(0.9)
    first = particle_log_evidence(key_first, start, count)
    _, samples = jax.lax.scan(step, (start, first), jr.split(key_steps, steps))
    return samples


for recompute in [False, True]:
    samples = eqx.filter_jit(pmmh_by_hand)(jr.key(6), 20, 4000, recompute)[500:]
    name = "recomputed" if recompute else "stored"
    print(f"{name}: θ = {samples.mean():.3f} ± {samples.std():.3f}")
```

```text
stored: θ = 0.969 ± 0.033
recomputed: θ = 0.972 ± 0.047
```

With the stored estimate, the chain's spread of 0.033 matches the exact 0.032, even with 20 particles.
Recomputing the current estimate at every step inflates the spread to 0.047, half again as wide as the posterior: each fresh estimate gives the current $\theta$ a new chance to look unlikely, so the chain leaves good values too easily.
The recomputing chain also runs twice as many filters.

## Agreement with the exact posterior

[](#code-pmcmc-pmmh) already compared PMMH with the grid posterior.
[](#code-pmcmc-gibbs) runs particle Gibbs with 50 particles and the conjugate draw of [](#eq-pmcmc-conjugate), and compares it with the same posterior.

```{code-block} python
:caption: Particle Gibbs with conditional SMC, backward sampling and the conjugate draw of the persistence.
:label: code-pmcmc-gibbs
# user
# θ | x₀:T ~ 𝒩(∑ xₜ xₜ₋₁ / σ_η² / Λ, 1 / Λ), Λ = 1 + ∑ xₜ₋₁² / σ_η²
# (T + 1, D_x) → (D_θ,)
def update_params(key, path, params):
    previous, current = path[:-1, 0], path[1:, 0]
    precision = 1.0 + previous @ previous / model_sd**2
    mean = previous @ current / model_sd**2 / precision
    return jnp.array([mean + jr.normal(key) / jnp.sqrt(precision)])


# today (filterax)
# x₀:T ~ CSMC(· | x₀:T^ref, θ), then θ ~ p(θ | x₀:T)
sweeps = eqx.filter_jit(smc.particle_gibbs)(
    jr.key(5),
    build_model,
    update_params,
    readings,
    jnp.array([0.5]),
    num_particles=50,
    num_samples=1000,
)
# drop the first 100 sweeps
# → (900,)
gibbs = sweeps.samples[100:, 0]
print(f"particle Gibbs: θ = {gibbs.mean():.3f} ± {gibbs.std():.3f}")
print(sweeps.paths.shape)
```

```text
particle Gibbs: θ = 0.976 ± 0.031
(1000, 49, 1)
```

Particle Gibbs puts the persistence at $0.976 \pm 0.031$, in agreement with the exact posterior and with PMMH, and it returns a path of all 49 states with every sweep, a draw from the joint posterior of the anomalies and the persistence.

## When it breaks

Too few particles do not bias PMMH, but they can stop it.
[](#code-pmcmc-breaks) runs the chain of [](#code-pmcmc-pmmh) with 5 particles per filter instead of 100 and measures the longest run of rejected proposals after burn-in.

```{code-block} python
:caption: With 5 particles per filter, the chain sticks for thousands of steps.
:label: code-pmcmc-breaks
for count in [100, 5]:
    # today (filterax)
    result = eqx.filter_jit(smc.pmmh)(
        jr.key(4),
        log_prior,
        build_model,
        readings,
        jnp.array([0.5]),
        num_particles=count,
        num_samples=3000,
        proposal_scale=jnp.array([[0.1]]),
    )
    accepted = result.accepted[500:]
    # the longest run of rejections, from the indices of the acceptances
    # → ()
    moves = jnp.concatenate(
        [jnp.array([-1]), jnp.nonzero(accepted)[0], jnp.array([accepted.shape[0]])]
    )
    longest = int(jnp.max(jnp.diff(moves)) - 1)
    print(f"{count} particles: acceptance {accepted.mean():.4f}, ", end="")
    print(f"longest run of rejections {longest} of 2500, ", end="")
    print(f"θ = {result.samples[500:, 0].mean():.3f} ± {result.samples[500:, 0].std():.3f}")
```

```text
100 particles: acceptance 0.2068, longest run of rejections 83 of 2500, θ = 0.979 ± 0.031
5 particles: acceptance 0.0008, longest run of rejections 2046 of 2500, θ = 0.953 ± 0.012
```

With 5 particles the chain accepted 2 of 2,500 proposals and sat on one value for 2,046 steps in a row, because one overestimated $\hat{L}_T$ made every later proposal look worse.
Its summary, $0.953 \pm 0.012$, is wrong not because the target is wrong but because the chain has not explored it; given enough steps it would converge, but the number of steps needed is out of reach.
With 100 particles the longest stall is 83 steps.

Other limits:

- **Cost.** Every PMMH step runs one particle filter over the whole record, so a chain of thousands of steps on a long record is expensive; the number of particles, set by [](#code-pmcmc-setup), multiplies it.
- **Many parameters.** A random walk on $\gvect{\theta}$ mixes slowly as $D_\theta$ grows. Particle Gibbs scales better when the full conditional of $\gvect{\theta}$ is available.
- **A localized filter.** It returns no evidence, so it cannot drive PMMH.
- **Noisy evidence from fixed random numbers is something else.** Fixing $\vect{u}$ across evaluations makes $\log \hat{L}_T$ a smooth function for an optimiser or for NUTS, but the chain then samples a different posterior; that is why `pmmh` is separate from a particle likelihood factor.

## When particle MCMC is the right answer

Use `pmmh` when the parameters are few, the model can be simulated and its observation density evaluated, and the exact posterior matters more than the run time; choose the particle count with `log_evidence_sd` first.
Use `particle_gibbs` when the full conditional of the parameters given a path is available, as for the persistence and the noise variances of a linear model with conjugate priors, and when the model has a transition density.
For a linear-Gaussian model, a Metropolis chain on the exact Kalman likelihood is cheaper and has no particles to tune.

## See also

- [Chapter 21](21_feynman_kac.md): the models `build_model` returns
- [Chapter 22](22_particle_filter.md): the evidence estimate and why it is unbiased
- [Chapter 23](23_particle_smoothers.md): backward sampling, the path draw of particle Gibbs
- [Chapter 24](24_tempered_smc.md): a weighted sampler for static parameters
- [API: Sequential Monte Carlo](https://jejjohnson.github.io/filterax/reference/smc/)
