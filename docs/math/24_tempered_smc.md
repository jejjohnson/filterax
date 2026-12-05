---
numbering:
  enumerator: "24.%s"
---

# Tempered SMC: from the prior to the posterior

A methane source sits somewhere upwind of three sensors that lie along the expected plume axis, at increasing distances downwind.
The wind direction is known only roughly, so the source may sit to the left or the right of that axis, and the sensors cannot tell which: under a Gaussian plume, the enhancement at a sensor on the axis depends on the source's crosswind offset only through its square.
The posterior over the offset therefore has two modes, one on each side, with equal mass.
The ensemble Kalman inversion of [chapter 9](09_ensemble_kalman_processes.md) moves every member along one gain built from the covariance of the offset with the predicted enhancements, and on a problem symmetric about zero that covariance is close to zero, so EKI barely moves.
A weighted method keeps both modes, because the weights are ratios of likelihoods and owe nothing to the first two moments.

This chapter derives tempered sequential Monte Carlo, which walks a cloud of particles from the prior to the posterior through a sequence of tempered distributions.
It writes the tempered path, the incremental weights and the evidence they estimate, the ESS rule that picks each step, and the two MCMC moves that restore diversity after resampling.
It ends with the link to EKI: both methods solve the same tempered sequence on the same clock, which is why one scheduler protocol steps both.

## The tempered path

The unknown is $\gvect{\theta} \in \mathbb{R}^{D_\theta}$, the forward map $G(\gvect{\theta}) \in \mathbb{R}^{D_y}$ predicts the data $\vect{y} \in \mathbb{R}^{D_y}$, and the errors are Gaussian with covariance $\gmat{\Sigma}_\varepsilon \in \mathbb{R}^{D_y \times D_y}$.
The posterior is the prior times the exponential of minus the data misfit,

$$p(\gvect{\theta} \mid \vect{y}) \propto p(\gvect{\theta}) \exp(-\Phi(\gvect{\theta})), \qquad \Phi(\gvect{\theta}) = \frac{1}{2} \Vert \vect{y} - G(\gvect{\theta}) \Vert^2_{\gmat{\Sigma}_\varepsilon^{-1}},$$ (eq-tsmc-posterior)

where $\Phi$ is a scalar.
Going from the prior to the posterior in one importance-sampling step fails when the data are informative, for the reason [chapter 22](22_particle_filter.md) measured: the weights collapse onto a few particles.
Tempering takes the step in pieces {cite:p}`delmoral2006sequential`, through the distributions

$$\pi_n(\gvect{\theta}) \propto p(\gvect{\theta}) \exp(-\lambda_n \Phi(\gvect{\theta})), \qquad 0 = \lambda_0 < \lambda_1 < \dots < \lambda_K = 1,$$ (eq-tsmc-path)

where $\lambda_n \in [0, 1]$ is the temperature of stage $n$ and $K$ the number of stages.
$\pi_0$ is the prior and $\pi_K$ the posterior.

## One stage: reweight, resample, move

Particles $\gvect{\theta}^{(e)}$ that sample $\pi_{n-1}$ become a weighted sample of $\pi_n$ with the incremental weights

$$\log w_n^{(e)} = -\Delta\lambda_n \Phi(\gvect{\theta}^{(e)}), \qquad \Delta\lambda_n = \lambda_n - \lambda_{n-1},$$ (eq-tsmc-weights)

because $\pi_n / \pi_{n-1} \propto \exp(-\Delta\lambda_n \Phi)$.
The mean of these weights estimates the ratio of the normalising constants of $\pi_n$ and $\pi_{n-1}$, so the evidence accumulates as in [](#eq-pf-evidence):

$$\log \hat{Z}_n = \log \hat{Z}_{n-1} + \mathrm{logsumexp}_e \log w_n^{(e)} - \log N_\mathcal{E},$$ (eq-tsmc-evidence)

where $\log \hat{Z}_0 = -\frac{1}{2} \log \det(2 \pi \gmat{\Sigma}_\varepsilon)$ is the Gaussian likelihood's constant, so that $\hat{Z}_K$ is unbiased for $p(\vect{y})$ when the prior is normalised.
The particles are then resampled, which leaves copies, and moved by an MCMC kernel that leaves $\pi_n$ invariant, which spreads the copies apart again.
The move is what makes tempered SMC exact as $N_\mathcal{E} \to \infty$ for any posterior, and it is also its cost: every MCMC step evaluates $G$ once per particle.

## The ESS rule for the step

A step that is too large collapses the weights; one that is too small wastes stages.
Adaptive tempering {cite:p}`jasra2011inference` picks $\Delta\lambda_n$ so that the incremental weights keep a fixed fraction $\kappa$ of the particles:

$$\mathrm{ESS}(\Delta\lambda) = \frac{\left(\sum_e \exp(-\Delta\lambda \Phi^{(e)})\right)^2}{\sum_e \exp(-2 \Delta\lambda \Phi^{(e)})} = \kappa N_\mathcal{E},$$ (eq-tsmc-ess-rule)

where $\Phi^{(e)} = \Phi(\gvect{\theta}^{(e)})$.
The ESS falls monotonically from $N_\mathcal{E}$ at $\Delta\lambda = 0$, so a bisection on $[0, 1 - \lambda_{n-1}]$ finds the root, and when even the whole remaining step keeps the ESS above $\kappa N_\mathcal{E}$, that step is taken and $\lambda$ lands exactly on 1.
The rule reads nothing but the misfits, which are computed from the forward evaluations the particles already have.

## The moves

`RandomWalkMH(steps)` runs a random-walk Metropolis chain on every particle,

$$\gvect{\theta}' = \gvect{\theta} + s \mat{C} \gvect{\xi}, \qquad \gvect{\xi} \sim \mathcal{N}(\vect{0}, \mat{I}), \qquad \text{accepted with probability} \ \min\left(1, \frac{\pi_n(\gvect{\theta}')}{\pi_n(\gvect{\theta})}\right),$$ (eq-tsmc-rwmh)

where $\mat{C} \in \mathbb{R}^{D_\theta \times D_\theta}$ is the Cholesky factor of the weighted cloud's covariance and $s = 2.38 / \sqrt{D_\theta}$ the optimal-scaling factor.
The proposal adapts to the cloud at every stage, which is free, since the cloud is a sample of the current target.

`WasteFree(chain_length=P)` resamples only $N_\mathcal{E} / P$ particles, runs each through $P - 1$ Metropolis steps, and keeps every state of every chain as the next cloud {cite:p}`dau2022waste`.
No MCMC step is thrown away, so a stage costs $N_\mathcal{E}$ forward evaluations instead of $N_\mathcal{E}$ times the number of steps.
The price is correlation: the states of one chain are not independent, and a cloud of $N_\mathcal{E} / P$ chains has fewer independent starting points.

## EKI's problem on EKI's clock

EKI solves the same tempered sequence.
Its `algo_time` is $\lambda_n$ and its step $\Delta t_n$ is $\Delta\lambda_n$, and its update with the noise inflated by $1 / \Delta t_n$ is the Kalman form of the move from $\pi_{n-1}$ to $\pi_n$ when $G$ is linear and the prior Gaussian {cite:p}`iglesias2013ensemble`.
`DataMisfitController` ([chapter 9](09_ensemble_kalman_processes.md)) picks $\Delta t_n$ from the mean and variance of the same misfits $\Phi^{(e)}$ that [](#eq-tsmc-ess-rule) uses.
Both rules read only what `ProcessState` holds (particles, forward evaluations, data, noise covariance and `algo_time`), so `ESSScheduler` is an `AbstractScheduler` like the others, and it steps `filterax.processes.EKI` as well as `TemperedSMC`.
The methods differ in the move: EKI's Kalman move is exact for a linear-Gaussian problem and biased otherwise, and it collapses the ensemble to a point in its deterministic form; the SMC move is exact for any posterior in the limit of many particles, and costs MCMC steps.

:::{table} The pieces of tempered SMC.
:label: tbl-tsmc-pieces

| Piece | Rung | Kind | Used by |
| --- | --- | --- | --- |
| `TemperedSMCState` | structure | `ProcessState`'s fields with log-weights, $\log \hat{Z}$ and the acceptance | `TemperedSMC` |
| `misfits` | primitive | $\Phi^{(e)}$ through a structured solve | `ESSScheduler`, `TemperedSMC` |
| `ESSScheduler` | strategy | [](#eq-tsmc-ess-rule) by bisection | `TemperedSMC`, `filterax.processes.EKI` |
| `RandomWalkMH`, `WasteFree` | strategy | the MCMC move | `TemperedSMC` |
| `Systematic` and the other resamplers | strategy | [](#eq-pf-inverse-cdf) | `TemperedSMC` |
| `TemperedSMC` | algorithm | one stage per `update` | `TemperedSMCModel` |
| `TemperedSMCModel` | step | the adaptive loop until $\lambda = 1$ | the caller |
:::

## Implementation in filterax

`TemperedSMC` is an `AbstractProcess` with EKI's `init` and `update(state, forward_evals, key=...)`.
It holds the forward map as well, because its MCMC move evaluates it; the state it returns carries the forward evaluations of the moved particles, so a loop does not evaluate them twice.
`TemperedSMCModel.run` owns the loop, which is Python because the number of stages depends on the data; each stage is one jitted call.

The example is the plume of the opening, with three sensors on the expected axis, a source 0.6 km to one side, and a standard Gaussian prior on the offset in kilometres.

:::{table} The plume problem's symbols. The values are toy values chosen for the example.
:label: tbl-tsmc-symbols

| Symbol | Shape | Unit | Meaning | Value |
| --- | --- | --- | --- | --- |
| $\theta$ | scalar | km | the source's crosswind offset from the expected axis | 0.6, unknown to the inversion |
| $A_k$ | $\mathbb{R}^{3}$ | ppm | the on-axis enhancement at sensor $k$ for a source on the axis | 1.0, 0.6, 0.4 |
| $\sigma_k$ | $\mathbb{R}^{3}$ | km | the plume's crosswind width at sensor $k$ | 0.3, 0.5, 0.7 |
| $\sigma_\varepsilon$ | scalar | ppm | the sensors' error | 0.03 |
| $G_k(\theta)$ | $\mathbb{R}^{3}$ | ppm | $A_k \exp(-\theta^2 / 2 \sigma_k^2)$, the predicted enhancement | |
:::

```{code-block} python
:caption: Tempered SMC on the two-sided plume, against the exact posterior on a grid.
:label: code-tsmc-run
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

# Shapes: N_𝓔 = 500 particles; D_θ = 1 offset (km); D_y = 3 sensors (ppm)

# the toy values of the table above
amplitude = jnp.array([1.0, 0.6, 0.4])  # A_k, ppm
width = jnp.array([0.3, 0.5, 0.7])  # σ_k, km
noise_sd = 0.03  # σ_ε, ppm
true_offset = 0.6  # θ, km


# user
# G_k(θ) = A_k exp(−θ² / 2σ_k²)
# (D_θ,) → (D_y,)
def plume(offset: Float[Array, " param"]) -> Float[Array, " sensor"]:
    return amplitude * jnp.exp(-0.5 * (offset[0] / width) ** 2)


# user
# log p(θ) = log 𝒩(θ; 0, 1 km²)
def log_prior(offset: Float[Array, " param"]) -> Float[Array, ""]:
    return norm.logpdf(offset[0], 0.0, 1.0)


# y = G(θ) + ε
# → (D_y,)
readings = plume(jnp.array([true_offset])) + noise_sd * jr.normal(jr.key(0), (3,))
# today (lineax)
# Σ_ε = σ_ε² I
noise = lx.DiagonalLinearOperator(jnp.full(3, noise_sd**2))
# θ⁽ᵉ⁾ ~ p(θ)
# → (N_𝓔, D_θ)
prior_draws = jr.normal(jr.key(1), (500, 1))

# the exact posterior on a fine grid of offsets
# → (G,)
grid = jnp.linspace(-4.0, 4.0, 20001)
spacing = grid[1] - grid[0]
log_joint = jax.vmap(
    lambda offset: norm.logpdf(readings, plume(offset[None]), noise_sd).sum()
    + norm.logpdf(offset)
)(grid)
exact_log_evidence = logsumexp(log_joint) + jnp.log(spacing)
posterior = jnp.exp(log_joint - exact_log_evidence) * spacing
exact_side = posterior[grid > 0].sum()
exact_distance = posterior @ jnp.abs(grid)
print(f"exact: log p(y) {exact_log_evidence:.3f}, P(θ > 0) {exact_side:.3f}, ", end="")
print(f"E|θ| {exact_distance:.3f} km")

# today (filterax)
process = smc.TemperedSMC(
    log_prior=log_prior, forward_fn=plume, rejuvenation=smc.RandomWalkMH(steps=20)
)
# today (filterax)
# stages until λ = 1, each with Δλₙ from the ESS rule
state = smc.TemperedSMCModel(process).run(jr.key(2), prior_draws, readings, noise)
offsets = state.particles[:, 0]
print(f"SMC: {int(state.step)} stages, log Ẑ {state.log_evidence:.3f}, ", end="")
print(f"P(θ > 0) {(offsets > 0).mean():.3f}, E|θ| {jnp.abs(offsets).mean():.3f} km")
print(f"acceptance in the last stage {state.acceptance:.3f}")
```

```text
exact: log p(y) 2.618, P(θ > 0) 0.500, E|θ| 0.605 km
SMC: 4 stages, log Ẑ 2.548, P(θ > 0) 0.494, E|θ| 0.606 km
acceptance in the last stage 0.035
```

The exact posterior puts half its mass on each side and places the source 0.605 km from the axis on average.
Tempered SMC reached $\lambda = 1$ in four stages and kept both modes, with 49.4 % of the particles on the positive side, a mean distance of 0.606 km, and a log-evidence of 2.548 against the exact 2.618.
The acceptance rate of 3.5 % in the last stage is low because the random walk's covariance comes from a cloud that spans both modes, so most proposals land in the empty gap between them; the twenty steps per stage are what still spread the particles within each mode.
The readings of real sensors drop in for `readings`, and a plume model from a dispersion code for `plume`.

[](#code-tsmc-eki) runs EKI on the same problem, once with its own `DataMisfitController` and once with `ESSScheduler`, the scheduler tempered SMC just used.

```{code-block} python
:caption: EKI on the two-sided plume, stepped by its own scheduler and by the ESS rule.
:label: code-tsmc-eki
for scheduler in [flx.DataMisfitController(), smc.ESSScheduler(target=0.5)]:
    # today (filterax)
    eki = flx.processes.EKI(scheduler=scheduler)
    eki_state = eki.init(prior_draws, readings, noise)
    eki_update = eqx.filter_jit(eki.update)
    while eki_state.algo_time < 1.0 - 1e-12:
        # G(θ⁽ᵉ⁾)
        # → (N_𝓔, D_y)
        forward_evals = jax.vmap(plume)(eki_state.particles)
        eki_state = eki_update(eki_state, forward_evals)
    members = eki_state.particles[:, 0]
    print(f"EKI, {type(scheduler).__name__}: {int(eki_state.step)} steps, ", end="")
    print(f"P(θ > 0) {(members > 0).mean():.3f}, sd {members.std():.3f} km")
```

```text
EKI, DataMisfitController: 87 steps, P(θ > 0) 0.448, sd 1.023 km
EKI, ESSScheduler: 50 steps, P(θ > 0) 0.446, sd 1.023 km
```

EKI ends where the prior put it, with a spread of 1.02 km where the posterior's two modes are each a few tens of metres wide.
The gain is built from the sample covariance between the offset and the predicted enhancements, which is near zero for a forward map that is even in $\theta$, so each step barely moves the members; the scheduler changes how many steps it takes to reach $\lambda = 1$, 87 or 50, and not where the members end.
The ESS rule stepped both processes, which is what the shared scheduler protocol allows.

## Algorithm

[](#code-tsmc-algorithm) writes the whole sampler by hand: the bisection of [](#eq-tsmc-ess-rule), the reweighting and evidence of [](#eq-tsmc-weights) and [](#eq-tsmc-evidence), multinomial resampling, and twenty random-walk Metropolis steps of [](#eq-tsmc-rwmh) per stage.

```{code-block} python
:caption: Tempered SMC by hand on the plume problem.
:label: code-tsmc-algorithm
# Shapes: N_𝓔 = 500 particles; D_θ = 1


# user
# Φ(θ) = ½ ‖y − G(θ)‖² / σ_ε²
# (D_θ,) → ()
def misfit(offset):
    return 0.5 * jnp.sum(((readings - plume(offset)) / noise_sd) ** 2)


# user
# Δλ with ESS(Δλ) = κ N_𝓔, by bisection on [0, 1 − λ]
# (N_𝓔,) → ()
def ess_step(phi, remaining, target=0.5):
    def ess_fraction(step):
        log_weights = -step * phi
        log_ess = 2 * logsumexp(log_weights) - logsumexp(2 * log_weights)
        return jnp.exp(log_ess) / phi.shape[0]

    if ess_fraction(remaining) >= target:
        return remaining
    low, high = 0.0, remaining
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if ess_fraction(middle) >= target else (low, middle)
    return low


# user
# reweight, resample, move until λ = 1
def tempered_by_hand(key, particles, steps=20):
    count, size = particles.shape
    temperature, stages = 0.0, 0
    # log Ẑ₀ = −½ log det(2π Σ_ε)
    log_evidence = -0.5 * readings.shape[0] * jnp.log(2 * jnp.pi * noise_sd**2)
    while temperature < 1.0:
        key, key_resample, key_move = jr.split(key, 3)
        # → (N_𝓔,)
        phi = jax.vmap(misfit)(particles)
        step = ess_step(phi, 1.0 - temperature)
        # log wₙ = −Δλₙ Φ, log Ẑₙ = log Ẑₙ₋₁ + logsumexp log wₙ − log N_𝓔
        log_weights = -step * phi
        log_evidence = log_evidence + logsumexp(log_weights) - jnp.log(count)
        temperature = min(temperature + step, 1.0)
        # C, the Cholesky factor of the weighted cloud's covariance
        # → (D_θ, D_θ)
        weights = jax.nn.softmax(log_weights)
        centred = particles - weights @ particles
        factor = jnp.linalg.cholesky((weights[:, None] * centred).T @ centred)
        factor = 2.38 / jnp.sqrt(size) * factor
        # multinomial resampling
        # → (N_𝓔, D_θ)
        particles = particles[jr.categorical(key_resample, log_weights, shape=(count,))]

        # log πₙ(θ) = log p(θ) − λₙ Φ(θ)
        def log_target(offset, temperature=temperature):
            return log_prior(offset) - temperature * misfit(offset)

        current = jax.vmap(log_target)(particles)
        for move_key in jr.split(key_move, steps):
            key_step, key_accept = jr.split(move_key)
            # θ′ = θ + s C ξ
            proposal = particles + jr.normal(key_step, particles.shape) @ factor.T
            proposed = jax.vmap(log_target)(proposal)
            accept = jnp.log(jr.uniform(key_accept, (count,))) < proposed - current
            particles = jnp.where(accept[:, None], proposal, particles)
            current = jnp.where(accept, proposed, current)
        stages += 1
    return particles, stages, log_evidence


hand_particles, hand_stages, hand_evidence = tempered_by_hand(jr.key(2), prior_draws)
hand_offsets = hand_particles[:, 0]
print(f"by hand: {hand_stages} stages, log Ẑ {hand_evidence:.3f}, ", end="")
print(f"P(θ > 0) {(hand_offsets > 0).mean():.3f}, E|θ| {jnp.abs(hand_offsets).mean():.3f} km")
```

```text
by hand: 4 stages, log Ẑ 2.577, P(θ > 0) 0.482, E|θ| 0.606 km
```

The by-hand sampler also took four stages, kept both modes with 48.2 % of particles on the positive side, and found the same mean distance; its log-evidence of 2.577 differs from the library's 2.548 by the Monte Carlo noise of a different set of random numbers and a different resampling scheme.

## Agreement with the linear-Gaussian posterior

When $G$ is linear and the prior Gaussian, the posterior is Gaussian with a closed form, and so is the evidence.
[](#code-tsmc-agreement) uses the linear problem of [chapter 9](09_ensemble_kalman_processes.md), $G(\gvect{\theta}) = \mat{H} \gvect{\theta}$ with $D_\theta = 2$ and $D_y = 3$, a prior $\mathcal{N}(\vect{0}, 4 \mat{I})$ and noise $0.1 \mat{I}$, and compares tempered SMC with both moves, and EKI, against it.

```{code-block} python
:caption: Tempered SMC and EKI against the exact posterior and evidence of a linear-Gaussian problem.
:label: code-tsmc-agreement
from jax.scipy.stats import multivariate_normal

# Shapes: N_𝓔 = 500 particles; D_θ = 2; D_y = 3

# H
# → (D_y, D_θ)
forward_map = jnp.array([[1.0, 0.5], [-0.3, 1.2], [0.7, 0.1]])
data = forward_map @ jnp.array([1.0, -1.0]) + jnp.array([0.2, -0.3, 0.1])
data_noise = lx.DiagonalLinearOperator(jnp.full(3, 0.1))
prior_cov = 4.0 * jnp.eye(2)
# Σ_θ|y = (Hᵀ Σ_ε⁻¹ H + Σ_θ⁻¹)⁻¹, μ_θ|y = Σ_θ|y Hᵀ Σ_ε⁻¹ y
# → (D_θ, D_θ), (D_θ,)
post_cov = jnp.linalg.inv(forward_map.T @ forward_map / 0.1 + jnp.linalg.inv(prior_cov))
post_mean = post_cov @ forward_map.T @ data / 0.1
post_sd = jnp.sqrt(jnp.diag(post_cov))
# log p(y) = log 𝒩(y; 0, H Σ_θ Hᵀ + Σ_ε)
exact_evidence = multivariate_normal.logpdf(
    data, jnp.zeros(3), forward_map @ prior_cov @ forward_map.T + 0.1 * jnp.eye(3)
)
print(f"exact: mean {post_mean.round(3)}, log p(y) {exact_evidence:.3f}")

draws = 2.0 * jr.normal(jr.key(1), (500, 2))
for move in [smc.RandomWalkMH(steps=20), smc.WasteFree(chain_length=10)]:
    # today (filterax)
    linear_process = smc.TemperedSMC(
        log_prior=lambda theta: multivariate_normal.logpdf(theta, jnp.zeros(2), prior_cov),
        forward_fn=lambda theta: forward_map @ theta,
        rejuvenation=move,
    )
    # today (filterax)
    result = smc.TemperedSMCModel(linear_process).run(jr.key(2), draws, data, data_noise)
    ratio = result.particles.std(axis=0) / post_sd
    print(f"{type(move).__name__}: {int(result.step)} stages, ", end="")
    print(f"mean {result.particles.mean(axis=0).round(3)}, sd ratio {ratio.round(2)}, ", end="")
    print(f"log Ẑ {result.log_evidence:.3f}")

# today (filterax)
eki = flx.processes.EKI(scheduler=flx.DataMisfitController())
eki_state = eki.init(draws, data, data_noise)
while eki_state.algo_time < 1.0 - 1e-12:
    eki_state = eki.update(eki_state, eki_state.particles @ forward_map.T)
eki_ratio = eki_state.particles.std(axis=0) / post_sd
print(f"EKI: {int(eki_state.step)} steps, mean {eki_state.particles.mean(axis=0).round(3)}, ", end="")
print(f"sd ratio {eki_ratio.round(2)}")
```

```text
exact: mean [ 1.229 -1.158], log p(y) -3.880
RandomWalkMH: 4 stages, mean [ 1.242 -1.142], sd ratio [0.98 0.95], log Ẑ -3.942
WasteFree: 4 stages, mean [ 1.235 -1.126], sd ratio [0.96 1.04], log Ẑ -4.232
EKI: 4 steps, mean [ 1.139 -1.082], sd ratio [0.61 0.61]
```

With twenty Metropolis steps per stage, tempered SMC puts the mean within 0.02 of the exact one, which is less than a tenth of a posterior standard deviation (about 0.25), gets the spread within 5 %, and estimates the log-evidence to 0.06.
The waste-free move gets the mean within 0.04 and the spread within 5 % with a twentieth of the forward runs per stage, and a noisier evidence, 0.35 below the exact value, because its 50 chains are fewer independent starting points.
EKI with its adaptive scheduler is at its best on this linear problem and still collapses the spread to 61 % of the posterior's, as its docstring says the deterministic update does.

## When it breaks

The move has to undo the copies that resampling makes.
[](#code-tsmc-breaks) runs the plume problem again with one Metropolis step per stage instead of twenty, and counts the distinct particles left at the end.

```{code-block} python
:caption: With one Metropolis step per stage, most resampled copies are never moved apart.
:label: code-tsmc-breaks
for steps in [20, 1]:
    # today (filterax)
    short_process = smc.TemperedSMC(
        log_prior=log_prior, forward_fn=plume, rejuvenation=smc.RandomWalkMH(steps=steps)
    )
    short_state = smc.TemperedSMCModel(short_process).run(
        jr.key(2), prior_draws, readings, noise
    )
    distinct = len(jnp.unique(short_state.particles[:, 0]))
    print(f"RandomWalkMH(steps={steps}): {distinct} distinct of 500, ", end="")
    print(f"P(θ > 0) {(short_state.particles[:, 0] > 0).mean():.3f}")
```

```text
RandomWalkMH(steps=20): 472 distinct of 500, P(θ > 0) 0.494
RandomWalkMH(steps=1): 128 distinct of 500, P(θ > 0) 0.464
```

With twenty steps, 472 of the 500 particles are distinct at the end; with one, only 128 are, so three quarters of the cloud are copies and the posterior is represented by a quarter of the particles paid for.
The balance between the modes also drifts, to 46.4 %, since the copies of a few particles decide it.
A low acceptance rate, as in [](#code-tsmc-run), calls for more steps per stage, not fewer.

Other limits:

- **Many stages.** The number of stages grows with how far the posterior is from the prior, roughly with the information the data carry, and each stage costs $N_\mathcal{E}$ times the number of Metropolis steps in forward runs.
- **A random walk in high dimension.** Its acceptance falls as $D_\theta$ grows, so a large parameter vector needs a gradient-based kernel, which `AbstractRejuvenation` accepts from outside.
- **Separated modes and a shared proposal.** The proposal covariance spans both modes, so most proposals land between them and are rejected; the modes keep their mass through resampling, not through moves between them.
- **A forward run that fails.** A non-finite misfit is given zero weight; if every particle fails, the stage cannot step and `TemperedSMCModel.run` raises `RuntimeError`.

## When tempered SMC is the right answer

Use tempered SMC when the posterior may be multimodal or strongly non-Gaussian, when the evidence $p(\vect{y})$ is needed for model comparison, or when the spread of the posterior matters and EKI's collapse would mislead, and when a few thousand forward runs per particle are affordable.
For a near-linear problem where only the mean is needed, EKI with `DataMisfitController` reaches it in a few steps.
The shared scheduler makes the comparison a one-line change, and running both is the cheapest test of whether the Gaussian assumption holds.

## See also

- [Chapter 9](09_ensemble_kalman_processes.md): EKI and its schedulers, which share the protocol
- [Chapter 20](20_inversion_example.md): an inversion worked end to end with the ensemble Kalman processes
- [Chapter 22](22_particle_filter.md): the ESS, resampling and the evidence increments
- [Chapter 25](25_particle_mcmc.md): sampling the parameters of a dynamical model instead of a static one
- [API: Sequential Monte Carlo](https://jejjohnson.github.io/filterax/reference/smc/)
