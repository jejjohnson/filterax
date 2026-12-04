---
status: accepted
version: 0.1.0
---

# filterax — Sequential Monte Carlo

**Subject:** Particle filters, particle smoothers, SMC samplers and particle MCMC, built on one Feynman–Kac model, as a third family of filterax next to the ensemble Kalman filters and the ensemble Kalman processes.

**Date:** 2026-12-04

**Status:** accepted by the owner on 4 Dec 2026, with every recommendation of §12. It answers open question 5 of [boundaries.md](../boundaries.md) ("Should filterax include discrete particle filters?") with yes, and records decisions D18 to D22 in [decisions.md](../decisions.md).

**Prototype:** every number on this page comes from `proto_smc.py` and `grad_only.py` in `scratch/filterax/smc-design/` (JAX 0.12 on CPU, float64, filterax `main` at `a5c31e3`). §5 lists what each one measured.

---

## TL;DR

- filterax gains a **Feynman–Kac model**, the triple of an initial distribution, a Markov kernel and a log-potential. The bootstrap, guided and auxiliary particle filters are three ways of building that model from a state-space model, not three filter classes (D18).
- The **algorithms** are functions over that model under `lax.scan` with a fixed number of particles: `particle_filter`, the backward smoothers, tempered SMC and PMMH.
- **Weighted-sample primitives** go upstream. The effective sample size is already `integrix.expect.effective_sample_size`, and the resampling schemes join it in integrix (D19).
- A **stochastic transition protocol** sits next to `AbstractDynamics`. Any existing deterministic model plus an `AbstractNoise` becomes one through an adapter, so every model filterax runs today can be particle-filtered (D20).
- **Tempered SMC is the weighted twin of EKI.** Its ESS-based step size is an `AbstractScheduler` over the same `ProcessState`, so the two share one scheduler protocol and can be compared on one problem (D21).
- **Gradients through resampling** use the stop-gradient estimator of Ścibior & Wood. Treating the resampled indices as constants gave a score 5.5 times too large in the prototype (D22).
- Plain particle filters collapse in high dimension: the median ESS was 2.3 of 1,000 particles at only ten observed dimensions. For geoscience, **the hybrids that borrow filterax's Kalman machinery** (an EnKF or Kalman proposal, localized weights) are the reason this family belongs in filterax and not in a separate library.

---

## 1  Motivation

filterax today assumes that the analysis can be written with means and covariances. Every filter in [filters.md](filters.md) updates the ensemble with a gain, and every process in [processes.md](processes.md) moves particles with one. That is the right choice for large states with near-Gaussian errors, and it is wrong in three situations that come up in the stack's own projects.

**Multimodal posteriors.** A methane plume seen by one satellite pass can often be explained by a source upwind on one side of the plume axis or the other when the wind direction is uncertain. The posterior over the source location then has two modes. EKI moves every particle along the same gain, so the ensemble ends up around one mode or between the two. A weighted method keeps both, because the weights are a ratio of likelihoods and are not tied to the first two moments.

**Non-Gaussian observation errors.** Retrieved concentrations are bounded below, contain outliers from surface artefacts, and are sometimes counts or detections rather than values. A Kalman update can only take a Gaussian likelihood. A particle filter needs only $`\log p(\mathbf{y}_t \mid \mathbf{x}_t)`$, whatever its form.

**The evidence and the parameters.** A particle filter gives an unbiased estimate of the likelihood $`p(\mathbf{y}_{1:T}; \boldsymbol{\theta})`$ of a nonlinear, non-Gaussian state-space model. That estimate is what particle MCMC needs to sample the parameters exactly, and what a differentiable filter needs to fit them by gradient. The ensemble log-likelihood filterax has today (from `differentiable_assimilate`, which `pyrox_ssm.ensemble.ensemble_factor` wraps) is a Gaussian approximation of it.

The obstacle is dimension. The weights of a particle filter degenerate exponentially in the effective dimension of the observations (Snyder et al., 2008), and §5 measures it: with 1,000 particles and independent unit-variance observations, the median ESS after one bootstrap update is 14 at five dimensions, 2.3 at ten and 1.0 at fifty. A particle filter on a 10⁵-cell ocean state is not a goal. The geoscience-scale methods that work are hybrids: a Kalman or ensemble Kalman proposal that moves particles towards the observations before they are weighted, and localization that weights each region with its local observations (van Leeuwen et al., 2019; Farchi & Bocquet, 2018). Both need exactly the gains, localizers and Kalman updates filterax and gaussx already have, which is why the family belongs here and not in a new library.

---

## 2  User stories

1. **A methane researcher** fitting a plume model to one scene wants the posterior over source rate and location, both modes included, from a forward model they can only evaluate. They need tempered SMC with the same `forward_fn` they already pass to EKI, and a way to compare the two on the same data.
2. **A data-assimilation researcher** wants to know how far the ETKF's Gaussian assumption costs them on Lorenz-96 with a heavy-tailed observation error. They need a particle filter that runs on the same `AbstractDynamics`, observation operator and run loop as the ETKF, and a localized particle filter for the dimension where the plain one collapses.
3. **A statistician using pyrox-ssm** has a stochastic-volatility or a nonlinear state-space model in NumPyro and wants its parameters. They need the particle log-likelihood as a NumPyro factor (as `ensemble_factor` is for the ensemble Kalman likelihood) and a PMMH sampler that is correct when the likelihood is noisy.
4. **An ML researcher** wants to train the parameters of a learned transition by maximising the particle log-likelihood with optax. They need gradients through the filter that are not biased by the resampling step.
5. **A teacher or a reviewer** wants to show why particle filters fail in high dimension and how proposals and localization recover them. They need the ESS, the resampling events and the evidence as outputs of every run, and exact Kalman references to compare against.

---

## 3  Scope

**In scope**

- The Feynman–Kac model and its three constructors from a state-space model: bootstrap, guided and auxiliary.
- The particle filter with ESS-triggered resampling, its log-evidence, and its history of particles and ancestors.
- Guided proposals from gaussx's moment-matched Kalman update (extended, unscented, cubature) and from an ensemble Kalman analysis (the weighted EnKF).
- The localized particle filter on filterax's localizers.
- Particle smoothers: the genealogy, backward sampling (FFBS) and fixed-lag.
- Tempered SMC as an `AbstractProcess`, with an ESS scheduler, random-walk rejuvenation and the waste-free variant.
- Particle marginal Metropolis–Hastings and particle Gibbs with conditional resampling.
- Differentiable particle filtering with the stop-gradient estimator.

**Out of scope**

- A general probabilistic programming front end. NumPyro and pyrox own models written with sample sites; filterax takes densities and samplers as functions.
- An MCMC kernel library. Rejuvenation takes any `kernel(key, x) -> x`. filterax ships a random walk only, and HMC or NUTS kernels come from outside.
- Continuous-time particle filters and particle flows (Daum–Huang). They are research topics with no user yet.
- Sequential quasi-Monte Carlo with Hilbert-curve sorting. It pays off in low dimension only and is hard to write under `jit`. It is noted in §13 as later work.

**First release:** steps S0 to S4 of §13 (primitives, the Feynman–Kac model, the bootstrap and guided filters, the hybrids and tempered SMC).

---

## 4  Background maths

### 4.1  The state-space model

The state $`\mathbf{x}_t \in \mathbb{R}^{D_x}`$ evolves as a Markov chain and is observed through $`\mathbf{y}_t \in \mathbb{R}^{D_y}`$ at $`t = 1, \dots, T`$:

```math
\mathbf{x}_0 \sim p(\mathbf{x}_0; \boldsymbol{\theta})
```

```math
\mathbf{x}_t \sim p(\mathbf{x}_t \mid \mathbf{x}_{t-1}; \boldsymbol{\theta})
```

```math
\mathbf{y}_t \sim p(\mathbf{y}_t \mid \mathbf{x}_t; \boldsymbol{\theta})
```

where $`\boldsymbol{\theta} \in \mathbb{R}^{D_\theta}`$ are the parameters. The additive-noise form that filterax's ensemble filters assume, $`\mathbf{x}_t = f(\mathbf{x}_{t-1}; \boldsymbol{\theta}) + \boldsymbol{\eta}_t`$ with $`\boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_\eta)`$ and $`\mathbf{y}_t = h(\mathbf{x}_t) + \boldsymbol{\varepsilon}_t`$ with $`\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}_\varepsilon)`$, is one case. A particle filter needs only two things from the model: a way to sample $`\mathbf{x}_t`$ given $`\mathbf{x}_{t-1}`$, and the log-density $`\log p(\mathbf{y}_t \mid \mathbf{x}_t)`$. The transition log-density $`\log p(\mathbf{x}_t \mid \mathbf{x}_{t-1})`$ is needed too by guided filters and backward smoothers.

### 4.2  The Feynman–Kac model

A Feynman–Kac model (Chopin & Papaspiliopoulos, 2020) is three objects: an initial distribution $`M_0`$, Markov kernels $`M_t(\mathbf{x}_{t-1}, \cdot)`$ and potential functions $`\Psi_t(\mathbf{x}_{t-1}, \mathbf{x}_t) \geq 0`$. It defines the sequence of distributions

```math
\mathbb{Q}_t(\mathrm{d}\mathbf{x}_{0:t}) = \frac{1}{L_t} M_0(\mathrm{d}\mathbf{x}_0) \Psi_0(\mathbf{x}_0) \prod_{s=1}^{t} M_s(\mathbf{x}_{s-1}, \mathrm{d}\mathbf{x}_s) \Psi_s(\mathbf{x}_{s-1}, \mathbf{x}_s)
```

where $`L_t > 0`$ is the normalising constant. Every algorithm on this page is a way of approximating $`\mathbb{Q}_t`$ and $`L_t`$ with weighted particles, and the state-space model enters only through the choice of $`(M_0, M_t, \Psi_t)`$. For a proposal $`q_t(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{y}_t)`$ there are three standard choices:

| Filter | Kernel $`M_t`$ | Log-potential $`\log \Psi_t`$ |
|---|---|---|
| bootstrap (Gordon et al., 1993) | the transition $`p(\mathbf{x}_t \mid \mathbf{x}_{t-1})`$ | $`\log p(\mathbf{y}_t \mid \mathbf{x}_t)`$ |
| guided | the proposal $`q_t(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{y}_t)`$ | $`\log p(\mathbf{y}_t \mid \mathbf{x}_t) + \log p(\mathbf{x}_t \mid \mathbf{x}_{t-1}) - \log q_t(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{y}_t)`$ |
| auxiliary (Pitt & Shephard, 1999) | the proposal $`q_t`$ | the guided potential, plus $`\log \eta_t(\mathbf{x}_t) - \log \eta_{t-1}(\mathbf{x}_{t-1})`$ for $`t \geq 1`$, and $`\log \eta_0(\mathbf{x}_0)`$ added to $`\log \Psi_0`$ |

Here $`\eta_t(\mathbf{x}_t) = \hat{p}(\mathbf{y}_{t+1} \mid \mathbf{x}_t)`$ is the auxiliary filter's look-ahead, an approximation of the predictive density of the next observation, for $`t < T`$; $`\eta_T \equiv 1`$, because there is no $`\mathbf{y}_{T+1}`$.

In all three, $`L_T = p(\mathbf{y}_{1:T}; \boldsymbol{\theta})`$, the evidence. For the auxiliary filter this needs both boundary terms: the initial potential carries $`\eta_0(\mathbf{x}_0)`$, so the ratios telescope over a path to $`\eta_T(\mathbf{x}_T) = 1`$. At an intermediate time $`t < T`$ the auxiliary model's marginal is the filtering distribution tilted by $`\eta_t`$, so filtering expectations and the smoothers use the corrected log-weights $`\log w_t^{(e)} - \log \eta_t(\mathbf{x}_t^{(e)})`$, and the evidence of the prefix $`\mathbf{y}_{1:t}`$ divides the last potential by $`\eta_t`$ (§4.3). The model exposes $`\log \eta_t`$ as `log_lookahead`, which is zero for the bootstrap and guided constructors.

The locally optimal proposal is $`q_t = p(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{y}_t)`$, whose potential $`p(\mathbf{y}_t \mid \mathbf{x}_{t-1})`$ does not depend on the new state at all. It is available in closed form when $`h`$ is linear and the noise Gaussian. Otherwise a moment-matched Kalman update of the transition $`\mathcal{N}(f(\mathbf{x}_{t-1}), \boldsymbol{\Sigma}_\eta)`$ by $`\mathbf{y}_t`$ approximates it. That update, with its predictive log-likelihood as the auxiliary look-ahead, is `gaussx.nonlinear_kalman_update`.

### 4.3  The particle filter

Write the particles as $`\mathbf{x}_t^{(e)}`$ for $`e = 1, \dots, N_{\mathcal{E}}`$, with unnormalised log-weights $`\log w_t^{(e)}`$, normalised weights $`W_t^{(e)} = w_t^{(e)} / \sum_{e'} w_t^{(e')}`$ and ancestor indices $`a_t^{(e)} \in \{1, \dots, N_{\mathcal{E}}\}`$. One step of the particle filter is:

```math
a_t^{(e)} \sim \mathcal{R}(W_{t-1}^{(1:N_{\mathcal{E}})}) \ \text{if} \ \mathrm{ESS}_{t-1} < \kappa N_{\mathcal{E}}, \ \text{else} \ a_t^{(e)} = e
```

```math
\mathbf{x}_t^{(e)} \sim M_t(\mathbf{x}_{t-1}^{(a_t^{(e)})}, \cdot)
```

```math
\log w_t^{(e)} = \log \bar{w}_{t-1}^{(e)} + \log \Psi_t(\mathbf{x}_{t-1}^{(a_t^{(e)})}, \mathbf{x}_t^{(e)})
```

where $`\mathcal{R}`$ is a resampling scheme (§4.4), $`\kappa \in (0, 1]`$ the resampling threshold (0.5 by default in Pyro, `particles` and here), and $`\log \bar{w}_{t-1}^{(e)}`$ is $`\log w_{t-1}^{(e)}`$ if nothing was resampled and the log of the mean weight otherwise. The log-evidence accumulates one increment per step:

```math
\log \hat{L}_t = \log \hat{L}_{t-1} + \mathrm{logsumexp}_e \log w_t^{(e)} - \mathrm{logsumexp}_e \log \bar{w}_{t-1}^{(e)}
```

$`\hat{L}_T`$ is an unbiased estimator of $`L_T`$ for any number of particles (Chopin & Papaspiliopoulos, 2020). The evidence of a prefix, $`p(\mathbf{y}_{1:t})`$ for $`t < T`$, is $`\hat{L}_t`$ with the step-$`t`$ increment computed from $`\log w_t^{(e)} - \log \eta_t(\mathbf{x}_t^{(e)})`$; that is the same as $`\hat{L}_t`$ for every filter but the auxiliary one. Its logarithm is not: by Jensen's inequality $`\mathbb{E}[\log \hat{L}_T] < \log L_T`$, and for a near-Gaussian $`\log \hat{L}_T`$ the gap is about half its variance. The prototype shows this to two digits (§5).

### 4.4  Resampling

The effective sample size measures how many particles the weights are worth:

```math
\mathrm{ESS} = \frac{\left(\sum_e w^{(e)}\right)^2}{\sum_e \left(w^{(e)}\right)^2} \in [1, N_{\mathcal{E}}]
```

It is computed in the log domain, as `integrix.expect.effective_sample_size` already does. A resampling scheme draws ancestors with $`\mathbb{E}[\#\{e : a^{(e)} = k\}] = N_{\mathcal{E}} W^{(k)}`$. Every scheme below is the inverse CDF of the weights applied to $`N_{\mathcal{E}}`$ uniforms $`u^{(e)} \in [0, 1)`$, sorted, so all of them are one `searchsorted` after a different draw of $`u`$ (Douc & Cappé, 2005):

| Scheme | Uniforms $`u^{(e)}`$ | Note |
|---|---|---|
| multinomial | $`N_{\mathcal{E}}`$ independent uniforms, sorted | the reference; highest variance in theory |
| stratified | $`(e - 1 + U^{(e)}) / N_{\mathcal{E}}`$, one uniform per stratum | lower variance than multinomial |
| systematic | $`(e - 1 + U) / N_{\mathcal{E}}`$, one uniform in total | the only scheme in Pyro, the default in `particles` |
| residual | $`\lfloor N_{\mathcal{E}} W^{(k)} \rfloor`$ copies, then multinomial on the remainders | needs a fixed-length `repeat` under `jit` |

Conditional resampling, used by particle Gibbs, keeps one particle's ancestry fixed and resamples the rest. The schemes in `particles` with a random number of particles or a random cost (`ssp`, `killing`) do not fit a fixed-shape scan and are left out.

### 4.5  Smoothing

The filter's particles with their ancestor indices are already a sample of the joint smoothing distribution $`p(\mathbf{x}_{0:T} \mid \mathbf{y}_{1:T})`$: trace each final particle back through $`a_t`$ (the genealogy, Kitagawa, 1996). Repeated resampling leaves few distinct ancestors at early times, so the genealogy is a poor estimate there. Backward sampling (Godsill et al., 2004) draws a trajectory from the end, choosing the ancestor at each time with probability, where $`W_t^{(e)}`$ are the filtering weights (for the auxiliary filter, the ones corrected by $`\eta_t`$),

```math
\mathbb{P}(\mathbf{x}_t^{(e)} \mid \mathbf{x}_{t+1}) \propto W_t^{(e)} p(\mathbf{x}_{t+1} \mid \mathbf{x}_t^{(e)})
```

at cost $`\mathcal{O}(N_{\mathcal{E}})`$ per step per trajectory, so $`\mathcal{O}(T N_{\mathcal{E}}^2)`$ for $`N_{\mathcal{E}}`$ trajectories. It needs the density of the state-space transition $`p(\mathbf{x}_{t+1} \mid \mathbf{x}_t)`$, which is not the Feynman–Kac kernel when a guided or auxiliary filter samples from a proposal. The model therefore exposes that density separately, as `log_transition_density` (§8.2). A fixed-lag smoother keeps the genealogy over a window of $`L`$ steps only, which bounds memory for long series.

### 4.6  SMC samplers and tempering

The same machinery samples a static posterior $`p(\boldsymbol{\theta} \mid \mathbf{y}) \propto p(\boldsymbol{\theta}) \exp(-\Phi(\boldsymbol{\theta}))`$ with data misfit $`\Phi(\boldsymbol{\theta}) = \frac{1}{2} \Vert \mathbf{y} - G(\boldsymbol{\theta}) \Vert^2_{\boldsymbol{\Sigma}_\varepsilon^{-1}}`$ for a forward map $`G`$, by moving through the tempered distributions

```math
\pi_n(\boldsymbol{\theta}) \propto p(\boldsymbol{\theta}) \exp(-\lambda_n \Phi(\boldsymbol{\theta}))
```

```math
0 = \lambda_0 < \lambda_1 < \dots < \lambda_K = 1
```

(Del Moral et al., 2006). From $`\pi_{n-1}`$ to $`\pi_n`$ the particles are reweighted by $`\exp(-\Delta\lambda_n \Phi(\boldsymbol{\theta}^{(e)}))`$, resampled, and moved by an MCMC kernel that leaves $`\pi_n`$ invariant. Adaptive tempering (Jasra et al., 2011) chooses $`\Delta\lambda_n`$ by bisection so that the ESS of those incremental weights equals $`\kappa N_{\mathcal{E}}`$. Waste-free SMC (Dau & Chopin, 2022) resamples only $`N_{\mathcal{E}} / P`$ particles, runs each through $`P - 1`$ MCMC steps, and keeps every intermediate state, so no MCMC step is discarded.

**This is EKI's problem with EKI's clock.** EKI solves the same tempered sequence, with $`\lambda_n`$ as its `algo_time` and $`\Delta\lambda_n`$ as its step $`\Delta t_n`$. It replaces the reweight-resample-move by one Kalman-gain move whose noise is inflated by $`1 / \Delta t_n`$ (Iglesias et al., 2013). `DataMisfitController` picks $`\Delta t_n`$ from the mean and variance of the per-particle misfits $`\Phi_j`$; the ESS rule picks it from the same misfits. Both need only what `ProcessState` already holds (particles, forward evaluations, observations, noise covariance and `algo_time`), so an ESS scheduler is an `AbstractScheduler` like the others (D21). The difference between the methods is the move: EKI's is exact for linear-Gaussian problems and biased otherwise; SMC's is exact for any posterior as $`N_{\mathcal{E}} \to \infty`$ and costs one MCMC chain per particle per stage.

IBIS (Chopin, 2002) is the sequential version for data arriving in batches: $`\lambda`$ is replaced by the number of batches seen, and the reweighting is by each new batch's likelihood.

### 4.7  Parameters: particle MCMC and SMC²

Particle marginal Metropolis–Hastings (Andrieu et al., 2010) runs Metropolis–Hastings on $`\boldsymbol{\theta}`$ with the particle filter's $`\hat{L}_T(\boldsymbol{\theta})`$ in place of the likelihood. It samples the exact posterior because $`\hat{L}_T`$ is unbiased, provided the estimate of the current state is stored and reused, never recomputed. Its efficiency depends on the variance of $`\log \hat{L}_T`$, and Doucet et al. (2015) recommend choosing $`N_{\mathcal{E}}`$ so that its standard deviation is about 1.0 to 1.7 near the posterior mode. Particle Gibbs alternates a conditional SMC pass, which keeps one reference trajectory, with a draw of $`\boldsymbol{\theta}`$ given the trajectory. SMC² (Chopin et al., 2013) runs IBIS over $`\boldsymbol{\theta}`$ with one particle filter per $`\boldsymbol{\theta}`$-particle; it is the natural end point of the family and the most expensive.

### 4.8  High dimension: proposals and localization

For a bootstrap filter, the log-weights' variance $`\tau^2`$ grows linearly with the number of independent observed dimensions, and the number of particles needed to avoid collapse grows like $`\exp(\tau^2 / 2)`$ (Snyder et al., 2008; Bengtsson et al., 2008). Two ways round it are in reach of filterax:

- **Better proposals.** The optimal proposal's weights depend on $`\mathbf{x}_{t-1}`$ only, so their variance is much smaller. The weighted EnKF (Papadakis et al., 2010) uses the stochastic EnKF analysis of each particle as $`q_t`$ and corrects with weights. In the prototype the optimal proposal kept a median ESS of 76 at ten dimensions where the bootstrap kept 2.3, but it too collapsed by fifty (§5). A proposal delays the collapse; it does not remove it.
- **Localization.** The localized particle filter of Poterjoy (2016) weights each region of the state by its local observations with a taper, and merges the resampled and prior particles so that the update is smooth in space. The taper is the same Gaspari–Cohn function filterax's LETKF uses. Farchi & Bocquet (2018) compare the variants and are the reference for which to build first.

### 4.9  Gradients through the filter

$`\log \hat{L}_T(\boldsymbol{\theta})`$ is differentiable in $`\boldsymbol{\theta}`$ except through the ancestor indices, which are discrete. Treating the indices as constants (the default if nothing is done) gives a biased score. Ścibior & Wood (2021) keep the forward pass unchanged and, after each resampling, set

```math
\log w_t^{(e)} \leftarrow \log w_t^{(a^{(e)})} - \bot \left( \log w_t^{(a^{(e)})} \right) + \bot \left( \log \bar{w}_t \right)
```

where $`\bot`$ is `stop_gradient` and $`\bar{w}_t`$ the mean weight. The values are unchanged, and the gradient now contains the score term of the resampling step, giving the standard consistent estimator of $`\nabla_{\boldsymbol{\theta}} \log L_T`$. Its variance grows with $`T`$ because of path degeneracy. Optimal-transport resampling (Corenflos et al., 2021) gives a lower-variance, biased alternative at $`\mathcal{O}(N_{\mathcal{E}}^2)`$ cost.

### 4.10  Notation crosswalk

| This page | Chopin & Papaspiliopoulos, `particles` | BlackJAX | filterax code |
|---|---|---|---|
| $`\Psi_t`$ (potential) | $`G_t`$, `logG` | `weight_fn` | `log_potential` |
| $`M_t`$ (kernel) | $`M_t`$, `M` | `update_fn` | `kernel` |
| $`\mathcal{R}`$ (resampling) | `resampling` | `resample_fn` | `resampler` |
| $`N_{\mathcal{E}}`$ (particles) | $`N`$ | `num_particles` | `N_e` |
| $`\lambda_n`$ (temperature) | `exponents` | `tempering_param` | `algo_time` |

The potential is $`\Psi`$, not $`G`$, because $`\mathbf{G}`$ is the Kalman gain on filterax's other pages and $`G`$ the forward map in §4.6.

---

## 5  Background numerics

**What the prototype measured.** One AR(1) model, $`x_t = 0.9 x_{t-1} + \eta_t`$ and $`y_t = x_t + \varepsilon_t`$ with unit model noise, observation noise 0.5 and $`T = 100`$, whose exact log-evidence is $`-147.5667`$ from both a scalar Kalman filter and `filterax.KalmanSmoother`. 400 seeds per row unless marked.

| Measurement | Result |
|---|---|
| bootstrap, $`N_{\mathcal{E}} = 100`$ | $`\log \hat{L} - \log L`$: mean $`-1.37`$, sd 1.63; resampled at 70 of 100 steps |
| bootstrap, $`N_{\mathcal{E}} = 1000`$ | mean $`-0.136`$, sd 0.505 |
| guided (optimal proposal), $`N_{\mathcal{E}} = 100`$ | mean $`-0.066`$, sd 0.407; resampled at 10 of 100 steps |
| guided, $`N_{\mathcal{E}} = 1000`$ | mean $`-0.012`$, sd 0.122 |
| resampling every step, $`N_{\mathcal{E}} = 200`$ | sd of $`\log \hat{L}`$: multinomial 1.04, stratified 1.02, systematic 1.11, residual 1.07 |
| ESS after one bootstrap update, $`N_{\mathcal{E}} = 1000`$, 100 draws of data and cloud | median 507 at $`D_y = 1`$, 14 at 5, 2.3 at 10, 1.3 at 20, 1.0 at 50 |
| same with the optimal proposal | median 839, 272, 76, 13, 2.4 |
| tempered SMC against EKI, linear problem, $`D_\theta = 4`$, $`D_y = 20`$, 200 particles, one run | SMC: 11 stages, mean error 0.2 %, spread 1.04 × posterior; EKI with `DataMisfitController`: 5 steps, mean error 2.0 %, spread 0.58 × posterior |
| score $`\partial \log \hat{L} / \partial \rho`$, 1,000 seeds, exact $`+48.7`$ | indices as constants: $`+286 \pm 3`$ at $`N_{\mathcal{E}} = 100`$, $`+267 \pm 2`$ at 500; stop-gradient: $`+62 \pm 14`$ at 100, $`+43 \pm 8`$ at 500 |

**What follows from it.**

- **The proposal matters far more than the resampling scheme.** The four schemes are within about two standard errors of each other (the standard error of each sd is about 0.04), while the guided proposal cut the spread of $`\log \hat{L}`$ fourfold at equal $`N_{\mathcal{E}}`$. filterax therefore ships systematic as the default, the other three because they are one line each, and spends its effort on proposals.
- **The Jensen gap checks the estimator.** The mean of $`\log \hat{L} - \log L`$ equals minus half the variance to two digits ($`-1.37`$ against $`-1.33`$, $`-0.136`$ against $`-0.128`$). This is a cheap test that the evidence accumulation is right, and the test suite will use it.
- **The spread falls like $`1 / \sqrt{N_{\mathcal{E}}}`$.** Ten times more particles cut it by 3.2. A bootstrap PMMH on this model would need roughly 100 to 300 particles to reach the recommended sd of 1.0 to 1.7.
- **The mean of $`\hat{L} / L`$ is a poor unbiasedness test.** It came out 0.80 for the bootstrap at 100 particles and 0.99 to 1.02 elsewhere. $`\hat{L} / L`$ is heavy-tailed when the sd of its log is above 1, so its sample mean underestimates 1 for any affordable number of seeds. Tests check the Jensen gap instead.
- **Tempering is right where EKI is cheap.** On a linear problem, where EKI is at its best, the deterministic EKI step in filterax collapses the spread to 58 % of the posterior's, as its docstring says it should. Tempered SMC got the spread right, at 11 stages of 20 random-walk moves each: 231 forward evaluations per particle against EKI's 5. The shared scheduler makes that trade-off a one-line change for the user.
- **The stop-gradient estimator is needed, and noisy.** Constant indices gave a score 5.5 times the exact one at both particle counts, so the bias does not shrink with $`N_{\mathcal{E}}`$. The stop-gradient estimator agrees with the exact score within one standard error, but its per-run standard deviation is about 450 at $`N_{\mathcal{E}} = 100`$ and 250 at 500 for a score of 49. Gradient-based fitting will need many particles, a fixed-lag variant, or OT resampling; SMC-O5 settles fixed-lag first.

**Numerics that are design constraints.**

- **Fixed $`N_{\mathcal{E}}`$ and log weights.** Every array has a static shape, weights are never exponentiated outside a `logsumexp`, and the ESS is computed in the log domain.
- **Conditional resampling is not free under `vmap`.** `lax.cond` on the ESS skips the gather in a single run, but under `vmap` (over seeds or over $`\boldsymbol{\theta}`$-particles in SMC²) it becomes a `select` and both branches run. The cost of resampling is then paid at every step, and the threshold only changes the statistics.
- **Resampling is a gather.** `searchsorted` on the cumulative weights costs $`\mathcal{O}(N_{\mathcal{E}} \log N_{\mathcal{E}})`$, and the gather of $`N_{\mathcal{E}} \times D_x`$ states is memory-bound. For a large state the gather dominates, so a pytree state must be gathered leaf by leaf, never stacked.
- **History costs $`T N_{\mathcal{E}} D_x`$.** Storing particles for smoothing is off by default. The ancestors alone ($`T N_{\mathcal{E}}`$ integers) are cheap and always kept.
- **Keys.** One key per step, split once with `jax.random.split(key, T)` and scanned over, as `differentiable_assimilate` already does.
- **Precision.** The prototype ran in float64. Float32 log-weights lose resolution once a run accumulates log-evidence in the hundreds, so the accumulator should be kept relative to a running maximum. This has not been measured yet.

---

## 6  Prior art: Pyro, NumPyro, BlackJAX and others

Read from each library's default branch on 4 Dec 2026.

| Library | What it has | What to take | What to avoid |
|---|---|---|---|
| Pyro (`pyro/infer/smcfilter.py`) | `SMCFilter(model, guide, num_particles, max_plate_nesting, ess_threshold=0.5)`; the model and guide provide `init(state, …)` and `step(state, …)`; particles are a plate; systematic resampling only | the ESS threshold of 0.5; a guide as the proposal | the mutable `SMCState` dict, plates for vectorisation, `torch.no_grad` (no gradients), and no log-evidence kept |
| NumPyro | no SMC or particle filter in `infer/` or `contrib/`; `AIES` and `ESS` are ensemble MCMC; models reach BlackJAX through `initialize_model` | nothing directly; its absence is the gap pyrox-ssm can fill with a particle factor | — |
| BlackJAX (`blackjax/smc/`) | `base.step(rng_key, state, update_fn, weight_fn, resample_fn, num_resampled)` is one Feynman–Kac step; `adaptive_tempered` solves for the ESS target by bisection; `waste_free`; resamplers `systematic`, `stratified`, `multinomial`, `residual` with signature `(rng_key, weights, num_samples) -> indices` | the resampler signature; the waste-free trick through `num_resampled`; the bisection for $`\Delta\lambda`$ | resampling at every step with no ESS test, no running evidence, and no state-space filters at all |
| `particles` (NumPy) | `FeynmanKac` with `M0`, `M`, `logG`, `logpt`; `Bootstrap`, `GuidedPF`, `AuxiliaryPF` built from a `StateSpaceModel`; `SMC(fk, N, resampling, ESSrmin=0.5, store_history)`; IBIS, tempering, SMC², PMMH, particle Gibbs, backward and two-filter smoothers | the separation of model (Feynman–Kac) from algorithm (SMC options), and the coverage list | Python iteration, objects mutated in place, and schemes with a random cost |
| dynamax | only Rao-Blackwellised filters for switching linear models (`slds/inference.py`) | — | — |
| pfjax | `particle_filter(model, key, y_meas, theta, n_particles, resampler=…)`, multinomial, MVN and OT resamplers, a particle smoother and MCMC | that OT resampling is feasible in JAX | not checked in depth |

The gap in the JAX ecosystem is a state-space particle filter with guided proposals, smoothers and particle MCMC; BlackJAX covers static targets only. That is what filterax would add, and its tempering half overlaps BlackJAX on purpose, because filterax's version shares EKI's state and scheduler.

---

## 7  What it builds on

The family is mostly glue between pieces that exist. Each need below is checked on `main` of the named repository on 4 Dec 2026.

| Need | Upstream name | State |
|---|---|---|
| effective sample size from log-weights | `integrix.expect.effective_sample_size` | today (integrix v0.0.15) |
| Pareto-smoothed weights, a diagnostic for one-shot importance steps | `integrix.expect.pareto_smoothed_log_weights` | today (integrix) |
| guided and auxiliary proposals from a nonlinear model | `gaussx.nonlinear_kalman_update(obs_fn, mean, cov, observation, obs_noise, integrator=…)`, which returns the updated mean, covariance and predictive log-likelihood | today (gaussx v0.9.0) |
| the integrators that pick extended, unscented or cubature | `gaussx.TaylorIntegrator`, `UnscentedIntegrator`, `CubatureIntegrator` | today (gaussx) |
| exact references for linear-Gaussian models | `filterax.KalmanSmoother` (log-likelihood and RTS marginals) on `gaussx.kalman_filter` | today (filterax) |
| ensemble Kalman proposal for the weighted EnKF | `filterax.filters.StochasticEnKF.analysis` | today (filterax) |
| localization taper for the localized PF | `filterax.gaspari_cohn` and `AbstractLocalizer` | today (filterax) |
| deterministic dynamics and noise models to adapt | `filterax.AbstractDynamics`, `filterax.AbstractNoise` | today (filterax) |
| tempering clock and step-size protocol | `filterax.ProcessState`, `filterax.AbstractScheduler`, `filterax.DataMisfitController` | today (filterax) |
| oracle tests | `pipekit_array.testing.assert_matches_oracle` | today (pipekit-array) |
| NumPyro factor for the evidence, as for the ensemble likelihood | `pyrox_ssm.ensemble.ensemble_factor` is the precedent | today (pyrox-ssm), the particle version is a gap |

**Gaps, each sent to the package that owns the concept.**

| Gap | Owner | Why there |
|---|---|---|
| resampling schemes `(key, log_weights, n) -> ancestors` (multinomial, stratified, systematic, residual) and conditional resampling | integrix (`integrix.expect`) | They turn a weighted empirical measure into an equally weighted one with the same expectation, next to the ESS and PSIS already there (D19). |
| public Sobol and Halton generators | integrix | They exist as private helpers behind `integrix.expect.qmc`; SQMC would need them public. Later work, not filed now. |
| `particle_factor`, the particle log-evidence as a NumPyro factor with fixed random numbers | pyrox-ssm, behind its `ensemble` extra | Mirrors `ensemble_factor`; pyrox is tier 3 and may import filterax (tier 2), never the reverse. |

**What stays in filterax:** the Feynman–Kac model, the protocols, the filters, the smoothers, tempered SMC, PMMH and particle Gibbs, the random-walk rejuvenation kernel and the gradient estimator. The new dependency is `integrix` (Core tier, which filterax in GeoML may import).

---

## 8  Architecture

### 8.1  The rungs

| Piece | Rung | Kind | filterax layer | Used by |
|---|---|---|---|---|
| `ParticleCloud` (particles, log-weights) | ⓪ structure | Module | L0 | every rung above |
| `ParticleHistory` (particles, log-weights, ancestors over time) | ⓪ structure | Module | L0 | smoothers, the genealogy |
| `integrix.expect.resample_*` | ① primitive | function | upstream | `Resampler` strategies |
| `log_normalise`, `log_mean_weight` | ① primitive | function | L0 | the filter, the samplers |
| `Systematic`, `Stratified`, `Multinomial`, `Residual` | ② strategy | Module | L1 | `particle_filter`, `TemperedSMC`; swap to change the scheme |
| `ESSTrigger(threshold)`, `AlwaysResample()` | ② strategy | Module | L1 | when to resample |
| `KalmanProposal(integrator)`, `EnKFProposal(analysis)` | ② strategy | Module | L1 | the `guided` and `auxiliary` constructors |
| `RandomWalkMH(scale, steps)`, `WasteFree(chain_length)` | ② strategy | Module | L1 | rejuvenation in `TemperedSMC` |
| `ESSScheduler(target)` | ② strategy | Module | L1 | `TemperedSMC`, and EKI if wanted |
| `StopGradient()`, `ConstantIndices()` | ② strategy | Module | L1 | how gradients cross resampling |
| `AbstractStateSpaceModel` and `AdditiveGaussianSSM` | ③ model | Module | L1 | the three constructors |
| `FeynmanKac`, from `bootstrap`, `guided`, `auxiliary` | ③ model | Module | L1 | every algorithm below |
| `particle_filter` | ④ algorithm | function | L1 | users, PMMH, `particle_factor` |
| `backward_sample`, `genealogy`, `fixed_lag_smooth` | ④ algorithm | function | L1 | users |
| `localized_particle_filter` | ④ algorithm | function | L1 | users at high dimension |
| `TemperedSMC` (an `AbstractProcess`, with `init` and `update`) | ④ algorithm, packaged as filterax's process protocol | Module | L1 | the L2 wrapper, users |
| `pmmh`, `particle_gibbs` | ④ algorithm | function | L1 | users, pyrox-ssm |
| `ParticleFilter`, `TemperedSMCModel` | L2 wrappers with a run loop, as `filterax.ETKF` and `filterax.EKI` are | Module | L2 | users |
| `ParticleAnalysis` | an `AbstractSequentialFilter` (always resamples) | Module | L1 | drop-in comparison inside existing ETKF run loops |

`FeynmanKac` is a model in the ladder's sense: it holds meaning (a sequence of distributions) and the state that defines it (the kernels and potentials), and the constructors are its setup. A `KalmanProposal` holds only settings (the integrator), so it is a strategy, even though its name says proposal.

```mermaid
flowchart LR
  SSM["AbstractStateSpaceModel<br/>sample · log_prob · obs_log_prob"] --> B["bootstrap"]
  SSM --> G["guided(proposal)"]
  SSM --> A["auxiliary(proposal)"]
  KP["KalmanProposal<br/>gaussx.nonlinear_kalman_update"] --> G
  KP --> A
  EP["EnKFProposal<br/>filterax StochasticEnKF"] --> G
  B --> FK["FeynmanKac<br/>M₀ · M_t · log Ψ_t"]
  G --> FK
  A --> FK
  FK --> PF["particle_filter"]
  R["Resampler + ESSTrigger<br/>integrix.expect"] --> PF
  PF --> H["ParticleHistory · log L̂"]
  H --> SM["backward_sample · genealogy"]
  PF --> PM["pmmh · particle_factor"]
  PS["ProcessState"] --> TS["TemperedSMC"]
  PS --> EKI["EKI"]
  SCH["ESSScheduler · DataMisfitController"] --> TS
  SCH --> EKI
  R --> TS
```

### 8.2  Protocols

**`AbstractTransition`** (D20). A stochastic transition, for one state.

- `sample(key, state, t0, t1) -> state` draws $`\mathbf{x}_t \sim p(\cdot \mid \mathbf{x}_{t-1})`$.
- `log_prob(next_state, state, t0, t1) -> scalar` is $`\log p(\mathbf{x}_t \mid \mathbf{x}_{t-1})`$. It is optional: bootstrap filtering works without it, and guided filters and backward smoothers raise at construction if it is missing.
- `AdditiveNoiseTransition(dynamics, noise)` adapts any existing `AbstractDynamics` and `AbstractNoise`, so $`\mathbf{x}_t = f(\mathbf{x}_{t-1}) + \boldsymbol{\eta}_t`$ with $`\log p`$ from the noise covariance operator.

**`AbstractObsLikelihood`.** `log_prob(obs, state) -> scalar` is $`\log p(\mathbf{y}_t \mid \mathbf{x}_t)`$, with a `mask` keyword for missing entries. `GaussianObs(obs_op, noise)` adapts filterax's observation operator and noise; `StudentTObs` and `PoissonObs` are the first non-Gaussian ones.

**`AbstractStateSpaceModel`.** An initial distribution (`sample_init`, `log_prob_init`), a transition and an observation likelihood. `AdditiveGaussianSSM` is the one built from filterax's existing pieces.

**`AbstractFeynmanKac`.** The model every algorithm takes, for one particle at a time.

- `sample_init(key)` draws from $`M_0`$, and `kernel(key, t, previous, obs)` from $`M_t`$.
- `log_potential(t, previous, current, obs)` is $`\log \Psi_t`$, including any look-ahead terms.
- `log_lookahead(t, state)` is $`\log \eta_t`$, zero by default and at $`t = T`$. The filter subtracts it to report filtering weights and prefix evidence.
- `log_transition_density(t, previous, current)` is $`\log p(\mathbf{x}_t \mid \mathbf{x}_{t-1})`$ of the target state-space model, not of the proposal. It is optional; the backward smoothers require it and raise at their start if it is missing. Constructors from an `AbstractStateSpaceModel` take it from the transition's `log_prob`.

**`AbstractResampler`.** `__call__(key, log_weights, n) -> ancestors`, wrapping an integrix primitive.

**`AbstractRejuvenation`.** `__call__(key, particles, log_target) -> particles`, where `log_target` is the current tempered log-density. Any MCMC kernel that leaves it invariant can be wrapped.

The existing `AbstractScheduler` and `AbstractProcess` are unchanged: `ESSScheduler` and `TemperedSMC` implement them.

### 8.3  Data types

| Type | Fields (shapes) |
|---|---|
| `ParticleCloud` | `particles: Float[Array, "N_e N_x"]`, `log_weights: Float[Array, " N_e"]` |
| `ParticleFilterResult` | `particles`, `log_weights`, `log_evidence: Float[Array, ""]`, `log_evidence_increments: Float[Array, " T"]`, `ess: Float[Array, " T"]`, `resampled: Bool[Array, " T"]`, `ancestors: Int[Array, "T N_e"]`, `history: ParticleHistory \| None` |
| `ParticleHistory` | `particles: Float[Array, "T N_e N_x"]`, `log_weights: Float[Array, "T N_e"]` (filtering weights, look-ahead removed), `ancestors: Int[Array, "T N_e"]` |
| `TemperedSMCState` | the fields of `ProcessState`, plus `log_weights: Float[Array, " J"]`, `log_evidence: Float[Array, ""]` and `acceptance: Float[Array, ""]` |
| `PMMHResult` | `samples: Float[Array, "S N_p"]`, `log_evidence: Float[Array, " S"]`, `accepted: Bool[Array, " S"]` |

All are `eqx.Module`s and serialise under D15. `ParticleFilterResult` keeps the ensemble filters' axis convention: time first, then members.

### 8.4  Layout

```
src/filterax/
├── _smc/
│   ├── __init__.py
│   ├── _types.py          # ParticleCloud, ParticleHistory, ParticleFilterResult
│   ├── _ssm.py            # AbstractTransition, AbstractObsLikelihood, AbstractStateSpaceModel, adapters
│   ├── _feynman_kac.py    # FeynmanKac, bootstrap, guided, auxiliary
│   ├── _proposals.py      # KalmanProposal, EnKFProposal
│   ├── _resamplers.py     # Resampler strategies on integrix, ESSTrigger
│   ├── _filter.py         # particle_filter, localized_particle_filter, ParticleAnalysis
│   ├── _smoothers.py      # genealogy, backward_sample, fixed_lag_smooth
│   ├── _tempering.py      # TemperedSMC, ESSScheduler, RandomWalkMH, WasteFree
│   ├── _pmcmc.py          # pmmh, particle_gibbs
│   └── _gradients.py      # StopGradient, ConstantIndices
└── smc/__init__.py        # public: filterax.smc
```

The public path is `filterax.smc`, with the L2 wrappers `ParticleFilter` and `TemperedSMCModel` also at the top level, as `ETKF` and `EKI` are (SMC-O4).

---

## 9  API proposal

The sketches follow the house code-sketch form: a shapes header, then above each line its status, its equation and its shape. Symbols are those of §4. In every block, $`\mathbf{X}_t \in \mathbb{R}^{N_{\mathcal{E}} \times D_x}`$ stacks the particles $`\mathbf{x}_t^{(e)}`$ as rows, $`\log \mathbf{w}_t \in \mathbb{R}^{N_{\mathcal{E}}}`$ stacks their log-weights, and $`\mathbf{a}_t`$ the ancestor indices.

### 9.1  Primitives (⓪, ①)

```python
import integrix.expect as ie
from jaxtyping import Array, Float, Int, PRNGKeyArray

# Shapes: N_e = N_𝓔 particles; N_x = D_x state size


# proposed (D19)
# aᵉ = F⁻¹(uᵉ), u = (e − 1 + U) / N_𝓔, F the CDF of W = softmax(log w)
def resample_systematic(
    key: PRNGKeyArray,
    log_weights: Float[Array, " N_e"],
    num_samples: int,
) -> Int[Array, " num_samples"]: ...


# today (integrix)
# ESS = exp(2 logsumexp(log w) − logsumexp(2 log w))
# (N_e,) → ()
ess = ie.effective_sample_size(log_weights)
```

`resample_multinomial`, `resample_stratified`, `resample_residual` and `resample_conditional(key, log_weights, num_samples, keep)` have the same signature. They take log-weights, not normalised weights, unlike BlackJAX, so that no caller has to exponentiate.

### 9.2  Strategies and models (②, ③)

```python
import equinox as eqx
import filterax as flx
import filterax.smc as smc
import gaussx as gx

# Shapes: N_x = D_x state size; N_y = D_y observation size

# proposed (D20)
# x_t = f(x_{t−1}) + η_t, η_t ~ 𝒩(0, Σ_η)
transition = smc.AdditiveNoiseTransition(dynamics=lorenz96, noise=model_noise)

# proposed (D20)
# log p(y_t | x_t) = log 𝒩(y_t; h(x_t), Σ_ε)
obs_likelihood = smc.GaussianObs(obs_op=observe_every_other, noise=obs_noise)

# proposed (D20)
# p(x₀) · p(x_t | x_{t−1}) · p(y_t | x_t)
ssm = smc.StateSpaceModel(
    init=smc.GaussianInit(init_mean, init_cov),
    transition=transition,
    obs=obs_likelihood,
)

# proposed (D18)
# M_t = p(x_t | x_{t−1}),  log Ψ_t = log p(y_t | x_t)
bootstrap_fk = smc.bootstrap(ssm)

# today (gaussx)
# moment matching by the unscented transform
integrator = gx.UnscentedIntegrator()

# proposed (D18)
# M_t = q_t ≈ p(x_t | x_{t−1}, y_t) from one unscented Kalman update of 𝒩(f(x_{t−1}), Σ_η)
guided_fk = smc.guided(ssm, smc.KalmanProposal(integrator=integrator))

# proposed (D18)
# log Ψ_t += log p̂(y_{t+1} | x_t) − log p̂(y_t | x_{t−1}), p̂ the same update's predictive density
auxiliary_fk = smc.auxiliary(ssm, smc.KalmanProposal(integrator=integrator))
```

`FeynmanKac` implements the `AbstractFeynmanKac` methods of §8.2 (`sample_init`, `kernel`, `log_potential`, `log_lookahead` and `log_transition_density`), each for one particle; the algorithms map them over particles with `eqx.filter_vmap`. A user who has a Feynman–Kac model that does not come from a state-space model (a tempering path, a rare-event chain) subclasses `AbstractFeynmanKac` directly.

### 9.3  Algorithms (④)

```python
from collections.abc import Callable

import jax
from jaxtyping import Bool

# Shapes: N_e = N_𝓔 particles; N_x = D_x; N_y = D_y; T time steps


# proposed (D18)
# the step of §4.3 under lax.scan; log L̂_T = ∑_t (logsumexp log w_t − logsumexp log w̄_{t−1})
def particle_filter(
    key: PRNGKeyArray,
    model: smc.AbstractFeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    *,
    resampler: smc.AbstractResampler = smc.Systematic(),
    trigger: smc.AbstractTrigger = smc.ESSTrigger(threshold=0.5),
    gradients: smc.AbstractGradientPolicy = smc.StopGradient(),
    mask: Bool[Array, "T N_y"] | None = None,
    store_history: bool = False,
) -> smc.ParticleFilterResult: ...


# proposed (D18)
# draw trajectories backwards with ℙ(x_t⁽ᵉ⁾ | x_{t+1}) ∝ W_t⁽ᵉ⁾ p(x_{t+1} | x_t⁽ᵉ⁾)
def backward_sample(
    key: PRNGKeyArray,
    model: smc.AbstractFeynmanKac,
    history: smc.ParticleHistory,
    num_trajectories: int,
) -> Float[Array, "num_trajectories T N_x"]: ...


# proposed (D18)
# local weights wᵢ⁽ᵉ⁾ ∝ ∏_k p(y_k | x⁽ᵉ⁾)^ρ(dist(i, k)), merged with the prior particles
def localized_particle_filter(
    key: PRNGKeyArray,
    model: smc.AbstractFeynmanKac,
    observations: Float[Array, "T N_y"],
    num_particles: int,
    *,
    localizer: flx.AbstractLocalizer,
    state_coords: Float[Array, "N_x D_s"],
    obs_coords: Float[Array, "N_y D_s"],
) -> smc.ParticleFilterResult: ...


# proposed (D18)
# Metropolis–Hastings on θ with L̂_T(θ) stored for the current state, never recomputed
def pmmh(
    key: PRNGKeyArray,
    log_prior: Callable[[Float[Array, " N_p"]], Float[Array, ""]],
    build_model: Callable[[Float[Array, " N_p"]], smc.AbstractFeynmanKac],
    observations: Float[Array, "T N_y"],
    init_params: Float[Array, " N_p"],
    *,
    num_particles: int,
    num_samples: int,
    proposal_scale: Float[Array, "N_p N_p"],
) -> smc.PMMHResult: ...
```

`localized_particle_filter` is Poterjoy's method, the first local filter (SMC-O3).

### 9.4  Tempered SMC as a process

```python
import lineax as lx

# Shapes: J particles; N_p = D_θ; N_d = D_y

# proposed (D21)
# Δλ_n by bisection so that ESS(exp(−Δλ_n Φ⁽ʲ⁾)) = target · J, Φ⁽ʲ⁾ from forward_evals
scheduler = smc.ESSScheduler(target=0.5)

# proposed (D18)
# reweight by exp(−Δλ_n Φ), resample, then rejuvenate on p(θ) exp(−λ_n Φ(θ))
process = smc.TemperedSMC(
    scheduler=scheduler,
    resampler=smc.Systematic(),
    rejuvenation=smc.RandomWalkMH(steps=20),
    log_prior=log_prior,
    forward_fn=plume_forward,
)

# today (filterax)
# the same scheduler protocol drives EKI
eki = flx.processes.EKI(scheduler=flx.DataMisfitController())
```

`TemperedSMC` needs the forward map inside `update` because its rejuvenation evaluates it, unlike EKI, whose caller supplies the forward evaluations. Its `update(state, forward_evals, key=…)` keeps the `AbstractProcess` signature and uses `forward_evals` for the reweighting.

---

## 10  Usage examples

These are sketches of how the API of §9 composes; none of them runs until the steps of §13 land.

**A particle filter next to the ETKF on Lorenz-96 with heavy-tailed errors.**

```python
import jax
import jax.numpy as jnp

# Shapes: N_e = 500 particles; N_x = 40; N_y = 20 observed variables; T = 200

# proposed (D20)
# y_t = H x_t + ε_t, ε_t ~ Student-t₃(0, σ_ε² I)
heavy_tailed_obs = smc.StudentTObs(obs_op=observe_every_other, scale=0.5, dof=3.0)

# proposed (D20)
ssm = smc.StateSpaceModel(init=init, transition=transition, obs=heavy_tailed_obs)

# proposed (D18)
# → log L̂_T (), ESS (T,), ancestors (T, N_e)
result = smc.particle_filter(
    jax.random.key(0), smc.guided(ssm, smc.KalmanProposal()), observations, 500
)

# today (filterax)
# the Gaussian-likelihood baseline on the same dynamics and data
baseline = flx.ETKF(dynamics=lorenz96, obs_op=observe_every_other).assimilate(
    init_ensemble, windows, obs_noise_operator
)
```

**The posterior of a plume source, by tempering and by EKI, on one forward model.**

```python
# Shapes: J = 1,000 particles; N_p = 4 (rate, x, y, stability); N_d = scene pixels

# not pinned (plumax)
# G(θ): a Gaussian plume for source rate, location and stability, sampled at the scene's pixels
plume_forward = make_plume_forward(scene_grid, wind)

# proposed (D18)
state = process.init(prior_particles, scene_obs, obs_noise)

# proposed (D21)
# advance until λ = 1, each stage choosing Δλ by ESS
for key in jax.random.split(jax.random.key(1), 64):
    forward_evals = jax.vmap(plume_forward)(state.particles)
    state = process.update(state, forward_evals, key=key)

# today (filterax)
# the same problem with EKI and the data-misfit clock, for comparison
eki_state = eki.init(prior_particles, scene_obs, obs_noise)
```

The loop is written in Python because the number of stages is adaptive. The L2 `TemperedSMCModel.run` would own it, as `filterax.EKI` owns EKI's loop.

**Fitting a learned transition by gradient.**

```python
import optax


# proposed (D22)
# ℒ(θ) = −log L̂_T(θ), gradients through resampling by the stop-gradient estimator
def loss(params, key):
    model = smc.bootstrap(build_ssm(params))
    return -smc.particle_filter(key, model, observations, 1_000).log_evidence


# today (optax)
optimiser = optax.adam(1e-3)
```

**A NumPyro model with the particle likelihood.**

```python
import numpyro
import pyrox_ssm.particle


# proposed (pyrox-ssm gap, §7)
# numpyro.factor("particle_loglik", log L̂_T(θ)) with fixed random numbers across evaluations
def model(observations):
    theta = numpyro.sample("theta", prior)
    pyrox_ssm.particle.particle_factor(
        build_ssm(theta), observations, num_particles=500
    )
```

The fixed random numbers make $`\log \hat{L}_T`$ a deterministic function of $`\boldsymbol{\theta}`$, which NUTS and optimisers need, at the cost of the pseudo-marginal exactness. That is why `pmmh` exists separately (SMC-O1).

---

## 11  Decisions

The full records are D18 to D22 in [decisions.md](../decisions.md), accepted on 4 Dec 2026.

| ID | Decision | Main reason |
|---|---|---|
| D18 | SMC is a filterax family built on one Feynman–Kac model; bootstrap, guided and auxiliary are constructors | the hybrids need filterax's gains and localizers; one model serves every algorithm |
| D19 | resampling schemes live in integrix, next to the ESS | they are generic Monte Carlo machinery that other packages can use |
| D20 | a stochastic transition and an observation likelihood are new protocols; existing dynamics plug in through an adapter | `AbstractDynamics` is deterministic and has no density, and changing it would break every model |
| D21 | tempered SMC is an `AbstractProcess` and its ESS rule an `AbstractScheduler` | EKI and SMC solve the same tempered sequence over the same state |
| D22 | gradients cross resampling with the stop-gradient estimator by default | constant indices gave a 5.5-fold biased score that did not shrink with more particles |

---

## 12  Questions decided

| ID | Question | Decision (owner, 4 Dec 2026, as recommended) |
|---|---|---|
| SMC-O1 | Where does PMMH live: a filterax algorithm, a pyrox-ssm sampler, or only a `particle_factor` used with NumPyro's kernels? | `pmmh` in filterax and `particle_factor` in pyrox-ssm. PMMH must store the current estimate and never recompute it, and I have not verified that any NumPyro kernel guarantees that; the factor serves gradient-based and optimisation users. |
| SMC-O2 | Does integrix accept the resampling schemes, given that its module docstring says "integrix averages; sampling from a posterior stays in NumPyro and pyrox"? | Yes. Resampling an empirical measure is not posterior sampling. The alternative is a filterax-local module, moved later if a second user appears. |
| SMC-O3 | Which local particle filter first: Poterjoy (2016), or one of the LPF-X variants of Farchi & Bocquet (2018)? | Poterjoy's, because it is the most cited in geoscience DA and reuses the Gaspari–Cohn taper directly; the review is the test plan. |
| SMC-O4 | Public surface: `filterax.smc` only, or the L2 wrappers at the top level too? | Both, as with the ensemble filters: `filterax.smc` for components, `filterax.ParticleFilter` and `filterax.TemperedSMCModel` at the top. |
| SMC-O5 | For gradient-based fitting, which variance reduction comes first: a fixed-lag score, OT resampling, or neither until a user needs it? | Fixed-lag first. It is cheap and keeps the cost linear in $`N_{\mathcal{E}}`$; OT resampling is $`\mathcal{O}(N_{\mathcal{E}}^2)`$. |
| SMC-O6 | Should `ParticleAnalysis` exist, a particle filter squeezed into `AbstractSequentialFilter` (Gaussian likelihood, always resampling, no weights carried)? | Yes, but small. It lets every existing run loop, the pipekit adapters and the diagnostics compare a particle filter with the ETKF with no new plumbing. |

---

## 13  Steps

Each step is one issue, with its oracle and its gate. The steps after S2 can run in parallel.

| Step | Repo | Work | Oracle | Gate |
|---|---|---|---|---|
| S0 | integrix | `resample_multinomial`, `resample_stratified`, `resample_systematic`, `resample_residual`, `resample_conditional` in `integrix.expect` | ancestor counts match $`N_{\mathcal{E}} W`$ in expectation; systematic and stratified counts within one of it | SMC-O2 |
| S1 | filterax | `ParticleCloud`, `ParticleHistory`, the protocols of §8.2, the adapters, `FeynmanKac` and `bootstrap` | `AdditiveNoiseTransition.log_prob` against `AbstractNoise.covariance` | D18, D20 accepted |
| S2 | filterax | `particle_filter` with resamplers, the trigger, the result type and the stop-gradient policy | `KalmanSmoother.log_likelihood` on the AR(1) model of §5: the Jensen gap equals minus half the variance within tolerance | S0 released, S1 |
| S3 | filterax | `guided` and `auxiliary` with `KalmanProposal` and `EnKFProposal` | on a linear-Gaussian model the guided filter with the exact proposal reproduces §5's spread | S2 |
| S4 | filterax | `localized_particle_filter` and `ParticleAnalysis`; a Lorenz-96 comparison with LETKF | RMSE and spread against the LETKF on the same seeds, in a notebook | S2, SMC-O3 |
| S5 | filterax | `TemperedSMC`, `ESSScheduler`, `RandomWalkMH`, `WasteFree`, and the `TemperedSMCModel` wrapper | linear-Gaussian posterior mean and covariance; the comparison with EKI of §5 | S0 released, D21 |
| S6 | filterax | `genealogy`, `backward_sample`, `fixed_lag_smooth` | `KalmanSmoother.smooth` marginals | S2 |
| S7 | filterax | `pmmh`, `particle_gibbs` with conditional resampling | posterior of $`\rho`$ on the AR(1) model against the exact-likelihood posterior | S2, SMC-O1 |
| S8 | pyrox-ssm | `particle_factor` behind the `ensemble` extra | the Kalman likelihood of `lgssm_factor` on a linear model | a filterax release with S2 |
| S9 | filterax | mathematical reference chapters (Feynman–Kac, particle filters, smoothers, tempering, particle MCMC) and two notebooks | every code block runs, as in the existing chapters | S2, S5 |

**Later, not filed now:** IBIS and SMC², sequential quasi-Monte Carlo (needs integrix's Sobol points public), OT resampling, two-filter smoothing, and continuous-time particle filters.

---

## 14  What it does not do

| Not here | Where instead |
|---|---|
| models written with sample sites | NumPyro and pyrox (pyrox-ssm wraps this family with `particle_factor`) |
| HMC, NUTS and a general MCMC kernel library | NumPyro, BlackJAX; `TemperedSMC` takes any invariant kernel |
| Gaussian filters and smoothers | filterax's Kalman pages and gaussx |
| ESS, PSIS and other averages over weighted samples | integrix |
| variational data assimilation | vardax |

---

## 15  References

- Andrieu, C., Doucet, A. & Holenstein, R. (2010). Particle Markov chain Monte Carlo methods. *JRSS B*, 72(3), 269–342. [doi:10.1111/j.1467-9868.2009.00736.x](https://doi.org/10.1111/j.1467-9868.2009.00736.x)
- Bengtsson, T., Bickel, P. & Li, B. (2008). Curse-of-dimensionality revisited: collapse of the particle filter in very large scale systems. In *Probability and Statistics: Essays in Honor of David A. Freedman*, 316–334. [doi:10.1214/193940307000000518](https://doi.org/10.1214/193940307000000518)
- Chopin, N. (2002). A sequential particle filter method for static models. *Biometrika*, 89(3), 539–552. [doi:10.1093/biomet/89.3.539](https://doi.org/10.1093/biomet/89.3.539)
- Chopin, N., Jacob, P. E. & Papaspiliopoulos, O. (2013). SMC²: an efficient algorithm for sequential analysis of state space models. *JRSS B*, 75(3), 397–426. [doi:10.1111/j.1467-9868.2012.01046.x](https://doi.org/10.1111/j.1467-9868.2012.01046.x)
- Chopin, N. & Papaspiliopoulos, O. (2020). *An Introduction to Sequential Monte Carlo*. Springer. [doi:10.1007/978-3-030-47845-2](https://doi.org/10.1007/978-3-030-47845-2). Its library is [`particles`](https://github.com/nchopin/particles).
- Corenflos, A., Thornton, J., Deligiannidis, G. & Doucet, A. (2021). Differentiable particle filtering via entropy-regularized optimal transport. *ICML 2021*. [arXiv:2102.07850](https://arxiv.org/abs/2102.07850)
- Dau, H.-D. & Chopin, N. (2022). Waste-free sequential Monte Carlo. *JRSS B*, 84(1), 114–148. [doi:10.1111/rssb.12475](https://doi.org/10.1111/rssb.12475)
- Del Moral, P., Doucet, A. & Jasra, A. (2006). Sequential Monte Carlo samplers. *JRSS B*, 68(3), 411–436. [doi:10.1111/j.1467-9868.2006.00553.x](https://doi.org/10.1111/j.1467-9868.2006.00553.x)
- Douc, R. & Cappé, O. (2005). Comparison of resampling schemes for particle filtering. *Proc. ISPA 2005*.
- Doucet, A., Pitt, M. K., Deligiannidis, G. & Kohn, R. (2015). Efficient implementation of Markov chain Monte Carlo when using an unbiased likelihood estimator. *Biometrika*, 102(2), 295–313. [doi:10.1093/biomet/asu075](https://doi.org/10.1093/biomet/asu075)
- Farchi, A. & Bocquet, M. (2018). Review article: Comparison of local particle filters and new implementations. *Nonlinear Processes in Geophysics*, 25(4), 765–807. [doi:10.5194/npg-25-765-2018](https://doi.org/10.5194/npg-25-765-2018)
- Godsill, S. J., Doucet, A. & West, M. (2004). Monte Carlo smoothing for nonlinear time series. *JASA*, 99(465), 156–168. [doi:10.1198/016214504000000151](https://doi.org/10.1198/016214504000000151)
- Gordon, N. J., Salmond, D. J. & Smith, A. F. M. (1993). Novel approach to nonlinear/non-Gaussian Bayesian state estimation. *IEE Proceedings F*, 140(2), 107–113. [doi:10.1049/ip-f-2.1993.0015](https://doi.org/10.1049/ip-f-2.1993.0015)
- Iglesias, M. A., Law, K. J. H. & Stuart, A. M. (2013). Ensemble Kalman methods for inverse problems. *Inverse Problems*, 29(4), 045001. [doi:10.1088/0266-5611/29/4/045001](https://doi.org/10.1088/0266-5611/29/4/045001)
- Iglesias, M. A. & Yang, Y. (2021). Adaptive regularisation for ensemble Kalman inversion. *Inverse Problems*, 37(2), 025008. [doi:10.1088/1361-6420/abd29b](https://doi.org/10.1088/1361-6420/abd29b)
- Jasra, A., Stephens, D. A., Doucet, A. & Tsagaris, T. (2011). Inference for Lévy-driven stochastic volatility models via adaptive sequential Monte Carlo. *Scandinavian Journal of Statistics*, 38(1), 1–22. [doi:10.1111/j.1467-9469.2010.00723.x](https://doi.org/10.1111/j.1467-9469.2010.00723.x)
- Kitagawa, G. (1996). Monte Carlo filter and smoother for non-Gaussian nonlinear state space models. *JCGS*, 5(1), 1–25. [doi:10.1080/10618600.1996.10474692](https://doi.org/10.1080/10618600.1996.10474692)
- Papadakis, N., Mémin, E., Cuzol, A. & Gengembre, N. (2010). Data assimilation with the weighted ensemble Kalman filter. *Tellus A*, 62(5), 673–697. [doi:10.1111/j.1600-0870.2010.00461.x](https://doi.org/10.1111/j.1600-0870.2010.00461.x)
- Pitt, M. K. & Shephard, N. (1999). Filtering via simulation: auxiliary particle filters. *JASA*, 94(446), 590–599. [doi:10.1080/01621459.1999.10474153](https://doi.org/10.1080/01621459.1999.10474153)
- Poterjoy, J. (2016). A localized particle filter for high-dimensional nonlinear systems. *Monthly Weather Review*, 144(1), 59–76. [doi:10.1175/MWR-D-15-0163.1](https://doi.org/10.1175/MWR-D-15-0163.1)
- Ścibior, A. & Wood, F. (2021). Differentiable particle filtering without modifying the forward pass. [arXiv:2106.10314](https://arxiv.org/abs/2106.10314)
- Snyder, C., Bengtsson, T., Bickel, P. & Anderson, J. (2008). Obstacles to high-dimensional particle filtering. *Monthly Weather Review*, 136(12), 4629–4640. [doi:10.1175/2008MWR2529.1](https://doi.org/10.1175/2008MWR2529.1)
- van Leeuwen, P. J., Künsch, H. R., Nerger, L., Potthast, R. & Reich, S. (2019). Particle filters for high-dimensional geoscience applications: a review. *QJRMS*, 145(723), 2335 onwards. [doi:10.1002/qj.3551](https://doi.org/10.1002/qj.3551)
