# Sequential Monte Carlo

`filterax.smc` holds the particle family: particle filters, particle smoothers, tempered SMC and particle MCMC. Every algorithm takes one Feynman–Kac model, an initial distribution $M_0$, kernels $M_t$ and potentials $\Psi_t$, and bootstrap, guided and auxiliary filters are constructors of that model rather than separate filter classes (design decision D18). The design page is `docs/design_docs/features/sequential_monte_carlo.md`.

A state-space model is the triple $p(x_0)$, $p(x_t \mid x_{t-1})$ and $p(y_t \mid x_t)$. Its protocols sit beside `AbstractDynamics` and `AbstractNoise` rather than replacing them (decision D20): `AdditiveNoiseTransition` and `GaussianObs` wrap a model that already runs in the ensemble Kalman filters, so the same Lorenz-96 dynamics and noise feed an ETKF and a particle filter. A transition's log-density is optional, because a bootstrap filter never evaluates it.

These names live only in the `filterax.smc` namespace.

## Particle filter

`particle_filter` runs any Feynman–Kac model with a fixed number of particles under `lax.scan`. It resamples when the effective sample size falls below half the particle count (`ESSTrigger(0.5)`), with systematic resampling from `integrix.expect`, and returns the log-evidence $\log \hat{L}_T$, whose exponential is unbiased, with the ESS, the resampling flags and the ancestors of every step. Gradients cross resampling through the stop-gradient estimator of Ścibior and Wood (2021) by default (decision D22): on the AR(1) model of the design page it gives an unbiased score, while treating the resampled indices as constants (`ConstantIndices`) overestimates it more than fivefold.

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [particle_filter, ParticleFilterResult]

### Strategies

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [AbstractResampler, Systematic, Stratified, Multinomial, Residual, AbstractTrigger, ESSTrigger, AlwaysResample, AbstractGradientPolicy, StopGradient, ConstantIndices]

## Models

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [AbstractFeynmanKac, FeynmanKac, bootstrap]

## State-space models

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [AbstractStateSpaceModel, StateSpaceModel, AbstractInitialDistribution, GaussianInit, AbstractTransition, AdditiveNoiseTransition, has_log_prob, AbstractObsLikelihood, GaussianObs, StudentTObs]

## Particle clouds

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [ParticleCloud, ParticleHistory]

## Particle smoothers

Three smoothers read the `ParticleHistory` that `particle_filter(..., store_history=True)` returns, whose rows run from step 0 to step $T$, so every trajectory has $T + 1$ states. `genealogy` follows each final particle's ancestors back to $x_0$; it costs nothing beyond the filter but degenerates at early times, where repeated resampling leaves few distinct ancestors. `backward_sample` draws trajectories by forward-filtering backward-sampling (Godsill, Doucet and West, 2004), choosing each earlier state with probability $\propto W_t^{(e)} p(x_{t+1} \mid x_t^{(e)})$ through the model's `log_transition_density`, the target transition rather than a proposal, at $\mathcal{O}(T S N_{\mathcal{E}})$ density evaluations. `fixed_lag_smooth` follows the ancestors back over $L$ steps, which bounds memory on long series. The smoothers are also listed in `filterax.smoothers`.

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [genealogy, backward_sample, fixed_lag_smooth]

## Tempered SMC

`TemperedSMC` samples the posterior $p(\theta) \exp(-\Phi(\theta))$ of an inverse problem through the tempered targets $\pi_n(\theta) \propto p(\theta) \exp(-\lambda_n \Phi(\theta))$, with $\lambda$ from 0 to 1. Each stage reweights, resamples and moves the particles with random-walk Metropolis (`RandomWalkMH`) or waste-free chains (`WasteFree`), and the log-evidence it accumulates estimates $\log p(y)$. EKI's `algo_time` is the same $\lambda$, so both sit behind `AbstractProcess` and `AbstractScheduler` (decision D21): `ESSScheduler` picks $\Delta\lambda$ so that the incremental weights keep half the particles, and it steps `filterax.processes.EKI` too. On the design page's linear problem, tempered SMC with 1,000 particles reaches $\lambda = 1$ in 11 stages with the posterior spread intact, where EKI collapses it. `TemperedSMCModel` runs the adaptive loop; `TemperedSMC` and `ESSScheduler` are also in `filterax.processes`, and `TemperedSMCModel` is at the top level.

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [TemperedSMC, TemperedSMCState, TemperedSMCModel, ESSScheduler, AbstractRejuvenation, RandomWalkMH, WasteFree, misfits]

## Localized particle filter

A global particle filter needs a number of particles that grows exponentially with the number of independent observations. `localized_particle_filter` (Poterjoy, 2016) assimilates the observations one at a time and weights each state variable only by the observations within the taper's reach, with the same `gaspari_cohn` taper as the LETKF; far from an observation a variable keeps its particles. Its evidence is not unbiased and is returned as NaN. `ParticleAnalysis` is the plain bootstrap analysis as an `AbstractSequentialFilter`, so a particle filter runs in every loop that runs an ETKF; it is also exported from `filterax.filters`.

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [localized_particle_filter, ParticleAnalysis]

## Guided and auxiliary filters

A bootstrap filter proposes from the transition, so its weights degenerate quickly when observations are informative. `guided(ssm, proposal)` moves each particle towards $y_t$ first and weights by target over proposal; `auxiliary(ssm, proposal)` also tilts the weights by the look-ahead $\eta_t(x_t) = \hat{p}(y_{t+1} \mid x_t)$, which telescopes over a path so the evidence is unchanged. `KalmanProposal` is one moment-matched Kalman update per particle through `gaussx_infer.nonlinear_kalman_update`, the locally optimal proposal for a linear observation map; on the AR(1) model of the design page it cuts the spread of $\log \hat{L}$ at 1,000 particles from 0.53 to 0.12. `EnKFProposal` is the stochastic EnKF analysis of the cloud with its gain held fixed, the weighted EnKF of Papadakis et al. (2010).

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [guided, auxiliary, GuidedFeynmanKac, AbstractProposal, KalmanProposal, EnKFProposal]

## Particle MCMC

`pmmh` samples a state-space model's parameters with particle marginal Metropolis–Hastings: a random walk $\theta' = \theta + L\xi$ accepted with probability $\min\{1, p(\theta')\hat{L}(\theta') / p(\theta)\hat{L}(\theta)\}$, where $\hat{L}(\theta)$ is the estimate stored when $\theta$ was accepted. Because that estimate is never recomputed, the chain targets the exact posterior for any number of particles (Andrieu, Doucet and Holenstein, 2010), and a chain of $S$ steps runs $S + 1$ filters. `log_evidence_sd` measures the spread of $\log \hat{L}$ to choose the particle count; Doucet et al. (2015) recommend about 1.0 to 1.7 near the posterior mode. `particle_gibbs` alternates conditional SMC, in which one particle follows the current path, with backward sampling of a new path and a user-supplied draw of $\theta$ given that path.

::: filterax.smc
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: [pmmh, PMMHResult, particle_gibbs, ParticleGibbsResult, log_evidence_sd]
