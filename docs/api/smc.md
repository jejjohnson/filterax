# Sequential Monte Carlo

`filterax.smc` holds the particle family: particle filters, particle smoothers, tempered SMC and particle MCMC. Every algorithm takes one Feynman–Kac model, an initial distribution $M_0$, kernels $M_t$ and potentials $\Psi_t$, and bootstrap, guided and auxiliary filters are constructors of that model rather than separate filter classes (design decision D18). The design page is `docs/design_docs/features/sequential_monte_carlo.md`.

A state-space model is the triple $p(x_0)$, $p(x_t \mid x_{t-1})$ and $p(y_t \mid x_t)$. Its protocols sit beside `AbstractDynamics` and `AbstractNoise` rather than replacing them (decision D20): `AdditiveNoiseTransition` and `GaussianObs` wrap a model that already runs in the ensemble Kalman filters, so the same Lorenz-96 dynamics and noise feed an ETKF and a particle filter. A transition's log-density is optional, because a bootstrap filter never evaluates it.

These names live only in the `filterax.smc` namespace.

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
