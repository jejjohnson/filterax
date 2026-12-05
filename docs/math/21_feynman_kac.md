---
numbering:
  enumerator: "21.%s"
---

# The Feynman–Kac model: bootstrap, guided and auxiliary

A mooring in the tropical Pacific records the sea-surface temperature anomaly once a month, and the anomaly forgets its past slowly: a warm month is usually followed by another.
The simplest model of that memory is a damped random walk, the red-noise model of an anomaly that the ocean's heat capacity integrates.
The sensor adds its own error, so the record is a noisy view of a hidden anomaly, and three questions follow.
What is the anomaly this month, given every month so far?
How likely is the whole record under a given persistence, so that two persistences can be compared?
And what if the sensor's errors are not Gaussian, as when a satellite retrieval stands in for the mooring and cloud contamination adds outliers?

The ensemble Kalman filters of the earlier chapters answer the first question with a mean and a covariance.
A particle method answers all three with weighted samples, and needs only two things from the model: a way to draw the next state and the log-density of an observation.
This chapter sets up the object every particle algorithm in filterax runs on, the Feynman–Kac model.
It writes the state-space model, defines the Feynman–Kac model, builds it in the three standard ways, and works out the boundary terms that keep the auxiliary construction's evidence exact.
[Chapter 22](22_particle_filter.md) runs the particle filter on it.

## The state-space model

The anomaly $x_t \in \mathbb{R}$, in kelvin, is a Markov chain observed through $y_t \in \mathbb{R}$ at months $t = 1, \dots, T$.
In general the state is $\vect{x}_t \in \mathbb{R}^{D_x}$ and the observation $\vect{y}_t \in \mathbb{R}^{D_y}$, and the model is three densities:

$$\vect{x}_0 \sim p(\vect{x}_0; \gvect{\theta}), \qquad \vect{x}_t \sim p(\vect{x}_t \mid \vect{x}_{t-1}; \gvect{\theta}), \qquad \vect{y}_t \sim p(\vect{y}_t \mid \vect{x}_t; \gvect{\theta}),$$ (eq-fk-ssm)

where $\gvect{\theta} \in \mathbb{R}^{D_\theta}$ are the parameters.
The mooring's model has one parameter, the persistence $\theta$ per month, and Gaussian densities:

$$p(x_t \mid x_{t-1}; \theta) = \mathcal{N}(x_t; \theta x_{t-1}, \sigma_\eta^2), \qquad p(y_t \mid x_t) = \mathcal{N}(y_t; x_t, \sigma_\varepsilon^2),$$ (eq-fk-ar1)

where $\sigma_\eta$ is the size of a month's new anomaly and $\sigma_\varepsilon$ the sensor's error, both in kelvin.
The additive-noise form that filterax's ensemble filters assume, a deterministic $f$ plus Gaussian noise of covariance $\gmat{\Sigma}_\eta$, is the case $p(\vect{x}_t \mid \vect{x}_{t-1}) = \mathcal{N}(\vect{x}_t; f(\vect{x}_{t-1}), \gmat{\Sigma}_\eta)$, and `AdditiveNoiseTransition` wraps an existing `AbstractDynamics` and `AbstractNoise` into it.
On these pages the model noise appears only through its covariance $\gmat{\Sigma}_\eta$, because the plain letter $\eta_t$ is the auxiliary look-ahead below.

:::{table} The mooring problem's symbols. The values are toy values chosen for the example, not the statistics of a real mooring.
:label: tbl-fk-symbols

| Symbol | Shape | Unit | Meaning | Value |
| --- | --- | --- | --- | --- |
| $x_t$ | scalar | K | the sea-surface temperature anomaly in month $t$ | hidden |
| $y_t$ | scalar | K | the sensor's reading of it | simulated |
| $\theta$ | scalar | per month | the persistence | 0.9 |
| $\sigma_\eta$ | scalar | K | the standard deviation of a month's new anomaly | 0.4 |
| $\sigma_\varepsilon$ | scalar | K | the sensor's error | 0.2 |
| $T$ | count | months | the length of the record | 48 |
:::

## The definition

A Feynman–Kac model {cite:p}`delmoral2004feynman,chopin2020introduction` is three objects: an initial distribution $M_0$, Markov kernels $M_t(\vect{x}_{t-1}, \cdot)$ and potentials $\Psi_t(\vect{x}_{t-1}, \vect{x}_t) \geq 0$.
It defines a sequence of distributions over paths,

$$\mathbb{Q}_t(\mathrm{d}\vect{x}_{0:t}) = \frac{1}{L_t} M_0(\mathrm{d}\vect{x}_0) \Psi_0(\vect{x}_0) \prod_{s=1}^{t} M_s(\vect{x}_{s-1}, \mathrm{d}\vect{x}_s) \Psi_s(\vect{x}_{s-1}, \vect{x}_s),$$ (eq-fk-path)

where $\vect{x}_{0:t} \in \mathbb{R}^{(t+1) \times D_x}$ is a path and $L_t > 0$ the scalar that normalises it.
The kernel says where particles go and the potential says how much each move is worth.
Every algorithm in chapters 22 to 25 approximates $\mathbb{Q}_t$ and $L_t$ with weighted particles, and the state-space model enters only through the choice of $(M_0, M_t, \Psi_t)$.
The same model is many models: any choice whose product $M_t \Psi_t$ is the same function gives the same $\mathbb{Q}_t$, so the choice is made for the variance of the particle approximation and not for its target.

In the code, step $t$ assimilates $\vect{y}_t$, row $t - 1$ of the observation array, and the protocol `AbstractFeynmanKac` asks for three methods per particle: `sample_init` draws from $M_0$, `kernel` from $M_t$, and `log_potential` returns $\log \Psi_t$.
Two more have defaults: `log_lookahead`, which is zero unless the model is auxiliary, and `log_transition_density`, the density of the state-space transition that backward smoothing needs ([chapter 23](23_particle_smoothers.md)).

## Three constructions from one state-space model

Take a proposal $q_t(\vect{x}_t \mid \vect{x}_{t-1}, \vect{y}_t)$, a density in $\vect{x}_t$ that may look at the new observation.
Three standard choices of $(M_t, \Psi_t)$ all make $L_T$ the evidence $p(\vect{y}_{1:T}; \gvect{\theta})$.

:::{table} The three constructors. Each row is a choice of kernel and potential for the same state-space model.
:label: tbl-fk-constructors

| Constructor | Kernel $M_t$ | Log-potential $\log \Psi_t$ |
| --- | --- | --- |
| `bootstrap` {cite:p}`gordon1993novel` | the transition $p(\vect{x}_t \mid \vect{x}_{t-1})$ | $\log p(\vect{y}_t \mid \vect{x}_t)$ |
| `guided` | the proposal $q_t$ | [](#eq-fk-guided) |
| `auxiliary` {cite:p}`pitt1999filtering` | the proposal $q_t$ | [](#eq-fk-guided) plus [](#eq-fk-auxiliary) |
:::

The bootstrap model moves particles blind to the data and lets the likelihood sort them out.
The guided model moves them towards $\vect{y}_t$ first and corrects with the ratio of target to proposal:

$$\log \Psi_t(\vect{x}_{t-1}, \vect{x}_t) = \log p(\vect{y}_t \mid \vect{x}_t) + \log p(\vect{x}_t \mid \vect{x}_{t-1}) - \log q_t(\vect{x}_t \mid \vect{x}_{t-1}, \vect{y}_t),$$ (eq-fk-guided)

where every term is a scalar.
In both, $M_t \Psi_t = p(\vect{x}_t \mid \vect{x}_{t-1}) p(\vect{y}_t \mid \vect{x}_t)$, so the product in [](#eq-fk-path) is the joint density of states and observations, $\mathbb{Q}_T$ is the smoothing distribution $p(\vect{x}_{0:T} \mid \vect{y}_{1:T})$, and $L_T = p(\vect{y}_{1:T})$.

### The locally optimal proposal

The weights vary least when the potential does not depend on the new state at all.
That happens for $q_t = p(\vect{x}_t \mid \vect{x}_{t-1}, \vect{y}_t)$, whose potential is the predictive density of the observation,

$$\Psi_t(\vect{x}_{t-1}, \vect{x}_t) = p(\vect{y}_t \mid \vect{x}_{t-1}) = \int p(\vect{y}_t \mid \vect{x}_t) p(\vect{x}_t \mid \vect{x}_{t-1}) \mathrm{d}\vect{x}_t.$$ (eq-fk-optimal)

When $h$ is linear and both densities Gaussian, one Kalman update of $\mathcal{N}(f(\vect{x}_{t-1}), \gmat{\Sigma}_\eta)$ by $\vect{y}_t$ gives this proposal exactly.
For the mooring, $p(y_t \mid x_{t-1}) = \mathcal{N}(y_t; \theta x_{t-1}, \sigma_\eta^2 + \sigma_\varepsilon^2)$.
Otherwise the moment-matched update of `gaussx.nonlinear_kalman_update` approximates it, and that is `KalmanProposal`.
`EnKFProposal` uses the stochastic EnKF analysis of the whole cloud with its gain held fixed, the weighted EnKF of {cite:t}`papadakis2010data`.

### The auxiliary look-ahead and its boundary terms

The auxiliary filter goes one step further and weights each particle by how well it predicts the next observation, before that observation is assimilated.
With a look-ahead $\eta_t(\vect{x}_t) = \hat{p}(\vect{y}_{t+1} \mid \vect{x}_t) > 0$, an approximation of the predictive density, the auxiliary model multiplies the guided potential by a ratio:

$$\log \Psi_t^\text{aux}(\vect{x}_{t-1}, \vect{x}_t) = \log \Psi_t(\vect{x}_{t-1}, \vect{x}_t) + \log \eta_t(\vect{x}_t) - \log \eta_{t-1}(\vect{x}_{t-1}), \qquad t \geq 1,$$ (eq-fk-auxiliary)

where $\Psi_t$ is the guided potential [](#eq-fk-guided).
Two boundary terms make the evidence come out right:

$$\log \Psi_0^\text{aux}(\vect{x}_0) = \log \eta_0(\vect{x}_0), \qquad \eta_T \equiv 1,$$ (eq-fk-boundary)

where the second holds because there is no $\vect{y}_{T+1}$ to look ahead to.
Over a path the ratios then telescope: the product $\Psi_0^\text{aux} \prod_{t=1}^{T} \Psi_t^\text{aux}$ is $\eta_0 \cdot (\eta_1 / \eta_0) \cdots (\eta_T / \eta_{T-1})$ times the guided product, and $\eta_T = 1$ leaves the guided product alone.
So $\mathbb{Q}_T$ and $L_T$ are those of the guided model, and the look-ahead changes only which particles survive resampling on the way.
Without the initial term the first ratio would leave a stray $1 / \eta_0$, and without $\eta_T \equiv 1$ a stray $\eta_T$, and the evidence would be wrong by either.

At an intermediate time $t < T$ the auxiliary marginal is the filtering distribution tilted by $\eta_t$.
Filtering expectations and the smoothers therefore use the corrected log-weights $\log w_t^{(e)} - \log \eta_t(\vect{x}_t^{(e)})$, and `particle_filter` reports those for every model, so its output means the same thing whichever constructor built the model.

**Who adds which term.** Only the filter holds $\vect{y}_{t+1}$ when it finishes step $t$, so the filter adds $\log \eta_t(\vect{x}_t)$ through `log_lookahead`, and the model's `log_potential` carries only the $- \log \eta_{t-1}(\vect{x}_{t-1})$ term of [](#eq-fk-auxiliary).
The filter also starts the weights at $\log w_0^{(e)} = \log \eta_0(\vect{x}_0^{(e)})$ and adds nothing after the last step.

## What filterax does with each

The example builds the mooring's model with the adapters of the ensemble filters and simulates four years of readings.

```{code-block} python
:caption: The mooring's state-space model, built from a deterministic damping and additive Gaussian noise, and 48 simulated months.
:label: code-fk-model
import equinox as eqx
import filterax as flx
import filterax.smc as smc
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from jaxtyping import Array, Float

jax.config.update("jax_enable_x64", True)

# Shapes: T = 48 months; D_x = 1 anomaly (K); D_y = 1 reading (K)

# the toy values of the table above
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
        # today (filterax)
        init=smc.GaussianInit(jnp.zeros(1), lx.DiagonalLinearOperator(jnp.ones(1))),
        # today (filterax)
        transition=smc.AdditiveNoiseTransition(
            Damped(jnp.asarray(theta)), NewAnomaly(model_sd)
        ),
        # today (filterax)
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
ssm = build_ssm(persistence)
print(anomaly.shape, readings.shape)
print(readings[:3, 0].round(2))
```

```text
(49, 1) (48, 1)
[1.21 1.83 1.52]
```

The record starts warm, with readings of 1.21 K, 1.83 K and 1.52 K in the first three months.
The readings of a real mooring, or the pixel of a gridded L3 sea-surface temperature product nearest to it, drop in for `readings`.

[](#code-fk-potentials) builds the three models and evaluates their potentials for one particle that sat at 0.5 K last month, at four candidate anomalies for this month.

```{code-block} python
:caption: The bootstrap potential depends on the new state; the guided potential with the Kalman proposal does not, and equals the predictive density.
:label: code-fk-potentials
# today (filterax)
# Mₜ = p(xₜ | xₜ₋₁), log Ψₜ = log p(yₜ | xₜ)
bootstrap_model = smc.bootstrap(ssm)
# today (filterax)
# Mₜ = qₜ from one Kalman update; exact for this linear model
guided_model = smc.guided(ssm, smc.KalmanProposal())
# today (filterax)
# the guided model with ηₜ(xₜ) = p̂(yₜ₊₁ | xₜ)
auxiliary_model = smc.auxiliary(ssm, smc.KalmanProposal())

last_month = jnp.array([0.5])  # xₜ₋₁, K
candidates = jnp.array([[-0.5], [0.0], [0.5], [1.0]])  # xₜ, K


# user
# log Ψ₁(xₜ₋₁, xₜ) at each candidate
# → (4,)
def potentials(model):
    return jax.vmap(
        lambda current: model.log_potential(1, last_month, current, readings[0])
    )(candidates)


print(potentials(bootstrap_model).round(3))
print(potentials(guided_model).round(3))
# log p(y₁ | x₀) = log 𝒩(y₁; θ x₀, σ_η² + σ_ε²)
predictive = jax.scipy.stats.norm.logpdf(
    readings[0, 0], persistence * last_month[0], jnp.sqrt(model_sd**2 + obs_sd**2)
)
print(predictive.round(3))
```

```text
[-35.851 -17.604  -5.607   0.14 ]
[-1.557 -1.557 -1.557 -1.557]
-1.557
```

The bootstrap potential spans 36 nats over a 1.5 K range of candidates, because the reading of 1.21 K is far from where the particle was sent.
The guided potential is $-1.557$ at every candidate, which is [](#eq-fk-optimal) to three decimals: the Kalman proposal is the locally optimal one for this linear model, and the weight depends only on where the particle came from.

[](#code-fk-telescope) checks the boundary terms of [](#eq-fk-boundary) on the true path.
It sums the auxiliary model's log-potentials the way the filter does, with $\log \eta_0$ at the start and $\log \eta_t$ after every step but the last, and compares the total with the guided model's.

```{code-block} python
:caption: Over a whole path, the auxiliary potentials with both boundary terms telescope to the guided ones.
:label: code-fk-telescope
steps = jnp.arange(1, months + 1)


# user
# ∑ₜ log_potential(t, xₜ₋₁, xₜ, yₜ)
# → ()
def path_log_potential(model):
    per_step = jax.vmap(model.log_potential)(
        steps, anomaly[:-1], anomaly[1:], readings
    )
    return per_step.sum()


# user
# log η₀(x₀) + ∑ₜ₌₁ᵀ⁻¹ log ηₜ(xₜ), what the filter adds (η_T ≡ 1)
# → ()
def path_log_lookahead(model):
    first = model.log_lookahead(0, anomaly[0], readings[0])
    later = jax.vmap(model.log_lookahead)(steps[:-1], anomaly[1:-1], readings[1:])
    return first + later.sum()


guided_total = path_log_potential(guided_model) + path_log_lookahead(guided_model)
auxiliary_total = path_log_potential(auxiliary_model) + path_log_lookahead(
    auxiliary_model
)
print(guided_total.round(4), auxiliary_total.round(4))
print(bool(jnp.abs(guided_total - auxiliary_total) < 1e-10))
```

```text
-28.1748 -28.1748
True
```

Both totals are $-28.1748$, so the look-ahead terms cancel along the path and the auxiliary model has the guided model's evidence.
Dropping either boundary term would leave $\log \eta_0(\vect{x}_0)$ or $\log \eta_T(\vect{x}_T)$ in the difference.

[](#code-fk-filters) runs a particle filter with 100 particles on each model, which [chapter 22](22_particle_filter.md) explains, to show what the choice of construction buys.

```{code-block} python
:caption: One particle filter per construction, on the same readings and the same key.
:label: code-fk-filters
for name, model in [
    ("bootstrap", bootstrap_model),
    ("guided", guided_model),
    ("auxiliary", auxiliary_model),
]:
    # today (filterax)
    # log L̂_T (), ESS (T,), resampled (T,)
    result = eqx.filter_jit(smc.particle_filter)(jr.key(1), model, readings, 100)
    evidence = float(result.log_evidence)
    resamples = int(result.resampled.sum())
    print(f"{name}: {evidence:.2f}, {resamples} resamples, ESS ≥ {result.ess.min():.1f}")
```

```text
bootstrap: -31.94, 36 resamples, ESS ≥ 4.2
guided: -28.90, 5 resamples, ESS ≥ 29.0
auxiliary: -28.99, 5 resamples, ESS ≥ 55.1
```

The three numbers estimate the same log-evidence, and [chapter 22](22_particle_filter.md) computes its exact value with a Kalman filter.
The bootstrap filter resampled in 36 of 48 months and its effective sample size fell to about 4 of 100 particles, because every reading arrives as a surprise to particles moved blind.
The guided and auxiliary filters resampled 5 times, and the auxiliary filter's worst month still kept 55 effective particles, since the look-ahead had already favoured the particles that would explain the next reading.

## When a construction is refused

The guided and auxiliary constructors check the state-space model before they return.
Both need the transition's log-density, which a bootstrap model never evaluates, and `KalmanProposal` needs a Gaussian surrogate of the observation error to build its update.
A satellite retrieval with cloud-contaminated outliers is better described by Student-t errors, and [](#code-fk-refused) shows what happens when that likelihood meets the Kalman proposal without a surrogate.

```{code-block} python
:caption: The Kalman proposal refuses a Student-t likelihood until it is given a Gaussian surrogate of the sensor's error.
:label: code-fk-refused
# today (filterax)
# log p(y | x) = log t₃((y − x)/σ_ε) − log σ_ε
retrieval = smc.StudentTObs(lambda state: state, jnp.full(1, obs_sd), 3.0)
cloudy_ssm = smc.StateSpaceModel(
    init=ssm.init, transition=ssm.transition, obs=retrieval
)
try:
    # today (filterax)
    smc.guided(cloudy_ssm, smc.KalmanProposal())
except TypeError as error:
    print(error)

# today (filterax)
# the surrogate Σ_ε shapes the proposal; the weight corrects for it exactly
surrogate = lx.DiagonalLinearOperator(jnp.full(1, obs_sd**2))
robust_model = smc.guided(cloudy_ssm, smc.KalmanProposal(obs_noise=surrogate))
print(type(robust_model).__name__)
```

```text
KalmanProposal needs obs_noise, a Gaussian surrogate of the StudentTObs likelihood
GuidedFeynmanKac
```

The error names the missing piece.
With the surrogate, the proposal is a Kalman update as if the error were Gaussian, and [](#eq-fk-guided) weights by the Student-t likelihood, so the model still targets the heavy-tailed posterior exactly.
The proposal is only as good as the surrogate, though: an outlier far in the Student-t tail pulls the Kalman proposal towards it, and the weight then has to undo the pull.

## When each construction is the right answer

Use `bootstrap` when the transition can be sampled but has no density, as for a stochastic simulator, or when the observations are weak compared with the model noise, so that the blind move loses little.
Use `guided` with `KalmanProposal` when the transition is additive Gaussian and the observation map smooth enough for one moment-matched update; it is the locally optimal proposal for a linear map.
Use `auxiliary` when a particle's ability to explain the next observation is known before the move, as with a sharp sensor and a diffuse transition; it costs one look-ahead per particle per step.
Use `EnKFProposal` when the state is large and the Kalman update per particle is too expensive, accepting that the shared gain is an approximation the weights do not correct.

## See also

- [Chapter 22](22_particle_filter.md): the particle filter that runs every model on this page
- [Chapter 23](23_particle_smoothers.md): the smoothers, which need `log_transition_density`
- [Chapter 4](04_kalman_update.md): the Kalman update behind `KalmanProposal`
- [Chapter 5](05_stochastic_enkf.md): the stochastic EnKF behind `EnKFProposal`
- [API: Sequential Monte Carlo](https://jejjohnson.github.io/filterax/reference/smc/)
