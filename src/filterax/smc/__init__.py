"""Sequential Monte Carlo: particle filters, smoothers and samplers.

Every algorithm takes one Feynman–Kac model (decision D18). Build it from a
state-space model with a constructor such as `bootstrap`; wrap a model that
already runs in the ensemble Kalman filters with `AdditiveNoiseTransition`
and `GaussianObs` (decision D20).
"""

from filterax._smc._feynman_kac import (
    AbstractFeynmanKac as AbstractFeynmanKac,
    FeynmanKac as FeynmanKac,
    bootstrap as bootstrap,
)
from filterax._smc._ssm import (
    AbstractInitialDistribution as AbstractInitialDistribution,
    AbstractObsLikelihood as AbstractObsLikelihood,
    AbstractStateSpaceModel as AbstractStateSpaceModel,
    AbstractTransition as AbstractTransition,
    AdditiveNoiseTransition as AdditiveNoiseTransition,
    GaussianInit as GaussianInit,
    GaussianObs as GaussianObs,
    StateSpaceModel as StateSpaceModel,
    StudentTObs as StudentTObs,
    has_log_prob as has_log_prob,
)
from filterax._smc._types import (
    ParticleCloud as ParticleCloud,
    ParticleHistory as ParticleHistory,
)
