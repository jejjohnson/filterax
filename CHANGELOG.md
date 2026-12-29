# Changelog

## [0.0.11](https://github.com/jejjohnson/filterax/compare/v0.0.10...v0.0.11) (2026-12-29)


### Features

* **smc:** pmmh and particle_gibbs sample a model's parameters exactly on the particle filter's evidence ([#242](https://github.com/jejjohnson/filterax/issues/242)) ([306fc92](https://github.com/jejjohnson/filterax/commit/306fc9279ef9a5e99de9ad739611e611b8d8b3cd)), refs [#233](https://github.com/jejjohnson/filterax/issues/233)


### Bug Fixes

* **processes:** stop at time one in float32 ([#258](https://github.com/jejjohnson/filterax/issues/258)) ([736f231](https://github.com/jejjohnson/filterax/commit/736f2316b59371b5e224d100cf81ed8cbb4d8ff9))

## [0.0.10](https://github.com/jejjohnson/filterax/compare/v0.0.9...v0.0.10) (2026-12-05)


### Features

* **smc:** a localized particle filter on filterax's tapers, and ParticleAnalysis for existing run loops ([#240](https://github.com/jejjohnson/filterax/issues/240)) ([c868a52](https://github.com/jejjohnson/filterax/commit/c868a52d82bdadd85cdb9cc1e7167cfd2c1a0c59)), closes [#230](https://github.com/jejjohnson/filterax/issues/230)
* **smc:** genealogy, backward sampling and fixed-lag smoothing of a particle filter's history ([#238](https://github.com/jejjohnson/filterax/issues/238)) ([4ca643a](https://github.com/jejjohnson/filterax/commit/4ca643adf274d11c6c62da7dde60b3981b5466c9)), closes [#232](https://github.com/jejjohnson/filterax/issues/232)
* **smc:** guided and auxiliary filters move particles towards each observation ([#241](https://github.com/jejjohnson/filterax/issues/241)) ([a835c57](https://github.com/jejjohnson/filterax/commit/a835c57fe927068e2d32f697a7cfee0f5a0468e7)), closes [#229](https://github.com/jejjohnson/filterax/issues/229)
* **smc:** particle_filter returns the evidence, the ESS per step, and gradients through resampling ([#236](https://github.com/jejjohnson/filterax/issues/236)) ([edda1fe](https://github.com/jejjohnson/filterax/commit/edda1fe2dbea40a21a19d3ddd227415e83f7b1bd)), closes [#228](https://github.com/jejjohnson/filterax/issues/228)
* **smc:** state-space protocols and a Feynman–Kac model let any filterax dynamics be particle-filtered ([#235](https://github.com/jejjohnson/filterax/issues/235)) ([227c1c8](https://github.com/jejjohnson/filterax/commit/227c1c898963a57390d24cdd8a8aeb8ba78034e9))
* **smc:** tempered SMC samples EKI's tempered path with weights, on a shared ESS scheduler ([#239](https://github.com/jejjohnson/filterax/issues/239)) ([ad5e9f5](https://github.com/jejjohnson/filterax/commit/ad5e9f550d8d2a52428f64298cf693f921d495aa)), closes [#231](https://github.com/jejjohnson/filterax/issues/231)


### Bug Fixes

* **smc:** import the proposals' Gaussian algebra from gaussx_infer ([#245](https://github.com/jejjohnson/filterax/issues/245)) ([0fe6d20](https://github.com/jejjohnson/filterax/commit/0fe6d20af0cdcf27980b58cf730a5b18b021c683))

## [0.0.9](https://github.com/jejjohnson/filterax/compare/v0.0.8...v0.0.9) (2026-12-03)


### Features

* **smoothers:** the likelihood of data given an ODE, and a noise model for a solver's step error ([#221](https://github.com/jejjohnson/filterax/issues/221)) ([eada04f](https://github.com/jejjohnson/filterax/commit/eada04f929975b7e69f032a111c5b93ac2d38f91))

## [0.0.8](https://github.com/jejjohnson/filterax/compare/v0.0.7...v0.0.8) (2026-11-05)


### Features

* **processes:** make ETKI the ETKF square-root transform ([40e7e96](https://github.com/jejjohnson/filterax/commit/40e7e9695b6ea301d9f46d13717d43fe1d7860ea))


### Bug Fixes

* **filters:** make SquareRootKF the square-root filter it documents ([ae77861](https://github.com/jejjohnson/filterax/commit/ae778616e1fa3050561c1ac2052a2690cee101eb))
* **filters:** take the gaussx square_root float32 fix and drop the SquareRootKF warning ([#146](https://github.com/jejjohnson/filterax/issues/146)) ([57574dd](https://github.com/jejjohnson/filterax/commit/57574dd16ca4f1ed52a3a0c91288a682b1f47c98)), closes [#141](https://github.com/jejjohnson/filterax/issues/141)
* **primitives:** make innovation_statistics return the whitener it documents ([d91155b](https://github.com/jejjohnson/filterax/commit/d91155bb65b02f753125bb5400f6e67dd0246261))
* **primitives:** take the ensemble log-likelihood from a QR of its factors ([#148](https://github.com/jejjohnson/filterax/issues/148)) ([ba3a325](https://github.com/jejjohnson/filterax/commit/ba3a3254b3e8d8617b3d041225106e4e8b3d0f22)), closes [#143](https://github.com/jejjohnson/filterax/issues/143)
* **processes:** generate UKI sigma points with gaussx's principal root ([e9202fb](https://github.com/jejjohnson/filterax/commit/e9202fbc10351f22f18265b7e58b21db45244c6b))

## [0.0.7](https://github.com/jejjohnson/filterax/compare/v0.0.6...v0.0.7) (2026-11-05)


### Features

* **smoothers:** add KalmanSmoother, an exact Kalman filter and RTS smoother over irregular times ([#127](https://github.com/jejjohnson/filterax/issues/127)) ([f682973](https://github.com/jejjohnson/filterax/commit/f682973c6fe6e9575ce194a0526055cbd032a7af)), closes [#126](https://github.com/jejjohnson/filterax/issues/126)


### Bug Fixes

* **inflation:** return the ledoit_wolf_shrinkage intensity as an array ([#130](https://github.com/jejjohnson/filterax/issues/130)) ([45b898a](https://github.com/jejjohnson/filterax/commit/45b898adeb287be5de688a285f3d09d895988c06)), closes [#118](https://github.com/jejjohnson/filterax/issues/118)
* **primitives:** draw perturbed observations with gaussx.sample_mvn ([#131](https://github.com/jejjohnson/filterax/issues/131)) ([4b0683a](https://github.com/jejjohnson/filterax/commit/4b0683aaa34080e2b01e370e4b8c41556a99eab5)), closes [#115](https://github.com/jejjohnson/filterax/issues/115)
* **schedulers:** bound the EKS step by the posterior's stiffness ([#135](https://github.com/jejjohnson/filterax/issues/135)) ([b4f813b](https://github.com/jejjohnson/filterax/commit/b4f813b202c498fcd9df5b222116203ca70cad88)), closes [#109](https://github.com/jejjohnson/filterax/issues/109)
* **schedulers:** make DataMisfitController the Iglesias-Yang rule ([#134](https://github.com/jejjohnson/filterax/issues/134)) ([44cda6b](https://github.com/jejjohnson/filterax/commit/44cda6b29db9fc0ad2edec4b03b6391f73bd1f86)), closes [#116](https://github.com/jejjohnson/filterax/issues/116)
* **smoothers:** make IES a Gauss-Newton iteration that converges ([#133](https://github.com/jejjohnson/filterax/issues/133)) ([dd961db](https://github.com/jejjohnson/filterax/commit/dd961dbb0b39497db8cd23a354f14f88e0282442)), closes [#117](https://github.com/jejjohnson/filterax/issues/117)

## [0.0.6](https://github.com/jejjohnson/filterax/compare/v0.0.5...v0.0.6) (2026-10-27)


### Features

* **processes:** bayesian inversion at layer 2 with TEKI and a prior-aware EKS ([#110](https://github.com/jejjohnson/filterax/issues/110)) ([473497c](https://github.com/jejjohnson/filterax/commit/473497c18facebff63cc9b5fff604862d8b9a563))


### Bug Fixes

* **processes:** apply the step size once in the tempered Kalman updates ([#108](https://github.com/jejjohnson/filterax/issues/108)) ([e7bb1e4](https://github.com/jejjohnson/filterax/commit/e7bb1e401c0a13cf0d72a9c0ce11c79732ff5ed3)), closes [#106](https://github.com/jejjohnson/filterax/issues/106)

## [0.0.5](https://github.com/jejjohnson/filterax/compare/v0.0.4...v0.0.5) (2026-09-18)


### Features

* adjoint strategy objects for differentiable assimilation ([#94](https://github.com/jejjohnson/filterax/issues/94)) ([a7392bb](https://github.com/jejjohnson/filterax/commit/a7392bb0a47bc9a562050bcc2995e45648a6ec3f))

## [0.0.4](https://github.com/jejjohnson/filterax/compare/v0.0.3...v0.0.4) (2026-06-11)


### Features

* **differentiable:** add ROAD-EnKF local-gradient training ([#84](https://github.com/jejjohnson/filterax/issues/84)) ([8368c89](https://github.com/jejjohnson/filterax/commit/8368c8974130aa60093a6c3917c1c3629d188a87))
* integrate gaussx 0.0.18, pipekit protocols, themed API docs ([#91](https://github.com/jejjohnson/filterax/issues/91)) ([ec443c7](https://github.com/jejjohnson/filterax/commit/ec443c733935b305ba940cc82637baedd63f87eb))
* **latent:** add latent-space ensemble DA primitive (D17) ([#88](https://github.com/jejjohnson/filterax/issues/88)) ([28c1070](https://github.com/jejjohnson/filterax/commit/28c1070aab7a31795537427abfceca4ccf048f1d))

## [0.0.3](https://github.com/jejjohnson/filterax/compare/v0.0.2...v0.0.3) (2026-05-27)


### Features

* **smoothers:** add EnKS, EnsembleRTS, and FixedLagSmoother (Wave 5.A) ([#79](https://github.com/jejjohnson/filterax/issues/79)) ([ef32a56](https://github.com/jejjohnson/filterax/commit/ef32a5662e01a0cd40deb08ebae2f3532c0f924c))
* **smoothers:** add EnsembleSqrtSmoother and IES (Wave 5.A) ([#81](https://github.com/jejjohnson/filterax/issues/81)) ([bcd992c](https://github.com/jejjohnson/filterax/commit/bcd992c882b5d46f7ce6e1057e8f2896259932b4))
* **wave-5.B:** differentiable scan loop + rank-N_y filter spectrum fix ([#83](https://github.com/jejjohnson/filterax/issues/83)) ([4b530bd](https://github.com/jejjohnson/filterax/commit/4b530bd373766a4927ea11d89295e13982498cb7))

## [0.0.2](https://github.com/jejjohnson/filterax/compare/v0.0.1...v0.0.2) (2026-05-27)


### Features

* **processes:** wave 3 — EKP processes, schedulers, and optax transforms ([#76](https://github.com/jejjohnson/filterax/issues/76)) ([bc717e9](https://github.com/jejjohnson/filterax/commit/bc717e9dc14b3352033a447a371aa2fea54caef1))
* **wave-4:** advanced filter variants, diagnostics, advanced inflation ([#78](https://github.com/jejjohnson/filterax/issues/78)) ([c27e287](https://github.com/jejjohnson/filterax/commit/c27e28758107b74d3848706729212ba639ee3d96))

## 0.0.1 (2026-05-27)


### Features

* **core:** wave 1 — protocols, state types, and ensemble primitives ([#71](https://github.com/jejjohnson/filterax/issues/71)) ([1253878](https://github.com/jejjohnson/filterax/commit/1253878107d8fc9d96d87ddede4d53d8059f723f))
* **filters:** wave 2 — sequential filters, primitives, and L2 models ([#75](https://github.com/jejjohnson/filterax/issues/75)) ([7d7fb3b](https://github.com/jejjohnson/filterax/commit/7d7fb3bd23527ef86f1480c598d51f03f5877146))

## Changelog
