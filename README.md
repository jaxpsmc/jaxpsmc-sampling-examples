# Examples

## Repositories

- **Core sampler** — SMC algorithms, particle history, mutation kernels, delayed acceptance. [jaxpsmc/jaxpsmc](https://github.com/jaxpsmc/jaxpsmc)
- **Sampling examples** — synthetic benchmarks, numerical experiments, and gravitational-wave inference examples. [jaxpsmc/jaxpsmc-sampling_examples](https://github.com/jaxpsmc/jaxpsmc-sampling_examples)

## Numerical experiments

1. **Gaussian experiments:** example evaluates ``jaxpsmc`` on multivariate Gaussian-mixture likelihoods with configurable dimensionality, number of components, mixture weights and covariance structure. Under a uniform prior on a bounded domain, posterior is proportional to Gaussian mixture restricted to that domain. Posterior accuracy is assessed through marginal moments, mode-mass recovery, maximum mean discrepancy and sliced Wasserstein distance against reference samples drawn directly from unrestricted mixture.

2. **Banana experiment:** evaluates ``jaxpsmc`` on multimodal, non-Gaussian distributions with strong nonlinear dependencies across all dimensions. Each component is constructed through an invertible quadratic transformation of independent Gaussian variables, producing banana-shaped structures in every pairwise projection. The experiment supports configurable dimensionality and up to three randomly positioned components with equal mixture weights. Under a bounded uniform prior, posterior accuracy is assessed against independent reference samples drawn from the mixture conditioned on the prior domain, using marginal moments, mode-mass recovery, maximum mean discrepancy and sliced Wasserstein distance.

2. **Gravitational-wave validation:** example performs Bayesian parameter estimation for the binary black hole merger GW150914 using strain data from the LIGO detector. The likelihood assumes stationary Gaussian detector noise and is constructed from noise-weighted inner products between the observed strain and the IMRPhenomPv2 waveform. Sampling is performed in unconstrained coordinates, with the corresponding Jacobian correction incorporated into the transformed prior density. Posterior samples are mapped back to physical coordinates and compared with reference posterior samples obtained from ``Jim`` sampler.

3. **Autoresearch** [Autoresearch](autoresearch/) tests whether a methodological change to the `jaxpsmc` sampler reduces runtime while keeping posterior errors within specified limits. The baseline is the basic `jaxpsmc`. Each group of candidates starts from the same parent revision and the same record of previous results. A planner proposes a change, a coder implements it in a separate Git worktree, and a reviewer checks the implementation before evaluation.

The evaluator pairs completed runs by seed. It measures wall time for sampler construction and synchronized JAX sampling, excluding warm-up and diagnostics. It checks posterior accuracy against a baseline sample using:

- Standardized root mean squared errors for mean and raw second moment of every coordinate.
- The largest absolute error in mode probability per run, averaged across seeds.
- Mean sliced Wasserstein distance after scaling coordinates by their reference standard deviations.

The evaluator computes one-sided Student’s $t$ bounds using squared errors for moments and paired log time ratios for speed.

The qualifying candidate with the highest lower bound on speedup over its parent becomes next parent. If none qualifies, the search continues from the same revision.
