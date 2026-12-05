# Autonomous Optimization of jaxpsmc by an AI Agent

## Objective

Determine which operations in persistent SMC can be replaced by a variational approximation to reduce **end-to-end time to specified posterior and log-evidence accuracy**. The primary baseline is a frozen jaxpsmc commit. Every candidate must work from a prior and a black-box log likelihood. The proposed pilot uses weighted moments or weighted EM to fit a normalized proposal without differentiating the target. Existing flow configuration is fixed across matched runs.

Woo’s autonomous optimization study and Gallego’s AutoWALNUTS motivate the protected evaluator. Adaptive population Monte Carlo and annealed transport already use fitted distributions in Monte Carlo inference. The research question is which substitution pays for itself in persistent SMC, on which targets, and at what likelihood cost. [AutoWALNUTS](https://openreview.net/forum?id=sJkCEhMixE) · [Adaptive mixtures](https://arxiv.org/abs/0708.0711) · [Annealed Flow Transport Monte Carlo](https://proceedings.mlr.press/v139/arbel21a.html)

## Roles and information flow

| Owner | Responsibility |
|---|---|
| Human investigator | Freeze scientific tolerances, permitted edits, compute limits and decision rules before search. Review the winning diff and its mathematical justification before release. |
| Research planner | Read development profiles and failures. Propose one mechanism, expected benefit, affected paths and a result that would falsify the hypothesis. |
| Implementation agent | Implement the proposal in an isolated worktree and add focused tests. Both agent roles may use the same model in separate sessions. |
| Trusted controller and evaluator | Own target construction, clocks, references, scoring and selection. Validate worker outputs and recompute scientific quantities independently. |
| Experiment workers | Execute immutable commit–target–configuration–seed requests. Assign one timed process per GPU or fixed CPU allocation. Workers need no language model. |

**Development → protected selection → final evaluation.** Start with one incumbent. Test each patch cheaply, then confirm promising candidates against both their parent and the starting commit. Freeze up to K reviewed commits and their configurations. Compare the shortlist and baseline on hidden instances with fresh seeds. Evaluate the locked winner once on the untouched final suite. Only development outcomes return to the agents.

Hash the protocol, code, environment, target manifests and references. Keep reference samples, hidden instances, credentials and evaluator writes outside candidate processes. Log all attempts, configurations, failures and resource use. Set maximum proposals, retries, GPU-hours and wall time before starting. Retry identified infrastructure failures within the cap. Count numerical failures and timeouts as outcomes. Use fresh timings for selection.

## Guided search over SMC substitutions

Profile frozen jaxpsmc before proposing changes. Record time and full likelihood calls for reweighting, resampling, geometry fitting and mutation at each temperature. Inspect stage count, acceptance and posterior error across runs. The planner must name the operation to replace, the work it expects to eliminate, the fitting cost it introduces, its correction formula, its control and a failure criterion. Authorize one substitution per initial candidate. The following order is proposed for the pilot.

### 1. Replace local mutation proposals with draws from a variational approximation

At a fixed temperature β, fit a tractable density q to a weighted pilot cloud approximating πβ. Minimize the empirical forward KL objective by maximizing the weighted sum of log q at the pilot particles. Start with one Gaussian in unconstrained coordinates, for which weighted mean and covariance give the fit. Allow a small mixture fitted by weighted EM as a subsequent proposal if missed modes or poor acceptance justify the extra cost. Use a nonsingular density with adequate support and express q and the tempered density in the same coordinates, including transformation Jacobians.

For the first correctness experiment, choose a temperature schedule on development and use independent pilot randomness to fit and freeze q for each temperature before mutating the evaluation population. Charge all target-specific pilot work to the run. Given current x, propose y independently from q and accept with probability min(1, γβ(y)q(x)/(γβ(x)q(y))), where γβ is the unnormalized tempered target. Cache the current log density. With a fixed q this kernel preserves πβ. Individual accepted particles still reflect finite-population and finite-mixing error. Reweighting and persistent history accounting follow the baseline for this proposal-only substitution.

Compare three arms on matched schedules and budgets: baseline pCN, fewer pCN steps alone, and variational independence proposals at the reduced mutation budget. Also compare the winner with the original production configuration. The cheaper pCN arm tests whether fitting q earns its cost. Record full likelihood calls, fit time, movement between modes, posterior error and log-evidence error. Freeze and test proposals separately for each history policy used in the study. A later online fit from the evaluation population needs its own adaptive-SMC justification.

### 2. Replace the remaining tempering stages with a corrected importance-sampling finish

If profiling instead identifies many expensive late stages, fit q using only the history up to a development-selected cutoff. Freeze q and draw a fresh independent batch from it. With a normalized prior, set w(x) = prior(x) L(x) / q(x). The mean of these raw weights estimates the full evidence Z directly. Normalize them separately for posterior expectations. The direct estimator already includes the full prior-to-posterior normalizing constant. Multiplying it by the prefix evidence would count the prefix twice. This initial design uses prefix particles for fitting only. Combining them with the final batch in the evidence estimate requires a separately derived weighting rule.

Compare against completing SMC from the same prefix and against a simple moment-matched proposal at the same evaluation budget. Include prefix and fit costs, extreme-weight diagnostics, per-mode errors and between-run variability of log Z. Poor tail or mode coverage can overwhelm savings from skipped stages. An admissible variant uses a fixed mixture of q and the prior with the full mixture density in the denominator. Predeclare the cutoff and mixture settings before protected evaluation.

### Scientific controls

On a tractable Gaussian, verify the Metropolis ratio and the absolute normalization of importance weights. With q equal to the normalized target, the acceptance probability is one and all raw importance weights equal Z. On separated mixtures, independently measure minority-mode mass and log-evidence RMSE. As a diagnostic ablation, samples drawn directly from q can quantify the error the Monte Carlo correction removes. Rank candidates using the corrected output. For a method that deliberately returns an approximate posterior, label it separately and evaluate its bias under the same scientific tolerances.

## Benchmarks and scientific checks

- **Numerical development and hidden selection.** Use the supplied NUM runners for correlated Gaussians and separated mixtures with unequal weights. Record component parameters and box bounds in each target manifest. Use distinct target, sampler and reference seeds. Score projected moments, minority-component mass and log evidence. The finite uniform prior makes the posterior the mixture conditioned on its box. Its evidence equals the normalized mixture’s probability inside the box divided by box volume. Compute references independently at precision sufficient for each tolerance. The example’s identical full and surrogate likelihoods provide a delayed-acceptance correctness check.
- **Physics transfer.** Freeze GW150914 H1/L1 data, PSD, grid, waveform, jimgw version, priors and transformations. The example PSD window includes the on-source segment. Its diagnostic expects an external HDF5 posterior. Verify provenance, physical parameter conventions and agreement of target log densities before using it as a reference. Score chirp mass, mass ratio, distance and a prespecified joint quantity, accounting for reference uncertainty. For evidence, match likelihood normalization and obtain a trusted reference or restrict the evidence claim to qualified targets. Treat a previously inspected event as a case study. Reserve fresh injections or an unseen event for blind physics evaluation.
- **Verifier controls.** A deliberately lost minority mode must fail the posterior check. A constant shift applied to the reported log evidence must fail the evidence check even when normalized weights and posterior samples are unchanged. A deliberately slowed equivalent implementation must lose on time under sufficiently precise measurement. Run these controls before agent search.

## Scoring, selection and interpretation

Before search, specify per-target estimands, RMSE tolerances, completion-rate floor, practical speed margin, maximum per-target slowdown and compute ladder. Choose independent replicate counts from baseline variability. At each budget, measure error across complete runs using the declared weighted or resampled output. Check termination, final temperature, finite outputs and normalized weights. Report missed modes, failures and nonattainment.

**Time to accuracy** is the median end-to-end time at the fastest tested budget meeting every applicable error tolerance and the reliability floor. Include adaptation, training, posterior extraction and device synchronization. Report cold and cached compilation separately and declare the primary timing in advance. Pair timing blocks by target and hardware, randomize execution order, and record uncertainty, peak memory and per-particle likelihood and gradient evaluations. Freeze budget choices on development and confirm them independently, or use simultaneous uncertainty bounds across the budgets and candidates searched.

Select only candidates passing all mandatory accuracy and reliability checks. Require the lower uncertainty bound on the equal-target geometric mean speedup over the starting baseline to exceed the practical margin, subject to the per-target slowdown limit. Record nonattainment separately wherever a speed ratio is undefined. Retain the baseline when evidence is inconclusive. Credit a variational substitution only when it also improves on its cheaper matched control.

Compare posterior accuracy with flowMC and Jim’s BlackJAX persistent SMC on the same GPU. Compare CPU jaxpsmc with CPU pocoMC at equal core allocation; label any cross-hardware comparison explicitly. Give external methods declared tuning budgets. Compare evidence only where the implementation estimates it under the same normalization.

## Implementation and publication milestones

Reuse pa_agent for planning, edit boundaries, worktrees and commit-bound review. Reuse pa_autoresearch for immutable requests, fail-closed checks and protected selection. Use Kreacher’s paired measurements, attempt history and finite search budgets. Replace alert-specific scores and deterministic output equality with the sampler evaluator above.

First qualify the verifier and profile the frozen sampler. Pilot the proposal substitution where mutation dominates, or the corrected importance-sampling finish where late tempering dominates. Evaluate the selected substitution on untouched numerical targets and qualify the physics reference before transfer testing. Repeat independent search campaigns and compare with configuration-only tuning at matched compute to support a claim about autonomous research. Publish timing, accuracy, failures and an ablation identifying which replaced operation accounts for the gain.

