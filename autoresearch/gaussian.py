"""Adapter for the existing NUM Gaussian experiment and mathematical campaign worker."""

import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from NUMnumerical_experiments import (
    Diagnostics, GaussianMixtureGenerator, GaussianMixtureLikelihood, Prior,
    SamplerConfigJAX, SamplerJAX, SequentialMCExperimentRunner, UNIFORM,
    flow_kwargs, posterior_jax,
)


def bounded_reference(means, covs, weights, low, high, n, seed):
    """IID mixture draws conditional on the NUM prior box, retaining whole rows."""
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(covs)
    rows = np.empty((n, means.shape[1]))
    filled = 0
    while filled < n:
        size = min(n - filled, 4096)
        labels = rng.choice(len(weights), size=size, p=weights)
        noise = rng.standard_normal((size, means.shape[1]))
        batch = means[labels] + np.einsum("bij,bj->bi", chol[labels], noise)
        accepted = batch[np.all((batch >= low) & (batch <= high), axis=1)]
        rows[filled:filled + len(accepted)] = accepted
        filled += len(accepted)
    return rows


def target(cfg):
    options = json.loads(cfg.gaussian_json)
    d, k, n = (options[key] for key in ("n_dims", "nr_of_components", "nr_of_samples"))
    w = np.asarray(options["weights_of_components"], dtype=float)
    if min(d, k) < 1 or n < 2 or w.shape != (k,) or not np.all(w > 0) or not np.isclose(w.sum(), 1):
        raise ValueError("invalid Gaussian dimensions, reference count or mixture weights")
    state = np.random.get_state()
    try:
        np.random.seed(cfg.target_seed)
        with jax.default_device(jax.devices("cpu")[0]):
            _, means, covs, _ = GaussianMixtureGenerator.generate_gaussian_mixture(
                n_dim=d, n_gaussians=k, n_samples=0, width_mean=options["width_mean"],
                width_cov=options["width_cov"], weights=w)
            means, covs = np.asarray(means), np.asarray(covs)
    finally:
        np.random.set_state(state)
    low, high = SequentialMCExperimentRunner.make_auto_bounds_inflated(
        means, covs, prior_low=options["prior_low"], prior_high=options["prior_high"])
    if not all(np.isfinite(a).all() for a in (means, covs, low, high)) or np.any(low >= high):
        raise ValueError("invalid generated Gaussian target")
    w = w / w.sum()
    ref = bounded_reference(means, covs, w, low, high, n, cfg.reference_seed)
    arrays = means, covs, w, low, high, ref
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str(array.shape).encode("ascii"))
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    return arrays, digest.hexdigest()


class GaussianCase(Diagnostics):
    def __init__(self, cfg):
        arrays, self.benchmark_digest = target(cfg)
        means, covs, weights, self.low, self.high, self.true_samples = arrays
        self.mcmc_means, self.mcmc_covs = means, covs
        options = json.loads(cfg.sampler_json)
        self.flow = {k: options.pop(k) for k in tuple(options) if k == "flow" or k.startswith("nfm_")}
        self.trace = options.pop("flow_diagnostics")
        if self.flow["flow"] not in ("off", "nfm", "cdflow"):
            raise ValueError("unknown flow")
        self.n_active = options["n_active"]
        options["n_prior"] = ((options["n_prior"] + self.n_active - 1) // self.n_active) * self.n_active
        self.n_total, self.n_prior, self.n_max_steps, self.metric = (
            options[k] for k in ("n_total", "n_prior", "n_max_steps", "metric"))
        self.config = SamplerConfigJAX(n_dim=means.shape[1], blob_dim=0, enable_flow_evidence=False, **options)
        self.params = dict(n_dims=means.shape[1], n_active=self.n_active)
        self.prior = Prior.create(jnp.full(means.shape[1], UNIFORM, dtype=jnp.int32),
                                  jnp.asarray(np.stack((self.low, self.high), axis=1)))
        self.like = GaussianMixtureLikelihood(jnp.asarray(means), jnp.asarray(covs), jnp.asarray(weights))
        self.variance = jnp.asarray(np.diagonal(covs, axis1=-2, axis2=-1))
        self.inputs = self.prior, self.like.params, self.variance

    def build_sampler(self, key, seed):
        self.seed = seed
        c = self.config
        mixture = self.like.params
        approx = None
        if c.delayed_acceptance:
            precision = 1 / self.variance
            log_scale = mixture.log_w - 0.5 * jnp.sum(jnp.log(2 * jnp.pi * self.variance), axis=-1)

            def approx(x):
                quad = jnp.sum(jnp.square(x - mixture.means) * precision, axis=-1)
                return jax.scipy.special.logsumexp(log_scale - 0.5 * quad)

        def observe(x):
            def log_component(mean, chol, constant):
                white = jax.scipy.linalg.solve_triangular(chol, (x - mean).T, lower=True)
                return constant - 0.5 * jnp.sum(white**2, axis=0)
            logits = jax.vmap(log_component)(mixture.means, mixture.chols, mixture.log_w + mixture.log_norms)
            return jax.nn.softmax(logits.T, axis=-1)

        observe.component_responsibilities = True
        self.observe = observe if self.trace else None
        kwargs = jax.block_until_ready(flow_kwargs(self.flow, c.n_dim, key))
        sampler = SamplerJAX(self.prior, self.like.loglike_single, c,
                             diagnostic_observables=self.observe, loglike_approx_single_fn=approx, **kwargs)
        return lambda inputs, run_key: sampler.run(run_key, self.n_total)

    def diagnose(self, out, key, folder, status):
        c = self.config
        seed = self.seed
        diagnostic = Path(folder) / "sampler_diagnostics" / f"seed_{seed}"
        diagnostic.mkdir(parents=True, exist_ok=True)
        self.params["outdir"] = str(diagnostic)
        self.out = out
        self.plot_diagnostics()
        if status.value != "completed":
            return
        post = posterior_jax(out.state, key=jax.random.fold_in(key, 1), do_resample=True,
                             resample_method=jnp.int32(c.resample == "syst"), trim_importance_weights=True,
                             ess_trim=jnp.asarray(c.trim_ess), bins_trim=c.bins, beta_final=jnp.float64(1))
        w = np.asarray(post.weights)
        if int(post.resample_status) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1):
            raise ValueError("invalid posterior weights or resampling status")
        ref = self.true_samples
        rows = np.asarray(post.samples_resampled)
        if len(rows) < len(ref):
            raise ValueError("too few posterior resamples for the configured comparison")
        if c.resample == "syst":
            idx = np.random.default_rng(seed).choice(len(rows), len(ref), replace=False)
            self.samples = rows[idx]
        else:
            self.samples = rows[:len(ref)]
        x = self.samples
        if not np.isfinite(x).all() or np.any((x < self.low) | (x > self.high)):
            raise ValueError("posterior contains invalid coordinates")
        scale = ref.std(axis=0)
        scale2 = np.square(ref).std(axis=0)
        if np.any(scale == 0) or np.any(scale2 == 0):
            raise ValueError("degenerate reference coordinate")
        mass = self._compute_mode_mass_recovery(ref, x)
        distance = self._sliced_wasserstein_2(ref / scale, x / scale, n_projections=64, seed=0)
        metrics = dict(mean_error=((x.mean(0) - ref.mean(0)) / scale).tolist(),
                       second_moment_error=((np.square(x).mean(0) - np.square(ref).mean(0)) / scale2).tolist(),
                       mode_mass_error=100 * float(mass["max_abs_error"]), sliced_w2=distance["sw2"])
        if self.observe is not None:
            from jaxpsmc.normalizing_flow.diagnostics_report import write_flow_diagnostics
            write_flow_diagnostics(diagnostic, out.flow_diagnostics, out.state, post, x, self.observe,
                                   tuple(f"component {i}" for i in range(len(self.mcmc_means))),
                                   flow=self.flow["flow"], kernel=c.kernel, seed=seed, mode=c.sampling_mode,
                                   delayed_acceptance=c.delayed_acceptance,
                                   reference=np.asarray(self.observe(jnp.asarray(ref)).mean(0)))
        self.params["outdir"] = str(Path(folder) / "corner_plot" / f"seed_{seed}")
        self.plot_corner()
        return metrics


prepare = GaussianCase
