"""Run from this directory with python banana_experiment.py --nr-of-components 3."""

import argparse
import inspect
from itertools import count
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from banana_diagnostics import Diagnostics
from banana_likelihood import BananaLikelihood
from banana_mixture import geometry, reference_samples
from jaxpsmc import UNIFORM, Prior, SamplerConfigJAX, SamplerJAX, posterior_jax

# Edit this list, then run python banana_experiment.py.
# Command-line arguments override individual entries.
# fmt: off
EXAMPLE_ARGS = [
    # Output (defaults to the results folder beside this script)
    "--experiment-type", "banana",
    "--outdir", str(Path(__file__).resolve().parent / "results"),

    # Banana mixture (equal weights before conditioning on the box)
    "--n-dims", "15",
    "--nr-of-samples", "10000",
    "--nr-of-components", "3",  # 1, 2 or 3
    "--prior-low", "-10.0",
    "--prior-high", "10.0",

    # Particles and steps
    "--n-effective", "500",
    "--n-active", "250",
    "--n-prior", "5000",
    "--n-total", "5000",
    "--pc-n-steps", "20",
    "--pc-n-max-steps", "100",
    "--keep-max", "15000",
    "--sampling-mode", "truncated_persistent",  # persistent or truncated_persistent
    "--random-state", "0",

    # Sampling
    "--metric", "ess",            # ess or uss
    "--resample", "mult",         # mult or syst
    "--transform", "probit",      # probit or logit
    "--stratification", "off",    # off or on
    "--precondition",             # replace with --no-precondition to disable
    "--dynamic",                  # replace with --no-dynamic to disable

    # Flows (uncomment all three NFM settings only when using nfm)
    "--flow", "off",              # off, cdflow or nfm
    "--flow-diagnostics",         # comment out to disable
    # "--nfm-channels", "64",
    # "--nfm-blocks", "2",
    # "--nfm-layers", "2",

    # Proposal and weight trimming
    "--proposal-scale", "0.0",
    "--trim-ess", "0.99",
    "--bins", "1000",
    "--bisect-steps", "1000",

    # Delayed acceptance
    #"--delayed-acceptance",       # comment out to disable
    #"--da-c-const", "0.01",
    #"--da-d-const", "2.0",

    # Mutation kernel
    "--kernel", "pcn",            # pcn, li_pcn or dili_pcn

    # LI-pCN
    "--li-rank", "8",
    "--li-lis-scale", "1.0",
    "--li-cs-scale", "1.0",
    "--li-var-floor", "1e-8",
    "--li-complement-var", "1.0",

    # DILI-pCN
    "--dili-autodiff-gnh",       # comment out to disable
    "--dili-rank", "4",
    "--dili-n-lis-particles", "8",
    "--dili-lis-scale", "1.0",
    "--dili-cs-scale", "1.0",
    "--dili-gnh-floor", "1e-10",
    "--dili-cov-floor", "1e-8",
    "--dili-complement-var", "1.0",
]
# fmt: on

parser = argparse.ArgumentParser(
    description="Compare jaxpsmc against a conditional banana mixture."
)
parser.add_argument("--experiment-type", choices=["banana"], default="banana")
parser.add_argument("--n-dims", type=int, default=10)
parser.add_argument("--nr-of-components", type=int, choices=(1, 2, 3), default=3)
parser.add_argument("--nr-of-samples", type=int, default=10000)
parser.add_argument(
    "--outdir", default=str(Path(__file__).resolve().parent / "results")
)
parser.add_argument(
    "--flow-diagnostics", action=argparse.BooleanOptionalAction, default=False
)
parser.add_argument(
    "--delayed-acceptance", action=argparse.BooleanOptionalAction, default=False
)
parser.add_argument("--prior-low", type=float, default=-10.0, help="Prior lower bound.")
parser.add_argument("--prior-high", type=float, default=10.0, help="Prior upper bound.")
parser.add_argument("--n-effective", type=int, default=500)
parser.add_argument("--n-active", type=int, default=250)
parser.add_argument("--n-prior", type=int, default=5000)
parser.add_argument("--n-total", type=int, default=5000)
parser.add_argument(
    "--pc-n-steps",
    type=int,
    default=20,
    help="Flow-off mutation stopping parameter. Adaptive flows derive it from dimension.",
)
parser.add_argument(
    "--pc-n-max-steps",
    type=int,
    default=100,
    help="Outer SMC stage limit; also the mutation cap when flow is off.",
)
parser.add_argument("--keep-max", type=int, default=15000)
parser.add_argument(
    "--sampling-mode",
    type=str,
    default="truncated_persistent",
    choices=["persistent", "truncated_persistent"],
)
parser.add_argument("--random-state", type=int, default=0)
parser.add_argument(
    "--precondition", action="store_true", default=True
)  # keep True by default
parser.add_argument("--no-precondition", action="store_false", dest="precondition")
parser.add_argument("--dynamic", action="store_true", default=True)
parser.add_argument("--no-dynamic", action="store_false", dest="dynamic")
parser.add_argument("--metric", type=str, default="ess", choices=["ess", "uss"])
parser.add_argument("--resample", type=str, default="mult", choices=["mult", "syst"])
parser.add_argument(
    "--stratification",
    choices=("off", "on"),
    default="off",
    help="Use likelihood-ordered stratified resampling for SMC ancestors.",
)
parser.add_argument(
    "--transform", type=str, default="probit", choices=["probit", "logit"]
)
flow_choice = parser.add_mutually_exclusive_group()
flow_choice.add_argument(
    "--flow",
    choices=("nfm", "off", "cdflow"),
    default="off",
    help="Select off (identity), nfm (NFM), or cdflow (CDFlow).",
)
flow_choice.add_argument(
    "--use-identity-flow",
    dest="flow",
    action="store_const",
    const="off",
    help=argparse.SUPPRESS,
)
parser.add_argument("--nfm-channels", type=int)
parser.add_argument("--nfm-blocks", type=int)
parser.add_argument("--nfm-layers", type=int)

parser.add_argument(
    "--da-c-const",
    type=float,
    default=0.01,
)
parser.add_argument(
    "--da-d-const",
    type=float,
    default=2.0,
)

parser.add_argument(
    "--kernel",
    type=str,
    default="pcn",
    choices=["pcn", "li_pcn", "dili_pcn"],
    help="Mutation kernel: pcn, li_pcn, dili_pcn.",
)

# empirical likelihood-informed pCN options
parser.add_argument(
    "--li-rank",
    type=int,
    default=8,
    help="Rank of empirical likelihood-informed subspace for li_pcn.",
)
parser.add_argument(
    "--li-lis-scale",
    type=float,
    default=1.0,
    help="Proposal scale multiplier inside empirical LIS.",
)
parser.add_argument(
    "--li-cs-scale",
    type=float,
    default=1.0,
    help="Proposal scale multiplier in complement subspace.",
)
parser.add_argument(
    "--li-var-floor",
    type=float,
    default=1e-8,
    help="Variance floor for empirical LI-pCN covariance eigenvalues.",
)
parser.add_argument(
    "--li-complement-var",
    type=float,
    default=1.0,
    help="Reference variance used in the complement subspace.",
)

# Hessian/GNH-based DILI-pCN options
parser.add_argument("--dili-rank", type=int, default=4)
parser.add_argument("--dili-n-lis-particles", type=int, default=8)
parser.add_argument("--dili-lis-scale", type=float, default=1.0)
parser.add_argument("--dili-cs-scale", type=float, default=1.0)
parser.add_argument("--dili-gnh-floor", type=float, default=1e-10)
parser.add_argument("--dili-cov-floor", type=float, default=1e-8)
parser.add_argument("--dili-complement-var", type=float, default=1.0)
parser.add_argument(
    "--dili-autodiff-gnh",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Use autodiff Hessian of negative log-likelihood to construct the DILI/GNH geometry.",
)

# additional sampling params
parser.add_argument("--proposal-scale", type=float, default=0.0)
parser.add_argument("--trim-ess", type=float, default=0.99)
parser.add_argument("--bins", type=int, default=1000)
parser.add_argument("--bisect-steps", type=int, default=1000)


def flow_kwargs(params, dimension, sampler_key):
    """Build the selected flow once, before the sampler's compiled run."""
    if params.get("flow", "off") == "off":
        return {}
    # Both learned maps use the reserved initialization stream.
    flow_key = jax.random.fold_in(sampler_key, 2)
    if params["flow"] == "cdflow":
        from jaxpsmc.normalizing_flow.cdf import CDFlow, CDFlowConfig

        flow = CDFlow.initialize(CDFlowConfig(n_dim=dimension), flow_key)
        return {"flow": flow, "adaptive_flow": True}

    from jaxpsmc.normalizing_flow.nfm import NFMConfig, NFMFlow

    config = NFMConfig(
        n_dim=dimension,
        channels=params["nfm_channels"],
        n_blocks=params["nfm_blocks"],
        n_layers=params["nfm_layers"],
    )
    flow = NFMFlow.initialize(config, flow_key)
    return {"flow": flow, "adaptive_nfm": True}


def parse_run_args(argv):
    defaults = parser.parse_args(EXAMPLE_ARGS)
    args = parser.parse_args(argv, namespace=defaults)
    nfm = {k: v for k, v in vars(args).items() if k.startswith("nfm_")}
    if args.flow != "nfm" and any(v is not None for v in nfm.values()):
        parser.error("NFM arguments require --flow nfm")
    if args.flow != "off" and not args.precondition:
        parser.error(f"--flow {args.flow} requires preconditioned mutation")
    if args.flow == "nfm":
        missing = [k for k, v in nfm.items() if v is None]
        if missing:
            parser.error(
                "--flow nfm requires "
                + ", ".join("--" + k.replace("_", "-") for k in missing)
            )
    return args


def make_config(args):
    # Older jaxpsmc builds predate stratification. Never silently ignore "on".
    options = {}
    if "stratification" in inspect.signature(SamplerConfigJAX).parameters:
        options["stratification"] = args.stratification
    elif args.stratification != "off":
        raise ValueError("Installed jaxpsmc lacks stratification support.")
    n_prior = ((args.n_prior + args.n_active - 1) // args.n_active) * args.n_active
    return SamplerConfigJAX(
        n_dim=args.n_dims,
        n_prior=n_prior,
        n_steps=args.pc_n_steps,
        n_max_steps=args.pc_n_max_steps,
        preconditioned=args.precondition,
        n_effective=args.n_effective,
        n_active=args.n_active,
        n_total=args.n_total,
        proposal_scale=args.proposal_scale,
        kernel=args.kernel,
        li_rank=args.li_rank,
        li_lis_scale=args.li_lis_scale,
        li_cs_scale=args.li_cs_scale,
        li_var_floor=args.li_var_floor,
        li_complement_var=args.li_complement_var,
        dili_rank=args.dili_rank,
        dili_n_lis_particles=args.dili_n_lis_particles,
        dili_lis_scale=args.dili_lis_scale,
        dili_cs_scale=args.dili_cs_scale,
        dili_gnh_floor=args.dili_gnh_floor,
        dili_cov_floor=args.dili_cov_floor,
        dili_complement_var=args.dili_complement_var,
        dili_autodiff_gnh=args.dili_autodiff_gnh,
        sampling_mode=args.sampling_mode,
        keep_max=args.keep_max,
        trim_ess=args.trim_ess,
        bins=args.bins,
        bisect_steps=args.bisect_steps,
        dynamic=args.dynamic,
        metric=args.metric,
        resample=args.resample,
        transform=args.transform,
        delayed_acceptance=args.delayed_acceptance,
        da_c_const=args.da_c_const,
        da_d_const=args.da_d_const,
        blob_dim=0,
        enable_flow_evidence=False,
        **options,
    )


def new_directory(base):
    for i in count(1):
        path = Path(base) / f"results_{i}"
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            continue
        return path


def main(argv=None):
    jax.config.update("jax_enable_x64", True)
    args = parse_run_args(argv)
    if min(args.n_active, args.n_prior, args.n_effective, args.n_total) <= 0:
        parser.error("Particle counts must be positive.")
    cfg = make_config(args)
    dim = args.n_dims
    model = geometry(dim, args.nr_of_components, args.prior_low, args.prior_high)
    likelihood = BananaLikelihood(model)
    reference = reference_samples(
        model, args.nr_of_samples, args.prior_low, args.prior_high
    )
    bounds = jnp.tile(
        jnp.array([args.prior_low, args.prior_high], dtype=jnp.float64), (dim, 1)
    )
    prior = Prior.create(jnp.full((dim,), UNIFORM, dtype=jnp.int32), bounds)
    key = jax.random.PRNGKey(args.random_state)
    observe = None
    if args.flow_diagnostics:

        def responsibilities(x):
            return jax.nn.softmax(likelihood.components(x), axis=-1)

        responsibilities.component_responsibilities = True
        observe = responsibilities
    sampler = SamplerJAX(
        prior,
        likelihood.loglike_single,
        cfg,
        diagnostic_observables=observe,
        loglike_approx_single_fn=likelihood.approximate
        if args.delayed_acceptance
        else None,
        **flow_kwargs(vars(args), dim, key),
    )
    args.outdir = str(new_directory(args.outdir))
    print(
        "Device",
        jax.devices()[0],
        "config",
        vars(args),
        "adjusted n_prior",
        cfg.n_prior,
        flush=True,
    )
    from jaxpsmc.normalizing_flow.diagnostics import FlowFitError

    try:
        out = sampler.run(key, cfg.n_total)
    except FlowFitError as failure:
        if failure.trace is not None:
            from jaxpsmc.normalizing_flow.diagnostics_report import write_failed_fit

            write_failed_fit(args.outdir, failure.trace, args.flow, args.random_state)
        raise
    steps = int(out.state.t)
    # Match the supplied sampler's beta tolerance. Posterior weights use beta=1.
    if steps < 1 or not 0 <= 1.0 - float(out.state.beta[steps - 1]) < 1e-4:
        raise RuntimeError("SMC did not reach beta=1. Check --pc-n-max-steps.")
    post = posterior_jax(
        out.state,
        key=jax.random.fold_in(key, 1),
        do_resample=True,
        resample_method=jnp.int32(0 if args.resample == "mult" else 1),
        trim_importance_weights=True,
        ess_trim=jnp.asarray(cfg.trim_ess, dtype=jnp.float64),
        bins_trim=cfg.bins,
        beta_final=jnp.asarray(1.0, dtype=jnp.float64),
    )
    if int(post.resample_status) != 0:
        raise RuntimeError("Posterior resampling failed.")
    draws = post.samples_resampled
    if args.resample == "syst" and len(draws) > args.nr_of_samples:
        # A prefix of ordered systematic draws is biased toward early particles.
        draws = jax.random.permutation(jax.random.fold_in(key, 3), draws, axis=0)
    samples = np.asarray(draws[: args.nr_of_samples])
    if not np.all((samples >= args.prior_low) & (samples <= args.prior_high)):
        raise RuntimeError("Nonfinite or out-of-box posterior draws.")
    print(
        "Samples",
        samples.shape,
        "logZ",
        float(out.logz),
        "logZerr",
        float(out.logz_err),
    )
    if observe is not None:
        from jaxpsmc.normalizing_flow.diagnostics_report import write_flow_diagnostics

        write_flow_diagnostics(
            args.outdir,
            out.flow_diagnostics,
            out.state,
            post,
            samples,
            observe,
            tuple(f"component {i}" for i in range(args.nr_of_components)),
            flow=args.flow,
            kernel=cfg.kernel,
            seed=args.random_state,
            mode=cfg.sampling_mode,
            delayed_acceptance=cfg.delayed_acceptance,
            reference=np.asarray(observe(jnp.asarray(reference)).mean(axis=0)),
        )
    Diagnostics(args, reference, samples, out, likelihood).run()


if __name__ == "__main__":
    main()
