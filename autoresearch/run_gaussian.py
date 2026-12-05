"""Run from either checkout using the Python environment that runs NUMexperiment."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "gaussian.toml")
    parser.add_argument("--core", type=Path, default=EXAMPLES.parent / "jaxpsmc")
    parser.add_argument("--worker-timeout", type=float, default=7200)
    parser.add_argument("--agent-timeout", type=float, default=1800)
    parser.add_argument("--probe", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    core, config = args.core.resolve(), args.config.resolve()
    sys.path.insert(0, str(core))
    from autoresearch.config import load_config
    from autoresearch.evaluation.worker import _checkout, environment_digest

    cfg = load_config(config)
    if args.probe:
        sys.path.insert(1, str(EXAMPLES / "numerical_experiments"))
        import jax
        from gaussian import target
        device = jax.devices()[0]
        if device.platform != cfg.device:
            raise RuntimeError(f"requested {cfg.device}, initialized {device.platform}")
        _, digest = target(cfg)
        args.probe.write_text(json.dumps([digest, environment_digest(device)]), encoding="utf-8")
        return

    def revision(repo):
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

    baseline, examples = revision(core), revision(EXAMPLES)
    _checkout(core, baseline)
    _checkout(EXAMPLES, examples, examples=True)
    env = os.environ.copy()
    env.update(JAX_ENABLE_X64="true", JAX_ENABLE_COMPILATION_CACHE="false", MPLBACKEND="Agg")
    if cfg.device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / "probe.json"
        subprocess.run([sys.executable, "-B", __file__, "--config", str(config), "--core", str(core),
                        "--probe", str(reply)], env=env, check=True, timeout=args.worker_timeout)
        benchmark, environment = json.loads(reply.read_text(encoding="utf-8"))
    os.environ["MPLBACKEND"] = "Agg"
    from autoresearch.runner import run_campaign
    report = run_campaign(config, core, EXAMPLES, baseline_revision=baseline, examples_revision=examples,
                          benchmark_digest=benchmark, environment_digest=environment,
                          worker_timeout=args.worker_timeout, agent_timeout=args.agent_timeout)
    print(report)


if __name__ == "__main__":
    main()
