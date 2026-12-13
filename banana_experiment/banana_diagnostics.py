"""Numerical experiment diagnostics with banana-specific mode assignments."""

from pathlib import Path

import corner
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial.distance import cdist, pdist


def mmd_squared(x, y):
    """Same off-diagonal RBF estimator as NUMdiagnostics, in bounded-memory blocks."""
    pooled = np.vstack((x, y))
    if len(pooled) > 2000:
        pooled = pooled[
            np.random.default_rng(0).choice(len(pooled), 2000, replace=False)
        ]
    distances = pdist(pooled, metric="sqeuclidean")
    positive = distances[distances > 0]
    median = np.sqrt(np.median(positive)) if positive.size else 1.0
    scales = median * np.array([0.5, 1.0, 2.0, 4.0])

    def average(left, right):
        same = left is right
        total = np.zeros(len(scales))
        for i in range(0, len(left), 256):
            d2 = cdist(left[i : i + 256], right, "sqeuclidean")
            if same:
                np.fill_diagonal(d2[:, i:], np.inf)
            scratch = np.empty_like(d2)
            for k, scale in enumerate(scales):
                np.multiply(d2, -0.5 / scale**2, out=scratch)
                total[k] += np.exp(scratch, out=scratch).sum()
        return total / (len(left) * (len(right) - int(same)))

    return scales, average(x, x) + average(y, y) - 2 * average(x, y)


def sliced_w2(x, y):
    rng = np.random.default_rng(0)
    n = min(len(x), len(y))
    if len(x) > n:
        x = x[rng.choice(len(x), n, replace=False)]
    if len(y) > n:
        y = y[rng.choice(len(y), n, replace=False)]
    directions = rng.normal(size=(128, x.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.sqrt(
        np.mean(
            (np.sort(x @ directions.T, axis=0) - np.sort(y @ directions.T, axis=0)) ** 2
        )
    )


class Diagnostics:
    def __init__(self, args, reference, samples, out, likelihood):
        self.args = args
        self.path = Path(args.outdir)
        self.reference = reference
        self.samples = samples
        self.out = out
        self.likelihood = likelihood

    def run(self):
        if len(self.samples) < 2:
            raise ValueError("Too few posterior samples for diagnostics.")
        self.statistics()
        self.trajectory()
        self.corner()

    def statistics(self):
        def mass(x):
            scores = self.likelihood.components(jnp.asarray(x))
            labels = np.asarray(jnp.argmax(scores, axis=-1))
            return np.bincount(labels, minlength=self.args.nr_of_components) / len(x)

        x, y = self.reference, self.samples
        ref, est = mass(x), mass(y)
        error = np.abs(ref - est)
        p, q = y.var(0) + 1e-12, x.var(0) + 1e-12
        kl = 0.5 * np.sum(np.log(q / p) + (p + (y.mean(0) - x.mean(0)) ** 2) / q - 1)
        scales, mmd = mmd_squared(x, y)
        sw = sliced_w2(x, y)
        with (self.path / "diagnostic_statistics.txt").open("w", encoding="utf-8") as f:
            print(vars(self.args), file=f)
            print(
                "logZ",
                float(self.out.logz),
                "logZerr",
                float(self.out.logz_err),
                file=f,
            )
            for label, draws in [("Reference", x), ("jaxpsmc", y)]:
                print(label, len(draws), "draws", file=f)
                print(
                    "mean",
                    draws.mean(0),
                    "variance",
                    draws.var(0),
                    "std",
                    draws.std(0),
                    sep="\n",
                    file=f,
                )
            print("Mode masses by largest exact component density", file=f)
            print(
                "reference",
                ref,
                "jaxpsmc",
                est,
                "absolute error",
                error,
                sep="\n",
                file=f,
            )
            print(
                "L1",
                error.sum(),
                "mean absolute error",
                error.mean(),
                "max absolute error",
                error.max(),
                file=f,
            )
            print("Diagonal Gaussian KL (jaxpsmc || reference)", kl, file=f)
            print("RBF bandwidth and off-diagonal MMD squared", file=f)
            for scale, value in zip(scales, mmd, strict=True):
                print(scale, value, file=f)
            print("Sliced W2 (128 projections)", sw, "squared", sw**2, file=f)

    def trajectory(self):
        state = self.out.state
        t = int(state.t)
        beta = np.asarray(state.beta[:t])
        sigma = np.where(
            beta > 0,
            np.asarray(state.efficiency[:t]) * 2.38 / np.sqrt(self.args.n_dims),
            np.nan,
        )
        with PdfPages(self.path / "diagnostics.pdf") as pdf:
            for series in [
                [
                    ("Beta", beta),
                    (
                        "ESS / active particles",
                        np.asarray(state.ess[:t]) / self.args.n_active,
                    ),
                    ("log Z", state.logz[:t]),
                ],
                [("Acceptance", state.accept[:t]), ("Proposal scale", sigma)],
            ]:
                fig, axes = plt.subplots(
                    len(series), 1, figsize=(10, 8), layout="constrained"
                )
                for ax, (label, values) in zip(axes, series, strict=True):
                    ax.plot(np.asarray(values), ".-")
                    ax.set_ylabel(label)
                    ax.grid(alpha=0.25)
                axes[-1].set_xlabel("SMC iteration")
                pdf.savefig(fig)
                plt.close(fig)

    def corner(self):
        fig = None
        handles = []
        d = self.args.n_dims
        for draws, color, label in [
            (self.reference, "#cc382b", "Reference"),
            (self.samples, "#1362ad", "jaxpsmc"),
        ]:
            fig = corner.corner(
                draws,
                fig=fig,
                color=color,
                bins=60,
                range=[(self.args.prior_low, self.args.prior_high)] * d,
                labels=[f"$x_{{{i + 1}}}$" for i in range(d)],
                hist_kwargs={"density": True},
                plot_density=False,
                no_fill_contours=True,
                quiet=True,
            )
            handles.append(plt.Line2D([], [], color=color, label=label))
        for ax in np.asarray(fig.axes).reshape(d, d).diagonal():
            ax.relim()
            ax.autoscale(enable=True, axis="y")
            ax.set_ylim(bottom=0)
        fig.legend(handles=handles, loc="upper right")
        fig.savefig(self.path / "true_vs_mcmc_corner_plot.pdf", bbox_inches="tight")
        plt.close(fig)
