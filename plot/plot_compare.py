#!/usr/bin/env python3

import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sphexa.scripts.plot_constants import COLUMNS, EXTRA_LABELS, load

# Bare LaTeX math (no $-delimiters) per metric, so the same symbol can be reused
# both stand-alone and inside the normalized ratio E / E_0.
METRIC_SYMBOLS = {
    "etot":          r"E_\mathrm{tot}",
    "ecin":          r"E_\mathrm{kin}",
    "eint":          r"E_\mathrm{int}",
    "egrav":         r"E_\mathrm{grav}",
    "linmom":        r"|\mathbf{p}|",
    "angmom":        r"|\mathbf{L}|",
    "eMag":          r"E_\mathrm{mag}",
    "meanDivBError": r"\langle |\nabla\cdot\mathbf{B}| \rangle",
    "maxDivBError":  r"\max\,|\nabla\cdot\mathbf{B}|",
    "minDt":         r"\Delta t_\mathrm{min}",
}

# Word description appended in parentheses after the symbol on the axis.
METRIC_DESC = {
    "etot":   "total energy",
    "ecin":   "kinetic energy",
    "eint":   "internal energy",
    "egrav":  "gravitational energy",
    "linmom": "linear momentum",
    "angmom": "angular momentum",
    "eMag":   "magnetic energy",
    "minDt":  "smallest timestep",
}

X_LABELS = {"iteration": "Iteration", "ttot": r"Time $t$"}


# Full y-axis label for a metric: "$symbol$ (description)", falling back to the
# raw metric name if we have no LaTeX symbol for it.
def metric_axis_label(metric):
    sym = METRIC_SYMBOLS.get(metric)
    if sym is None:
        return metric
    desc = METRIC_DESC.get(metric)
    return rf"${sym}$" + (f" ({desc})" if desc else "")


def plot_compare(files, metric="eMag", labels=None, xaxis="ttot",
                 log=False, norm=False, ymin=None, ymax=None, out=None,
                 kind="turb", show=False):
    if labels is not None and len(labels) != len(files):
        raise SystemExit(
            f"--labels has {len(labels)} entries but {len(files)} files were given")

    fig, ax = plt.subplots(figsize=(10, 6))

    if log:
        ax.set_yscale("log")

    for i, fname in enumerate(files):
        d = load(fname)
        if metric not in d:
            avail = ", ".join(d.keys())
            raise SystemExit(
                f"metric '{metric}' not present in {fname}\n  available: {avail}")

        x = d[xaxis]
        y = d[metric]

        if norm:
            y0 = y[0]
            if y0 == 0:
                raise SystemExit(
                    f"--norm: initial {metric} is 0 in {fname}, cannot normalize")
            y = y / y0

        if log:
            pos = y > 0
            x, y = x[pos], y[pos]

        label = labels[i] if labels else os.path.basename(
            os.path.dirname(os.path.abspath(fname)))
        ax.plot(x, y, linewidth=1.3, label=label)

    metric_label = metric_axis_label(metric)
    if metric == "extra":
        metric_label = EXTRA_LABELS.get(kind, "extra (col 12)")
    if norm:
        sym = METRIC_SYMBOLS.get(metric, metric)
        metric_label = rf"${sym} / ({sym})_0$"
    if log:
        metric_label += " (log)"

    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)

    ax.set_xlabel(X_LABELS.get(xaxis, xaxis))
    ax.set_ylabel(metric_label)
    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.3)

    if out is None:
        out = f"compare_{metric}.pdf"
    fig.savefig(out, bbox_inches='tight')
    print(f"Saved: {os.path.abspath(out)}")

    if show:
        matplotlib.use('TkAgg')
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare one constants.txt observable across multiple runs.")
    parser.add_argument("files", nargs="+", help="constants.txt files, one per run")
    parser.add_argument("--metric", default="eMag", choices=COLUMNS,
                        help="observable to compare (default: eMag)")
    parser.add_argument("--labels",
                        help="comma-separated legend labels, one per file "
                             "(e.g. classic,switches,slr); "
                             "defaults to each file's parent directory name")
    parser.add_argument("--xaxis", default="ttot", choices=["ttot", "iteration"],
                        help="x-axis quantity (default: ttot)")
    parser.add_argument("--log", action="store_true", help="use a log y-axis")
    parser.add_argument("--norm", action="store_true",
                        help="normalize each run by its initial value "
                             "(metric / metric_0)")
    parser.add_argument("--ymin", type=float, help="lower y-axis limit")
    parser.add_argument("--ymax", type=float, help="upper y-axis limit")
    parser.add_argument("--out", help="output file (default: compare_<metric>.pdf)")
    parser.add_argument("--kind", choices=["turb", "kh"], default="turb",
                        help="meaning of the trailing 'extra' column 12 "
                             "when --metric extra")
    parser.add_argument("--show", action="store_true", help="show interactive plot")
    args = parser.parse_args()

    labels = args.labels.split(",") if args.labels else None
    plot_compare(args.files, metric=args.metric, labels=labels,
                 xaxis=args.xaxis, log=args.log, norm=args.norm,
                 ymin=args.ymin, ymax=args.ymax,
                 out=args.out, kind=args.kind, show=args.show)
