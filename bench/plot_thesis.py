#!/usr/bin/env python3
"""Thesis-ready figures: weak scaling, strong scaling, kernel comparison.

Takes two benchmark runs (one alphaB=0.5, one SLR) and produces three
publication figures comparing hydro, MHD-a05, and MHD-SLR performance.

Usage:
    python3 scripts/plot_thesis.py --a05 v4-a05 --slr v4-slr [--clean]
    python3 scripts/plot_thesis.py --a05 v4-a05 --slr v4-slr --clean --out-dir thesis/figures
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Kernel display names — edit this dict to control bar-chart labels
# ---------------------------------------------------------------------------
KERNEL_LABELS = {
    'FindNeighbors':              'Neighbor Search',
    'IadVelocityDivCurlGradh':   'IAD',
    'MomentumAndEnergy':          'Momentum & Energy',
    'Generalized Volume Elements':'Volume Elements',
    'InductionAndDissipation':    'Induction & Dissipation',
    'XMass':                      'XMass',
    'AVswitches':                 'AV Switches',
    'mpi::synchronizeHalos':      'Halo Exchange',
    'domain::sync':               'Domain Sync',
    'Timestep':                   'Timestep',
    'UpdateQuantities':           'Update Quantities',
    'EquationOfState':            'Equation of State',
    'Upsweep':                    'Upsweep',
    'Gravity':                    'Gravity',
    'FileOutput':                 'File I/O',
}

# Kernels to exclude from the kernel comparison (negligible cost, noisy ratios)
KERNEL_EXCLUDE = {'Timestep', 'UpdateQuantities', 'EquationOfState', 'FileOutput'}

# Series styling
COLORS = {
    'hydro':   '#55A868',
    'mhd-a05': '#DD8452',
    'mhd-slr': '#4C72B0',
    'ideal':   '#888888',
}
LABELS = {
    'hydro':   'Hydro',
    'mhd-a05': 'MHD (a05)',
    'mhd-slr': 'MHD (SLR)',
    'ideal':   'Ideal',
}
MARKERS = {
    'hydro':   's',
    'mhd-a05': 'o',
    'mhd-slr': 'D',
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
def apply_clean_style():
    matplotlib.rcParams['font.family'] = 'serif'
    matplotlib.rcParams['font.serif'] = [
        'Times New Roman', 'Nimbus Roman', 'Liberation Serif', 'STIXGeneral']
    matplotlib.rcParams['mathtext.fontset'] = 'stix'
    matplotlib.rcParams['font.size'] = 13
    matplotlib.rcParams['axes.titlesize'] = 14
    matplotlib.rcParams['axes.labelsize'] = 14
    matplotlib.rcParams['xtick.labelsize'] = 12
    matplotlib.rcParams['ytick.labelsize'] = 12
    matplotlib.rcParams['legend.fontsize'] = 12


# ---------------------------------------------------------------------------
# Data helpers (same as plot_scaling.py)
# ---------------------------------------------------------------------------
def load_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2


def group_by(rows, key_fn):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    return groups


def iter_total(rows):
    by_iter = defaultdict(float)
    for r in rows:
        by_iter[(r['job_id'], int(r['iteration']))] += float(r['time_s'])
    return median(list(by_iter.values()))


def kernel_medians(rows):
    by_job_iter = defaultdict(lambda: defaultdict(float))
    for r in rows:
        key = (r['job_id'], int(r['iteration']))
        by_job_iter[key][r['kernel']] += float(r['time_s'])
    by_kernel = defaultdict(list)
    for key, kernels in by_job_iter.items():
        for k, t in kernels.items():
            by_kernel[k].append(t)
    return {k: median(ts) for k, ts in by_kernel.items()}


def best_per_gpu(pairs, ppg, target_ppg):
    by_gpu = defaultdict(list)
    for p in pairs:
        by_gpu[p[1]].append(p)
    result = []
    for g in sorted(by_gpu):
        best = min(by_gpu[g], key=lambda p: abs(ppg[p] - target_ppg))
        result.append(best)
    return result


def split_hydro_mhd(rows):
    hydro = [r for r in rows if 'magneto' not in r['prop']]
    mhd = [r for r in rows if 'magneto' in r['prop']]
    return hydro, mhd


def filter_rows(rows):
    rows = [r for r in rows if r.get('category') != 'io']
    rows = [r for r in rows if r.get('n', '?') != '?' and r.get('ntasks', '?') != '?']
    return rows


# ---------------------------------------------------------------------------
# Strong scaling configs — fixed N, varying ntasks
# ---------------------------------------------------------------------------
def get_strong_configs(rows):
    by_n = group_by(rows, lambda r: int(r['n']))
    best_n = max(by_n.keys(),
                 key=lambda n: len(set(int(r['ntasks']) for r in by_n[n])))
    return best_n, by_n[best_n]


# ---------------------------------------------------------------------------
# Weak scaling configs — varying N and ntasks, ~constant particles/GPU
# ---------------------------------------------------------------------------
def get_weak_configs(rows):
    by_n_gpus = group_by(rows, lambda r: (int(r['n']), int(r['ntasks'])))
    all_pairs = sorted(by_n_gpus.keys(), key=lambda x: x[1])
    if len(all_pairs) < 2:
        return [], {}, 0
    ppg = {p: p[0]**3 / p[1] for p in all_pairs}
    target_ppg = median(list(ppg.values()))
    weak_pairs = [p for p in all_pairs
                  if abs(ppg[p] - target_ppg) / target_ppg < 0.35]
    weak_pairs = best_per_gpu(weak_pairs, ppg, target_ppg)
    return weak_pairs, by_n_gpus, target_ppg


# ---------------------------------------------------------------------------
# Figure 1: Strong scaling
# ---------------------------------------------------------------------------
def plot_strong_scaling(hydro_rows, mhd_a05_rows, mhd_slr_rows, out_dir):
    series = [
        ('hydro',   hydro_rows),
        ('mhd-a05', mhd_a05_rows),
        ('mhd-slr', mhd_slr_rows),
    ]

    # Find the N that gives the most GPU counts across all series
    all_mhd = mhd_a05_rows + mhd_slr_rows
    by_n = group_by(all_mhd, lambda r: int(r['n']))
    best_n = max(by_n.keys(),
                 key=lambda n: len(set(int(r['ntasks']) for r in by_n[n])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    all_gpu_counts = set()
    speedup_data = {}
    efficiency_data = {}

    for key, rows in series:
        subset = [r for r in rows if int(r['n']) == best_n]
        by_gpus = group_by(subset, lambda r: int(r['ntasks']))
        if len(by_gpus) < 2:
            continue
        gpu_counts = sorted(by_gpus.keys())
        all_gpu_counts |= set(gpu_counts)
        t_per_iter = {g: iter_total(by_gpus[g]) for g in gpu_counts}
        t_base = t_per_iter[gpu_counts[0]]
        speedups = [t_base / t_per_iter[g] for g in gpu_counts]
        effs = [s / (g / gpu_counts[0]) * 100
                for s, g in zip(speedups, gpu_counts)]
        speedup_data[key] = (gpu_counts, speedups)
        efficiency_data[key] = (gpu_counts, effs)

    if not speedup_data:
        print('WARNING: Not enough data for strong scaling', file=sys.stderr)
        return

    sorted_all = sorted(all_gpu_counts)
    ax1.plot(sorted_all, [g / sorted_all[0] for g in sorted_all],
             '--', color=COLORS['ideal'], linewidth=1, label=LABELS['ideal'])

    for key in ('hydro', 'mhd-a05', 'mhd-slr'):
        if key not in speedup_data:
            continue
        gc, sp = speedup_data[key]
        ax1.plot(gc, sp, marker=MARKERS[key], color=COLORS[key],
                 linewidth=2, markersize=7, label=LABELS[key])

    ax1.set_xlabel('Number of GPUs')
    ax1.set_ylabel('Relative speedup')
    ax1.legend()
    # ax1.grid(alpha=0.3)
    ax1.set_xscale('log', base=2)
    ax1.set_xticks(sorted_all)
    ax1.set_yscale('log')
    ax1.set_ylim(1.0, 10)
    ax1.set_xticklabels([str(g) for g in sorted_all])
    ax1.minorticks_off()

    ax2.axhline(100, color=COLORS['ideal'], linewidth=1, linestyle='--')
    for key in ('hydro', 'mhd-a05', 'mhd-slr'):
        if key not in efficiency_data:
            continue
        gc, ef = efficiency_data[key]
        ax2.plot(gc, ef, marker=MARKERS[key], color=COLORS[key],
                 linewidth=2, markersize=7, label=LABELS[key])

    ax2.set_xlabel('Number of GPUs')
    ax2.set_ylabel('Parallel efficiency (%)')
    ax2.legend()
    # ax2.grid(alpha=0.3)
    ax2.set_xscale('log', base=2)
    ax2.set_xticks(sorted_all)
    # ax2.set_yscale('log')
    ax2.set_xticklabels([str(g) for g in sorted_all])
    ax2.minorticks_off()
    ax2.set_ylim(0, 115)

    # fig.suptitle('Strong scaling (n={}, {:.1f}M particles)'.format(
    #     best_n, best_n**3 / 1e6), fontsize=14)
    fig.tight_layout()
    path = os.path.join(out_dir, 'thesis_strong_scaling.pdf')
    fig.savefig(path, bbox_inches='tight')
    print('Saved: {}'.format(path))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Weak scaling
# ---------------------------------------------------------------------------
def plot_weak_scaling(hydro_rows, mhd_a05_rows, mhd_slr_rows, out_dir):
    series = [
        ('hydro',   hydro_rows),
        ('mhd-a05', mhd_a05_rows),
        ('mhd-slr', mhd_slr_rows),
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    all_gpu_counts = set()

    for key, rows in series:
        weak_pairs, by_n_gpus, target_ppg = get_weak_configs(rows)
        if len(weak_pairs) < 2:
            print('WARNING: Not enough weak-scaling configs for {}'.format(key),
                  file=sys.stderr)
            continue
        gpu_counts = [p[1] for p in weak_pairs]
        all_gpu_counts |= set(gpu_counts)
        t_per_iter = {p: iter_total(by_n_gpus[p]) for p in weak_pairs}
        t_base = t_per_iter[weak_pairs[0]]
        effs = [t_base / t_per_iter[p] * 100 for p in weak_pairs]

        ax.plot(gpu_counts, effs, marker=MARKERS[key], color=COLORS[key],
                linewidth=2, markersize=7, label=LABELS[key])

        for i, p in enumerate(weak_pairs):
            if(key == 'hydro'):
                prev_y = effs[i - 1] if i > 0 else effs[i]
                next_y = effs[i + 1] if i < len(effs) - 1 else effs[i]
                above = effs[i] >= (prev_y + next_y) / 2
                va, dy = ('bottom', 10) if above else ('top', -10)
                if i == 0:
                    ha, dx = 'left', 0
                elif i == len(weak_pairs) - 1:
                    ha, dx = 'right', 0
                elif i == 2 or i == 3:
                    ha, dx = 'center', 0
                    va, dy = 'top', -18
                else:
                    ha, dx = 'center', 0
                ax.annotate(r'$N={}^3$'.format(p[0]),
                            (gpu_counts[i], effs[i]),
                            textcoords='offset points', xytext=(dx, dy),
                            ha=ha, va=va, fontsize=8)

    ax.axhline(100, color=COLORS['ideal'], linewidth=1, linestyle='--',
               label=LABELS['ideal'])
    ax.set_xlabel('Number of GPUs')
    ax.set_ylabel('Weak scaling efficiency (%)')
    ax.legend()
    ax.set_xscale('log', base=2)
    # ax.set_yscale('log')
    ticks = sorted(all_gpu_counts)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    # ax.grid(alpha=0.3)
    ax.set_ylim(0, 160)

    path = os.path.join(out_dir, 'thesis_weak_scaling.pdf')
    fig.savefig(path, bbox_inches='tight')
    print('Saved: {}'.format(path))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Kernel comparison (grouped horizontal bars)
# ---------------------------------------------------------------------------
def plot_kernel_comparison(hydro_rows, mhd_a05_rows, mhd_slr_rows, out_dir,
                           n_compare=None, ntasks_compare=None):
    series_order = ['hydro', 'mhd-a05', 'mhd-slr']
    series_rows = {
        'hydro':   hydro_rows,
        'mhd-a05': mhd_a05_rows,
        'mhd-slr': mhd_slr_rows,
    }

    # Pick the comparison point: largest N at 4 GPUs if not specified
    if n_compare is None or ntasks_compare is None:
        all_rows = hydro_rows + mhd_a05_rows + mhd_slr_rows
        by_ntasks = group_by(all_rows, lambda r: int(r['ntasks']))
        # Prefer 4 GPUs; fall back to smallest available
        ntasks_compare = 4 if 4 in by_ntasks else min(by_ntasks.keys())
        subset = by_ntasks[ntasks_compare]
        ns = sorted(set(int(r['n']) for r in subset))
        # Pick the largest N that all three series share
        for n_cand in reversed(ns):
            if all(any(int(r['n']) == n_cand for r in series_rows[s])
                   for s in series_order):
                n_compare = n_cand
                break
        if n_compare is None:
            n_compare = ns[-1] if ns else 250

    km = {}
    for key in series_order:
        subset = [r for r in series_rows[key]
                  if int(r['n']) == n_compare and int(r['ntasks']) == ntasks_compare]
        km[key] = kernel_medians(subset) if subset else {}

    all_kernels = set()
    for k in series_order:
        all_kernels |= set(km[k].keys())
    all_kernels -= KERNEL_EXCLUDE

    # Sort by MHD-SLR time (slowest first)
    all_kernels = sorted(all_kernels,
                         key=lambda k: max(km[s].get(k, 0) for s in series_order),
                         reverse=True)

    if not all_kernels:
        print('WARNING: No kernels to compare', file=sys.stderr)
        return

    n_series = len(series_order)
    height = 0.8 / n_series
    fig, ax = plt.subplots(figsize=(9, max(4, len(all_kernels) * 0.55)))

    for i, key in enumerate(series_order):
        vals = [km[key].get(k, 0) for k in all_kernels]
        y = np.arange(len(all_kernels)) + (i - 1) * height
        ax.barh(y, vals, height * 0.9, label=LABELS[key], color=COLORS[key])

    display = [KERNEL_LABELS.get(k, k) for k in all_kernels]
    ax.set_yticks(np.arange(len(all_kernels)))
    ax.set_yticklabels(display)
    ax.invert_yaxis()
    ax.set_xlabel('Median time per iteration (s)')
    ax.legend(loc='lower right')
    # ax.grid(axis='x', alpha=0.3)

    # fig.suptitle(r'Per-kernel comparison (N={}^3, {} GPUs, {:.1f}M particles)'.format(
        # n_compare, ntasks_compare, n_compare**3 / 1e6), fontsize=14)
    fig.tight_layout()
    path = os.path.join(out_dir, 'thesis_kernel_comparison.pdf')
    fig.savefig(path, bbox_inches='tight')
    print('Saved: {}'.format(path))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Thesis-ready benchmark figures (weak/strong scaling + kernel comparison).',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--a05', required=True,
                        help='Run name for alphaB=0.5 benchmark (bench/runs/<name>/)')
    parser.add_argument('--slr', required=True,
                        help='Run name for SLR benchmark (bench/runs/<name>/)')
    parser.add_argument('--clean', action='store_true',
                        help='Apply thesis-ready style (Times New Roman, larger fonts)')
    parser.add_argument('--out-dir', default=None,
                        help='Output directory (default: bench/runs/<a05>/plots)')
    parser.add_argument('--n', type=int, default=None,
                        help='N value for kernel comparison (default: auto)')
    parser.add_argument('--ntasks', type=int, default=None,
                        help='GPU count for kernel comparison (default: 4)')
    args = parser.parse_args()

    if args.clean:
        apply_clean_style()

    a05_dir = os.path.join('bench', 'runs', args.a05)
    slr_dir = os.path.join('bench', 'runs', args.slr)
    a05_csv = os.path.join(a05_dir, 'results.csv')
    slr_csv = os.path.join(slr_dir, 'results.csv')

    for p in (a05_csv, slr_csv):
        if not os.path.exists(p):
            print('ERROR: {} not found. Run parse_bench.py first.'.format(p),
                  file=sys.stderr)
            sys.exit(1)

    out_dir = args.out_dir or os.path.join(a05_dir, 'plots')
    os.makedirs(out_dir, exist_ok=True)

    a05_rows = filter_rows(load_csv(a05_csv))
    slr_rows = filter_rows(load_csv(slr_csv))

    hydro_a05, mhd_a05 = split_hydro_mhd(a05_rows)
    hydro_slr, mhd_slr = split_hydro_mhd(slr_rows)

    # Use a05 hydro as baseline (identical code, just different run)
    hydro = hydro_a05

    print('Loaded {} a05 rows ({} hydro, {} MHD)'.format(
        len(a05_rows), len(hydro_a05), len(mhd_a05)))
    print('Loaded {} SLR rows ({} hydro, {} MHD)'.format(
        len(slr_rows), len(hydro_slr), len(mhd_slr)))
    print()

    plot_strong_scaling(hydro, mhd_a05, mhd_slr, out_dir)
    plot_weak_scaling(hydro, mhd_a05, mhd_slr, out_dir)
    plot_kernel_comparison(hydro, mhd_a05, mhd_slr, out_dir,
                           n_compare=args.n, ntasks_compare=args.ntasks)

    print('\nAll thesis figures saved to {}'.format(out_dir))


if __name__ == '__main__':
    main()
