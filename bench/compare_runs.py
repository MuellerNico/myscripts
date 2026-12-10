#!/usr/bin/env python3
"""Compare 2-4 benchmark runs side by side.

Produces:
  1. Per-kernel comparison — horizontal grouped bars at a shared config (n, ntasks)
  2. Speedup table — per-kernel speedup of each run relative to the first
  3. Strong scaling overlay — if multiple runs share the same n at >=2 GPU counts
  4. Iteration total overlay — total iteration time per run at each config

Usage:
    python3 scripts/compare_runs.py baseline opt-v1 opt-v2
    python3 scripts/compare_runs.py baseline opt-v3 --n 250 --ntasks 4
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

SERIES_COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
SERIES_COLORS_DARK = ['#3987e5', '#d95926', '#199e70', '#c98500']

TEXT_PRIMARY = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
TEXT_MUTED = '#8a8985'
SURFACE = '#fcfcfb'
GRID_COLOR = '#e5e5e3'


def load_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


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


def iter_total(rows):
    by_iter = defaultdict(float)
    for r in rows:
        by_iter[(r['job_id'], int(r['iteration']))] += float(r['time_s'])
    return median(list(by_iter.values()))


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def load_runs(run_names):
    runs = {}
    for name in run_names:
        csv_path = os.path.join('bench', 'runs', name, 'results.csv')
        if not os.path.exists(csv_path):
            print(f'WARNING: {csv_path} not found, skipping {name}', file=sys.stderr)
            continue
        rows = load_csv(csv_path)
        rows = [r for r in rows if r['category'] != 'io'
                and r['n'] != '?' and r['ntasks'] != '?']
        if rows:
            runs[name] = rows
    return runs


def find_common_configs(runs):
    config_sets = []
    for name, rows in runs.items():
        configs = set()
        for r in rows:
            configs.add((int(r['n']), int(r['ntasks']), r['prop']))
        config_sets.append(configs)
    return sorted(set.intersection(*config_sets)) if config_sets else []


def plot_kernel_comparison(runs, n, ntasks, prop, out_dir):
    run_names = list(runs.keys())
    n_runs = len(run_names)

    km_per_run = {}
    for name, rows in runs.items():
        subset = [r for r in rows
                  if int(r['n']) == n and int(r['ntasks']) == ntasks and r['prop'] == prop]
        if subset:
            km_per_run[name] = kernel_medians(subset)

    if len(km_per_run) < 2:
        return

    all_kernels = set()
    for km in km_per_run.values():
        all_kernels |= km.keys()

    first_run = list(km_per_run.keys())[0]
    kernels = sorted(all_kernels,
                     key=lambda k: km_per_run[first_run].get(k, 0),
                     reverse=True)
    kernels = [k for k in kernels if k not in ('FileOutput',)]

    fig, ax = plt.subplots(figsize=(10, max(4, len(kernels) * 0.5)))
    fig.patch.set_facecolor(SURFACE)
    style_ax(ax)

    total_height = 0.75
    bar_h = total_height / n_runs
    gap = 0.02
    bar_h_net = bar_h - gap
    y = np.arange(len(kernels))

    for i, name in enumerate(km_per_run):
        km = km_per_run[name]
        vals = [km.get(k, 0) for k in kernels]
        offset = -total_height / 2 + bar_h * i + bar_h / 2
        bars = ax.barh(y + offset, vals, bar_h_net,
                       color=SERIES_COLORS[i % len(SERIES_COLORS)],
                       label=name, zorder=2)
        for bar in bars:
            bar.set_y(bar.get_y())
            x_end = bar.get_width()
            if x_end > 0:
                bar.set_clip_on(False)

    ax.set_yticks(y)
    ax.set_yticklabels(kernels, fontsize=9, color=TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel('Median time (s)', fontsize=10, color=TEXT_SECONDARY)
    ax.grid(axis='x', alpha=0.4, color=GRID_COLOR, linewidth=1, zorder=0)

    prop_label = 'MHD' if 'magneto' in prop else 'Hydro'
    ax.set_title(f'Kernel comparison — {prop_label}, n={n} ({n**3/1e6:.1f}M), {ntasks} GPUs',
                 fontsize=12, color=TEXT_PRIMARY, pad=12)
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)

    tag = f'{prop.replace("-","_")}_n{n}_t{ntasks}'
    path = os.path.join(out_dir, f'compare_kernels_{tag}.pdf')
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    print(f'Saved: {path}')
    plt.close(fig)


def plot_speedup(runs, n, ntasks, prop, out_dir):
    run_names = list(runs.keys())

    km_per_run = {}
    for name, rows in runs.items():
        subset = [r for r in rows
                  if int(r['n']) == n and int(r['ntasks']) == ntasks and r['prop'] == prop]
        if subset:
            km_per_run[name] = kernel_medians(subset)

    if len(km_per_run) < 2:
        return

    base_name = list(km_per_run.keys())[0]
    base_km = km_per_run[base_name]

    all_kernels = set()
    for km in km_per_run.values():
        all_kernels |= km.keys()
    kernels = sorted(all_kernels,
                     key=lambda k: base_km.get(k, 0),
                     reverse=True)
    kernels = [k for k in kernels if k not in ('FileOutput',) and base_km.get(k, 0) > 0.001
                and k not in ('Timestep', 'UpdateQuantities', 'EquationOfState')]

    compare_names = [n for n in km_per_run if n != base_name]
    n_compare = len(compare_names)

    fig, ax = plt.subplots(figsize=(10, max(4, len(kernels) * 0.45)))
    fig.patch.set_facecolor(SURFACE)
    style_ax(ax)

    total_height = 0.7
    bar_h = total_height / n_compare
    gap = 0.02
    bar_h_net = bar_h - gap
    y = np.arange(len(kernels))

    for i, name in enumerate(compare_names):
        km = km_per_run[name]
        speedups = []
        for k in kernels:
            bt = base_km.get(k, 0)
            ct = km.get(k, 0)
            if bt > 0 and ct > 0:
                speedups.append(bt / ct)
            else:
                speedups.append(1.0)

        offset = -total_height / 2 + bar_h * i + bar_h / 2
        color = SERIES_COLORS[(i + 1) % len(SERIES_COLORS)]
        bars = ax.barh(y + offset, speedups, bar_h_net, color=color,
                       label=f'{name} vs {base_name}', zorder=2)

        for j, (bar, sp) in enumerate(zip(bars, speedups)):
            if sp != 1.0:
                label = f'{sp:.2f}x'
                ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                        label, va='center', fontsize=7.5, color=TEXT_SECONDARY)

    ax.axvline(1.0, color=TEXT_MUTED, linewidth=1, linestyle='-', zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(kernels, fontsize=9, color=TEXT_PRIMARY)
    ax.invert_yaxis()
    ax.set_xlabel(f'Speedup (relative to {base_name})', fontsize=10, color=TEXT_SECONDARY)
    ax.grid(axis='x', alpha=0.4, color=GRID_COLOR, linewidth=1, zorder=0)

    prop_label = 'MHD' if 'magneto' in prop else 'Hydro'
    ax.set_title(f'Speedup — {prop_label}, n={n}, {ntasks} GPUs',
                 fontsize=12, color=TEXT_PRIMARY, pad=12)
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)

    tag = f'{prop.replace("-","_")}_n{n}_t{ntasks}'
    path = os.path.join(out_dir, f'compare_speedup_{tag}.pdf')
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    print(f'Saved: {path}')
    plt.close(fig)


def plot_total_comparison(runs, out_dir):
    run_names = list(runs.keys())
    common = find_common_configs(runs)
    mhd_configs = [(n, nt, p) for n, nt, p in common if 'magneto' in p]

    if not mhd_configs:
        return

    config_labels = [f'n={n}\n{nt}GPU' for n, nt, p in mhd_configs]
    n_runs = len(run_names)

    fig, ax = plt.subplots(figsize=(max(6, len(mhd_configs) * 1.5), 5))
    fig.patch.set_facecolor(SURFACE)
    style_ax(ax)

    x = np.arange(len(mhd_configs))
    total_width = 0.7
    bar_w = total_width / n_runs
    gap = 0.01
    bar_w_net = bar_w - gap

    for i, name in enumerate(run_names):
        rows = runs[name]
        vals = []
        for n, nt, p in mhd_configs:
            subset = [r for r in rows
                      if int(r['n']) == n and int(r['ntasks']) == nt and r['prop'] == p]
            vals.append(iter_total(subset) if subset else 0)
        offset = -total_width / 2 + bar_w * i + bar_w / 2
        ax.bar(x + offset, vals, bar_w_net,
               color=SERIES_COLORS[i % len(SERIES_COLORS)],
               label=name, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(config_labels, fontsize=9, color=TEXT_PRIMARY)
    ax.set_ylabel('Median iteration time (s)', fontsize=10, color=TEXT_SECONDARY)
    ax.set_title('Total iteration time — MHD configs', fontsize=12, color=TEXT_PRIMARY, pad=12)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(axis='y', alpha=0.4, color=GRID_COLOR, linewidth=1, zorder=0)

    path = os.path.join(out_dir, 'compare_total.pdf')
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    print(f'Saved: {path}')
    plt.close(fig)


def plot_strong_scaling_comparison(runs, out_dir):
    run_names = list(runs.keys())

    best_n_per_run = {}
    for name, rows in runs.items():
        mhd = [r for r in rows if 'magneto' in r['prop']]
        by_n = defaultdict(set)
        for r in mhd:
            by_n[int(r['n'])].add(int(r['ntasks']))
        if by_n:
            best_n = max(by_n, key=lambda n: len(by_n[n]))
            if len(by_n[best_n]) >= 3:
                best_n_per_run[name] = best_n

    if len(best_n_per_run) < 2:
        return

    shared_n = None
    for n_val in set(best_n_per_run.values()):
        count = sum(1 for v in best_n_per_run.values() if v == n_val)
        if count >= 2:
            shared_n = n_val
            break
    if shared_n is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        style_ax(ax)

    all_gpu_counts = set()
    for i, (name, rows) in enumerate(runs.items()):
        if best_n_per_run.get(name) != shared_n:
            continue
        mhd = [r for r in rows if 'magneto' in r['prop'] and int(r['n']) == shared_n]
        by_gpus = defaultdict(list)
        for r in mhd:
            by_gpus[int(r['ntasks'])].append(r)
        gpu_counts = sorted(by_gpus.keys())
        all_gpu_counts |= set(gpu_counts)
        t_per_iter = {g: iter_total(by_gpus[g]) for g in gpu_counts}
        t_base = t_per_iter[gpu_counts[0]]
        speedups = [t_base / t_per_iter[g] for g in gpu_counts]
        effs = [sp / (g / gpu_counts[0]) * 100 for sp, g in zip(speedups, gpu_counts)]

        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax1.plot(gpu_counts, speedups, 'o-', color=color, linewidth=2,
                 markersize=7, label=name, zorder=3)
        ax2.plot(gpu_counts, effs, 's-', color=color, linewidth=2,
                 markersize=7, label=name, zorder=3)

    all_gpus = sorted(all_gpu_counts)
    ax1.plot(all_gpus, [g / all_gpus[0] for g in all_gpus], '--',
             color=TEXT_MUTED, linewidth=1, label='Ideal', zorder=1)
    ax1.set_xlabel('GPUs', fontsize=10, color=TEXT_SECONDARY)
    ax1.set_ylabel('Speedup', fontsize=10, color=TEXT_SECONDARY)
    ax1.set_title('Strong scaling — Speedup', fontsize=11, color=TEXT_PRIMARY)
    ax1.legend(fontsize=8, framealpha=0.9)
    ax1.grid(alpha=0.4, color=GRID_COLOR, linewidth=1, zorder=0)
    ax1.set_xticks(all_gpus)

    ax2.axhline(100, color=TEXT_MUTED, linewidth=1, linestyle='--', zorder=1)
    ax2.set_xlabel('GPUs', fontsize=10, color=TEXT_SECONDARY)
    ax2.set_ylabel('Efficiency (%)', fontsize=10, color=TEXT_SECONDARY)
    ax2.set_title('Strong scaling — Efficiency', fontsize=11, color=TEXT_PRIMARY)
    ax2.legend(fontsize=8, framealpha=0.9)
    ax2.grid(alpha=0.4, color=GRID_COLOR, linewidth=1, zorder=0)
    ax2.set_xticks(all_gpus)
    ax2.set_ylim(0, 110)

    fig.suptitle(f'Strong scaling comparison (n={shared_n}, {shared_n**3/1e6:.1f}M particles)',
                 fontsize=13, color=TEXT_PRIMARY)
    fig.tight_layout()
    path = os.path.join(out_dir, 'compare_strong_scaling.pdf')
    fig.savefig(path, bbox_inches='tight', facecolor=SURFACE)
    print(f'Saved: {path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='Run names (under bench/runs/)')
    parser.add_argument('--n', type=int, default=None,
                        help='Filter to this cube side length')
    parser.add_argument('--ntasks', type=int, default=None,
                        help='Filter to this GPU count')
    parser.add_argument('--out-dir', default=None,
                        help='Output directory (default: bench/compare/)')
    args = parser.parse_args()

    if len(args.runs) < 2:
        print('Need at least 2 run names to compare.', file=sys.stderr)
        sys.exit(1)

    runs = load_runs(args.runs)
    if len(runs) < 2:
        print('Need at least 2 valid runs with results.csv.', file=sys.stderr)
        sys.exit(1)

    out_dir = args.out_dir or 'bench/compare'
    os.makedirs(out_dir, exist_ok=True)

    common = find_common_configs(runs)
    if args.n:
        common = [c for c in common if c[0] == args.n]
    if args.ntasks:
        common = [c for c in common if c[1] == args.ntasks]

    print(f'Runs: {", ".join(runs.keys())}')
    print(f'Common configs: {len(common)}')
    for n, nt, p in common:
        label = 'MHD' if 'magneto' in p else 'Hydro'
        print(f'  {label} n={n} {nt}GPU')
    print()

    for n, nt, prop in common:
        plot_kernel_comparison(runs, n, nt, prop, out_dir)
        plot_speedup(runs, n, nt, prop, out_dir)

    plot_total_comparison(runs, out_dir)
    plot_strong_scaling_comparison(runs, out_dir)


if __name__ == '__main__':
    main()
