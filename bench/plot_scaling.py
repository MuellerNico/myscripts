#!/usr/bin/env python3
"""Generate benchmark plots from bench/results.csv.

Produces:
  1. MHD overhead breakdown  — stacked bars: hydro-shared vs MHD-specific time
  2. Per-kernel comparison    — side-by-side bars for hydro vs MHD at each N
  3. Strong scaling           — speedup vs GPU count with ideal line
  4. Weak scaling             — efficiency vs GPU count
  5. Timestep comparison      — MHD vs hydro timestep sizes (from meta CSV)
  6. Halo fraction            — communication overhead fraction vs GPU count

All plots are saved to bench/plots/.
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


def load_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def load_meta(path):
    if not os.path.exists(path):
        return []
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


def group_by(rows, key_fn):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    return groups


def iter_total(rows):
    """Compute median total time per iteration for a set of rows sharing a config."""
    by_iter = defaultdict(float)
    for r in rows:
        by_iter[(r['job_id'], int(r['iteration']))] += float(r['time_s'])
    return median(list(by_iter.values()))


def kernel_medians(rows):
    """Compute median time per kernel across iterations, aggregating over repeat runs."""
    by_kernel = defaultdict(list)
    by_job_iter = defaultdict(lambda: defaultdict(float))
    for r in rows:
        key = (r['job_id'], int(r['iteration']))
        by_job_iter[key][r['kernel']] += float(r['time_s'])

    for key, kernels in by_job_iter.items():
        for k, t in kernels.items():
            by_kernel[k].append(t)

    return {k: median(ts) for k, ts in by_kernel.items()}


def category_medians(rows):
    """Compute median time per category across iterations."""
    by_job_iter = defaultdict(lambda: defaultdict(float))
    for r in rows:
        key = (r['job_id'], int(r['iteration']))
        by_job_iter[key][r['category']] += float(r['time_s'])

    by_cat = defaultdict(list)
    for key, cats in by_job_iter.items():
        for c, t in cats.items():
            by_cat[c].append(t)

    return {c: median(ts) for c, ts in by_cat.items()}


def _best_per_gpu(pairs, ppg, target_ppg):
    """When multiple (n, ntasks) share a GPU count, keep the closest to target."""
    by_gpu = defaultdict(list)
    for p in pairs:
        by_gpu[p[1]].append(p)
    result = []
    for g in sorted(by_gpu):
        best = min(by_gpu[g], key=lambda p: abs(ppg[p] - target_ppg))
        result.append(best)
    return result


CATEGORY_COLORS = {
    'hydro': '#4C72B0',
    'mhd': '#DD8452',
    'halo': '#55A868',
    'domain': '#C44E52',
    'io': '#8172B3',
    'other': '#937860',
}

CATEGORY_LABELS = {
    'hydro': 'Shared hydro kernels',
    'mhd': 'MHD-specific kernels',
    'halo': 'Halo exchange (MPI)',
    'domain': 'Domain sync',
    'io': 'File I/O',
    'other': 'Other',
}


def plot_overhead(rows, out_dir):
    """Plot 1: Stacked bar chart — MHD overhead by category at each N."""
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    hydro_rows = [r for r in rows if 'magneto' not in r['prop']]

    mhd_by_n = group_by(mhd_rows, lambda r: int(r['n']))
    hydro_by_n = group_by(hydro_rows, lambda r: int(r['n']))
    ns = sorted(set(mhd_by_n.keys()) & set(hydro_by_n.keys()))

    if not ns:
        print('WARNING: No matching N values for hydro vs MHD comparison', file=sys.stderr)
        return

    categories = ['hydro', 'mhd', 'halo', 'domain']
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ns))
    width = 0.35

    for side, (label, by_n, offset) in enumerate([
        ('Hydro (ve)', hydro_by_n, -width / 2),
        ('MHD (magneto-ve)', mhd_by_n, width / 2),
    ]):
        bottoms = np.zeros(len(ns))
        for cat in categories:
            vals = []
            for n in ns:
                cm = category_medians(by_n.get(n, []))
                vals.append(cm.get(cat, 0.0))
            vals = np.array(vals)
            ax.bar(x + offset, vals, width, bottom=bottoms,
                   color=CATEGORY_COLORS[cat], label=f'{CATEGORY_LABELS[cat]}' if side == 1 else '',
                   edgecolor='white', linewidth=0.5)
            bottoms += vals

        for i, n in enumerate(ns):
            ax.text(x[i] + offset, bottoms[i] + 0.002, f'{bottoms[i]:.3f}s',
                    ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    particles = [f'{n}' for n in ns]
    ax.set_xticklabels([f'n={n}\n({int(n)**3 / 1e6:.1f}M)' for n in ns])
    ax.set_ylabel('Median time per iteration (s)')
    ax.set_title('Per-iteration cost: Hydro vs MHD')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    path = os.path.join(out_dir, 'overhead_breakdown.pdf')
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def plot_kernel_comparison(rows, out_dir):
    """Plot 2: Per-kernel time comparison at each N, at a single fixed GPU count.

    Each N can appear at multiple ntasks (strong-scaling sweep); mixing those
    into one median silently blends runtimes from different GPU counts. Pick
    one ntasks per N instead (prefer 4, else the smallest shared) and filter
    both series down to it before taking medians.
    """
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    hydro_rows = [r for r in rows if 'magneto' not in r['prop']]

    mhd_by_n = group_by(mhd_rows, lambda r: int(r['n']))
    hydro_by_n = group_by(hydro_rows, lambda r: int(r['n']))
    ns = sorted(set(mhd_by_n.keys()) & set(hydro_by_n.keys()))

    if not ns:
        return

    for n in ns:
        hydro_ntasks = set(int(r['ntasks']) for r in hydro_by_n[n])
        mhd_ntasks = set(int(r['ntasks']) for r in mhd_by_n[n])
        shared_ntasks = hydro_ntasks & mhd_ntasks
        if not shared_ntasks:
            print(f'WARNING: no shared ntasks for n={n}, skipping', file=sys.stderr)
            continue
        ntasks = 4 if 4 in shared_ntasks else min(shared_ntasks)

        hydro_subset = [r for r in hydro_by_n[n] if int(r['ntasks']) == ntasks]
        mhd_subset = [r for r in mhd_by_n[n] if int(r['ntasks']) == ntasks]

        km_hydro = kernel_medians(hydro_subset)
        km_mhd = kernel_medians(mhd_subset)
        all_kernels = sorted(set(km_hydro.keys()) | set(km_mhd.keys()),
                             key=lambda k: max(km_hydro.get(k, 0), km_mhd.get(k, 0)),
                             reverse=True)
        all_kernels = [k for k in all_kernels if k not in ('FileOutput',)]

        fig, ax = plt.subplots(figsize=(10, max(4, len(all_kernels) * 0.4)))
        y = np.arange(len(all_kernels))
        height = 0.35

        hydro_vals = [km_hydro.get(k, 0) for k in all_kernels]
        mhd_vals = [km_mhd.get(k, 0) for k in all_kernels]

        ax.barh(y - height / 2, hydro_vals, height, label='Hydro (ve)', color='#4C72B0')
        ax.barh(y + height / 2, mhd_vals, height, label='MHD (magneto-ve)', color='#DD8452')

        ax.set_yticks(y)
        ax.set_yticklabels(all_kernels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel('Median time (s)')
        ax.set_title(f'Per-kernel comparison — n={n} ({n**3 / 1e6:.1f}M particles), '
                     f'{ntasks} GPUs')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(axis='x', alpha=0.3)

        path = os.path.join(out_dir, f'kernel_comparison_n{n}_g{ntasks}.pdf')
        fig.savefig(path, bbox_inches='tight')
        print(f'Saved: {path}')
        plt.close(fig)


def plot_strong_scaling(rows, out_dir):
    """Plot 3: Strong scaling — speedup vs GPU count.

    Picks the N value that appears with the most distinct GPU counts.
    """
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]

    by_n = group_by(mhd_rows, lambda r: int(r['n']))
    best_n = max(by_n.keys(),
                 key=lambda n: len(set(int(r['ntasks']) for r in by_n[n])))
    mhd_rows = by_n[best_n]

    by_gpus = group_by(mhd_rows, lambda r: int(r['ntasks']))

    if len(by_gpus) < 2:
        print('WARNING: Need at least 2 GPU counts for strong scaling plot', file=sys.stderr)
        return

    gpu_counts = sorted(by_gpus.keys())
    t_per_iter = {g: iter_total(by_gpus[g]) for g in gpu_counts}
    t_base = t_per_iter[gpu_counts[0]]
    speedups = {g: t_base / t_per_iter[g] for g in gpu_counts}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(gpu_counts, [speedups[g] for g in gpu_counts], 'o-', color='#4C72B0',
             linewidth=2, markersize=8, label='Measured')
    ax1.plot(gpu_counts, [g / gpu_counts[0] for g in gpu_counts], '--', color='gray',
             linewidth=1, label='Ideal')
    ax1.set_xlabel('Number of GPUs')
    ax1.set_ylabel(f'Speedup (relative to {gpu_counts[0]} GPU)')
    ax1.set_title('Strong scaling — Speedup')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xticks(gpu_counts)

    efficiencies = {g: speedups[g] / (g / gpu_counts[0]) * 100 for g in gpu_counts}
    ax2.plot(gpu_counts, [efficiencies[g] for g in gpu_counts], 's-', color='#DD8452',
             linewidth=2, markersize=8)
    ax2.axhline(100, color='gray', linewidth=1, linestyle='--')
    ax2.set_xlabel('Number of GPUs')
    ax2.set_ylabel('Parallel efficiency (%)')
    ax2.set_title('Strong scaling — Efficiency')
    ax2.grid(alpha=0.3)
    ax2.set_xticks(gpu_counts)
    ax2.set_ylim(0, 110)

    fig.suptitle(f'Strong scaling (sedov-magneto, n={best_n}, {best_n**3/1e6:.1f}M particles)', fontsize=13)
    fig.tight_layout()
    path = os.path.join(out_dir, 'strong_scaling.pdf')
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def plot_weak_scaling(rows, out_dir):
    """Plot 4: Weak scaling — efficiency vs GPU count.

    Identifies weak-scaling configs as (n, ntasks) pairs where both n and ntasks
    vary, keeping particles/GPU roughly constant. Heuristic: configs where N^3/ntasks
    is within 30% of each other.
    """
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    by_n_gpus = group_by(mhd_rows, lambda r: (int(r['n']), int(r['ntasks'])))
    all_pairs = sorted(by_n_gpus.keys(), key=lambda x: x[1])

    if len(all_pairs) < 2:
        print('WARNING: Need at least 2 configs for weak scaling plot', file=sys.stderr)
        return

    ppg = {p: p[0]**3 / p[1] for p in all_pairs}
    target_ppg = median(list(ppg.values()))
    weak_pairs = [p for p in all_pairs if abs(ppg[p] - target_ppg) / target_ppg < 0.35]
    weak_pairs = _best_per_gpu(weak_pairs, ppg, target_ppg)

    if len(weak_pairs) < 2:
        print('WARNING: Could not identify weak-scaling configs (need varying N with ~constant particles/GPU)',
              file=sys.stderr)
        return

    gpu_counts = [p[1] for p in weak_pairs]
    ns = [p[0] for p in weak_pairs]
    t_per_iter = {p: iter_total(by_n_gpus[p]) for p in weak_pairs}

    t_base = t_per_iter[weak_pairs[0]]
    efficiencies = {p: t_base / t_per_iter[p] * 100 for p in weak_pairs}

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(gpu_counts, [efficiencies[p] for p in weak_pairs], 'o-', color='#55A868',
            linewidth=2, markersize=8)
    ax.axhline(100, color='gray', linewidth=1, linestyle='--', label='Ideal (100%)')

    for i, p in enumerate(weak_pairs):
        ax.annotate('n={}'.format(ns[i]), (gpu_counts[i], efficiencies[p]),
                    textcoords='offset points', xytext=(10, 5), fontsize=8)

    ax.set_xlabel('Number of GPUs')
    ax.set_ylabel('Weak scaling efficiency (%)')
    ax.set_title('Weak scaling (sedov-magneto, ~constant particles/GPU)')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xticks(gpu_counts)
    ax.set_ylim(0, 150)

    path = os.path.join(out_dir, 'weak_scaling.pdf')
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


KERNEL_MARKERS = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h', 'X', 'P']
KERNEL_COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3',
                 '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD',
                 '#4C72B0', '#DD8452']


def plot_strong_scaling_kernels(rows, out_dir):
    """Per-kernel strong scaling (Cavelan-style log-log plot)."""
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    by_n = group_by(mhd_rows, lambda r: int(r['n']))
    best_n = max(by_n.keys(),
                 key=lambda n: len(set(int(r['ntasks']) for r in by_n[n])))
    mhd_rows = by_n[best_n]

    by_gpus = group_by(mhd_rows, lambda r: int(r['ntasks']))
    gpu_counts = sorted(by_gpus.keys())
    if len(gpu_counts) < 2:
        return

    all_kernels = set()
    km_by_gpu = {}
    for g in gpu_counts:
        km = kernel_medians(by_gpus[g])
        km_by_gpu[g] = km
        all_kernels |= km.keys()

    kernels = sorted(all_kernels,
                     key=lambda k: max(km_by_gpu[g].get(k, 0) for g in gpu_counts),
                     reverse=True)
    kernels = [k for k in kernels if k not in ('FileOutput',)]

    fig, ax = plt.subplots(figsize=(10, 7))

    for i, k in enumerate(kernels):
        vals = [km_by_gpu[g].get(k, None) for g in gpu_counts]
        xs = [g for g, v in zip(gpu_counts, vals) if v is not None and v > 0]
        ys = [v for v in vals if v is not None and v > 0]
        if len(xs) < 2:
            continue
        ax.plot(xs, ys, marker=KERNEL_MARKERS[i % len(KERNEL_MARKERS)],
                color=KERNEL_COLORS[i % len(KERNEL_COLORS)],
                linewidth=1.5, markersize=6, label=k)

    t_base = sum(km_by_gpu[gpu_counts[0]].values())
    ideal = [t_base * gpu_counts[0] / g for g in gpu_counts]
    ax.plot(gpu_counts, ideal, '--', color='gray', linewidth=1, label='Ideal')

    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xticks(gpu_counts)
    ax.set_xticklabels([str(g) for g in gpu_counts])
    ax.set_xlabel('Number of GPUs')
    ax.set_ylabel('Median time per iteration (s)')
    ax.set_title('Strong scaling per kernel (n={}, {:.1f}M particles)'.format(
        best_n, best_n**3 / 1e6))
    ax.legend(loc='upper right', fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, which='both')

    path = os.path.join(out_dir, 'strong_scaling_kernels.pdf')
    fig.savefig(path, bbox_inches='tight')
    print('Saved: {}'.format(path))
    plt.close(fig)


def plot_weak_scaling_kernels(rows, out_dir):
    """Per-kernel weak scaling efficiency (Cavelan-style)."""
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    by_n_gpus = group_by(mhd_rows, lambda r: (int(r['n']), int(r['ntasks'])))
    all_pairs = sorted(by_n_gpus.keys(), key=lambda x: x[1])

    if len(all_pairs) < 2:
        return

    ppg = {p: p[0]**3 / p[1] for p in all_pairs}
    target_ppg = median(list(ppg.values()))
    weak_pairs = [p for p in all_pairs
                  if abs(ppg[p] - target_ppg) / target_ppg < 0.35]
    weak_pairs = _best_per_gpu(weak_pairs, ppg, target_ppg)

    if len(weak_pairs) < 2:
        return

    gpu_counts = [p[1] for p in weak_pairs]

    km_by_pair = {}
    all_kernels = set()
    for p in weak_pairs:
        km = kernel_medians(by_n_gpus[p])
        km_by_pair[p] = km
        all_kernels |= km.keys()

    kernels = sorted(all_kernels,
                     key=lambda k: km_by_pair[weak_pairs[0]].get(k, 0),
                     reverse=True)
    kernels = [k for k in kernels if k not in ('FileOutput',)]
    base_km = km_by_pair[weak_pairs[0]]

    fig, ax = plt.subplots(figsize=(10, 7))

    for i, k in enumerate(kernels):
        t_base = base_km.get(k, None)
        if t_base is None or t_base <= 0:
            continue
        effs = []
        xs = []
        for p in weak_pairs:
            t = km_by_pair[p].get(k, None)
            if t is not None and t > 0:
                effs.append(t_base / t * 100)
                xs.append(p[1])
        if len(xs) < 2:
            continue
        ax.plot(xs, effs, marker=KERNEL_MARKERS[i % len(KERNEL_MARKERS)],
                color=KERNEL_COLORS[i % len(KERNEL_COLORS)],
                linewidth=1.5, markersize=6, label=k)

    ax.axhline(100, color='gray', linewidth=1, linestyle='--', label='Ideal (100%)')
    ax.set_xscale('log', base=2)
    ax.set_xticks(gpu_counts)
    ax.set_xticklabels([str(g) for g in gpu_counts])
    ax.set_xlabel('Number of GPUs')
    ax.set_ylabel('Weak scaling efficiency (%)')
    ax.set_title('Weak scaling per kernel (~{:.1f}M particles/GPU)'.format(
        target_ppg / 1e6))
    ax.legend(loc='lower left', fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_ylim(0, 130)

    path = os.path.join(out_dir, 'weak_scaling_kernels.pdf')
    fig.savefig(path, bbox_inches='tight')
    print('Saved: {}'.format(path))
    plt.close(fig)


def plot_halo_fraction(rows, out_dir):
    """Plot 5: Communication overhead (halo fraction) vs GPU count."""
    mhd_rows = [r for r in rows if 'magneto' in r['prop']]
    by_gpus = group_by(mhd_rows, lambda r: int(r['ntasks']))

    if len(by_gpus) < 2:
        return

    gpu_counts = sorted(by_gpus.keys())
    halo_fracs = []
    for g in gpu_counts:
        cm = category_medians(by_gpus[g])
        total = sum(cm.values())
        halo_fracs.append(cm.get('halo', 0) / total * 100 if total > 0 else 0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(range(len(gpu_counts)), halo_fracs, color='#55A868', edgecolor='white')
    ax.set_xticks(range(len(gpu_counts)))
    ax.set_xticklabels([str(g) for g in gpu_counts])
    ax.set_xlabel('Number of GPUs')
    ax.set_ylabel('Halo exchange fraction of iteration time (%)')
    ax.set_title('Communication overhead vs GPU count (MHD)')
    ax.grid(axis='y', alpha=0.3)

    path = os.path.join(out_dir, 'halo_fraction.pdf')
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def plot_timestep_comparison(meta_rows, out_dir):
    """Plot 6: Timestep size comparison between hydro and MHD."""
    hydro = [r for r in meta_rows if 'magneto' not in r.get('prop', '')]
    mhd = [r for r in meta_rows if 'magneto' in r.get('prop', '')]

    if not hydro or not mhd:
        print('WARNING: Need both hydro and MHD meta rows for timestep comparison', file=sys.stderr)
        return

    hydro_by_n = group_by(hydro, lambda r: r['n'])
    mhd_by_n = group_by(mhd, lambda r: r['n'])
    ns = sorted(set(hydro_by_n.keys()) & set(mhd_by_n.keys()))

    if not ns:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(ns))
    width = 0.35

    h_vals = [float(hydro_by_n[n][0].get('median_timestep', 0) or 0) for n in ns]
    m_vals = [float(mhd_by_n[n][0].get('median_timestep', 0) or 0) for n in ns]

    ax.bar(x - width / 2, h_vals, width, label='Hydro', color='#4C72B0')
    ax.bar(x + width / 2, m_vals, width, label='MHD', color='#DD8452')

    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in ns])
    ax.set_ylabel('Median timestep size')
    ax.set_title('CFL timestep: Hydro vs MHD')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.ticklabel_format(axis='y', style='scientific', scilimits=(-3, 3))

    path = os.path.join(out_dir, 'timestep_comparison.pdf')
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', default=None, help='Input CSV from parse_bench.py')
    parser.add_argument('--out-dir', default=None, help='Output directory for plots')
    parser.add_argument('--run', default=None,
                        help='Benchmark run name (reads from bench/runs/<name>/)')
    args = parser.parse_args()

    if args.run:
        run_dir = os.path.join('bench', 'runs', args.run)
        if args.csv is None:
            args.csv = os.path.join(run_dir, 'results.csv')
        if args.out_dir is None:
            args.out_dir = os.path.join(run_dir, 'plots')
    else:
        if args.csv is None:
            args.csv = 'bench/results.csv'
        if args.out_dir is None:
            args.out_dir = 'bench/plots'

    os.makedirs(args.out_dir, exist_ok=True)

    rows = load_csv(args.csv)
    if not rows:
        print('No data in CSV.', file=sys.stderr)
        sys.exit(1)

    rows = [r for r in rows if r['category'] != 'io']
    rows = [r for r in rows if r['n'] != '?' and r['ntasks'] != '?']

    if not rows:
        print('No rows with valid config metadata. Are the logs from bench/run_bench.sh?',
              file=sys.stderr)
        sys.exit(1)

    meta_path = args.csv.replace('.csv', '_meta.csv')
    meta_rows = load_meta(meta_path)

    print(f'Loaded {len(rows)} timing rows, {len(meta_rows)} meta rows')
    print(f'Configs: {len(set(r["tag"] for r in rows))} unique tags')
    print()

    for fn in [plot_overhead, plot_kernel_comparison, plot_strong_scaling,
                plot_strong_scaling_kernels, plot_weak_scaling,
                plot_weak_scaling_kernels, plot_halo_fraction]:
        try:
            fn(rows, args.out_dir)
        except Exception as e:
            print(f'WARNING: {fn.__name__} failed: {e}', file=sys.stderr)

    try:
        plot_timestep_comparison(meta_rows, args.out_dir)
    except Exception as e:
        print(f'WARNING: plot_timestep_comparison failed: {e}', file=sys.stderr)


if __name__ == '__main__':
    main()
