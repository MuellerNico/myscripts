#!/usr/bin/env python3
"""Parse benchmark logs into a tidy CSV for scaling and overhead analysis.

Reads all bench/logs/bench-*.out files (or paths given as arguments),
extracts the BENCH CONFIG header and per-iteration kernel timings,
classifies each kernel, and writes a CSV to bench/results.csv.

Output columns:
    job_id, init, prop, n, ntasks, ngpus, nodes, tag,
    iteration, kernel, time_s, category
"""

import argparse
import csv
import glob
import os
import re
import sys

LINE_RE = re.compile(r'^# (.+?): ([0-9.eE+-]+)s\s*$')
ITER_BOUNDARY = 'domain::sync'
CONFIG_RE = re.compile(r'^(\w[\w_]*): (.+)$')
PARTICLES_RE = re.compile(r'Data generated for (\d+) global particles')
TIMESTEP_RE = re.compile(r'current time-step: ([0-9.eE+-]+)')
TOTALTIME_RE = re.compile(r'Total time: ([0-9.eE+-]+),')

KERNEL_ALIASES = {
    'Normalization & Gradh': 'Generalized Volume Elements',
    'IadDivCurlGradh': 'IadVelocityDivCurlGradh',
    'MagneticMomentumAndEnergy': 'MomentumAndEnergy',
}

MHD_KERNELS = {
    'InductionAndDissipation',
}

HALO_KERNEL = 'mpi::synchronizeHalos'

DOMAIN_KERNELS = {
    'domain::sync',
}

IO_KERNELS = {
    'FileOutput',
}

HYDRO_KERNELS = {
    'FindNeighbors',
    'XMass',
    'Generalized Volume Elements',
    'IadVelocityDivCurlGradh',
    'MomentumAndEnergy',
    'EquationOfState',
    'AVswitches',
    'Timestep',
    'UpdateQuantities',
    'Upsweep',
    'Gravity',
}


def classify(name):
    if name in MHD_KERNELS:
        return 'mhd'
    if name in DOMAIN_KERNELS:
        return 'domain'
    if name in IO_KERNELS:
        return 'io'
    if name == HALO_KERNEL:
        return 'halo'
    if name in HYDRO_KERNELS:
        return 'hydro'
    return 'other'


def parse_config(lines):
    """Extract the === BENCH CONFIG === block."""
    cfg = {}
    in_config = False
    for line in lines:
        line = line.strip()
        if line == '=== BENCH CONFIG ===':
            in_config = True
            continue
        if line == '=== END CONFIG ===':
            break
        if in_config:
            m = CONFIG_RE.match(line)
            if m:
                cfg[m.group(1)] = m.group(2)
    return cfg


def parse_timings(lines):
    """Extract per-iteration kernel timings. Returns (iterations, name_order, metadata).

    metadata contains global_particles and per-iteration timestep sizes.
    """
    iterations = []
    current = None
    name_order = []
    seen = set()
    global_particles = None
    timestep_sizes = []
    sim_times = []

    for line in lines:
        line_stripped = line.strip()

        pm = PARTICLES_RE.search(line_stripped)
        if pm:
            global_particles = int(pm.group(1))

        tm = TIMESTEP_RE.search(line_stripped)
        if tm:
            timestep_sizes.append(float(tm.group(1)))

        stm = TOTALTIME_RE.search(line_stripped)
        if stm:
            sim_times.append(float(stm.group(1)))

        m = LINE_RE.match(line_stripped)
        if not m:
            continue
        name, t = m.group(1), float(m.group(2))
        name = KERNEL_ALIASES.get(name, name)
        if name.startswith('Total '):
            continue

        if name == ITER_BOUNDARY:
            if current is not None:
                iterations.append(current)
            current = []

        if current is None:
            continue
        current.append((name, t))
        if name not in seen:
            seen.add(name)
            name_order.append(name)

    if current is not None:
        iterations.append(current)

    meta = {
        'global_particles': global_particles,
        'timestep_sizes': timestep_sizes,
        'sim_times': sim_times,
    }
    return iterations, name_order, meta


def parse_file(path):
    with open(path, 'r', errors='replace') as f:
        lines = f.readlines()

    cfg = parse_config(lines)
    iterations, name_order, meta = parse_timings(lines)

    job_id = cfg.get('slurm_job_id', os.path.basename(path).replace('bench-', '').replace('.out', ''))

    return cfg, iterations, meta, job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('logs', nargs='*', help='Log files (default: auto-detected from --run)')
    parser.add_argument('-o', '--output', default=None, help='Output CSV path (default: bench/runs/<run>/results.csv)')
    parser.add_argument('--run', default=None,
                        help='Benchmark run name (looks in bench/runs/<name>/logs/)')
    parser.add_argument('--skip-first', type=int, default=1,
                        help='Number of warmup iterations to skip (default: 1)')
    args = parser.parse_args()

    if args.run:
        run_dir = os.path.join('bench', 'runs', args.run)
        log_dir = os.path.join(run_dir, 'logs')
        if args.output is None:
            args.output = os.path.join(run_dir, 'results.csv')
    else:
        log_dir = os.path.join('bench', 'logs')
        if args.output is None:
            args.output = 'bench/results.csv'

    log_files = args.logs or sorted(glob.glob(os.path.join(log_dir, 'bench-*.out')))
    if not log_files:
        print('No log files found.', file=sys.stderr)
        sys.exit(1)

    rows = []
    meta_rows = []

    for path in log_files:
        cfg, iterations, meta, job_id = parse_file(path)
        if not iterations:
            print(f'WARNING: no timing data in {path}, skipping', file=sys.stderr)
            continue

        init = cfg.get('init', '?')
        prop = cfg.get('prop', '?')
        n = cfg.get('n', '?')
        ntasks = cfg.get('ntasks', '?')
        ngpus = cfg.get('ngpus_per_node', '?')
        nodes = cfg.get('nodes', '?')
        tag = cfg.get('tag', '?')

        for i, iteration in enumerate(iterations):
            iter_num = i + 1
            if iter_num <= args.skip_first:
                continue
            for name, t in iteration:
                cat = classify(name)
                rows.append({
                    'job_id': job_id,
                    'init': init,
                    'prop': prop,
                    'n': n,
                    'ntasks': ntasks,
                    'ngpus': ngpus,
                    'nodes': nodes,
                    'tag': tag,
                    'iteration': iter_num,
                    'kernel': name,
                    'time_s': t,
                    'category': cat,
                })

        meta_rows.append({
            'job_id': job_id,
            'init': init,
            'prop': prop,
            'n': n,
            'ntasks': ntasks,
            'ngpus': ngpus,
            'nodes': nodes,
            'tag': tag,
            'global_particles': meta.get('global_particles', ''),
            'n_iterations': len(iterations),
            'median_timestep': _median(meta['timestep_sizes']) if meta['timestep_sizes'] else '',
        })

    fieldnames = ['job_id', 'init', 'prop', 'n', 'ntasks', 'ngpus', 'nodes', 'tag',
                  'iteration', 'kernel', 'time_s', 'category']
    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows from {len(log_files)} logs to {args.output}')

    meta_path = args.output.replace('.csv', '_meta.csv')
    meta_fields = ['job_id', 'init', 'prop', 'n', 'ntasks', 'ngpus', 'nodes', 'tag',
                   'global_particles', 'n_iterations', 'median_timestep']
    with open(meta_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=meta_fields)
        writer.writeheader()
        writer.writerows(meta_rows)
    print(f'Wrote {len(meta_rows)} run metadata rows to {meta_path}')


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


if __name__ == '__main__':
    main()
