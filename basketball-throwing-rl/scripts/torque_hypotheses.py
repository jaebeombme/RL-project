"""Replay the release-study baselines and run the torque reward hypotheses."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

SCRIPT = Path(__file__).with_name('torque_experiment.py')
MODES = ('torque', 'position')
SEEDS = range(42, 48)
CONDITIONS = {
    'h2-minimum': ('both', ['--distance-mode', 'minimum', '--distance-weight', '5']),
    'h2-descending': ('both', ['--distance-mode', 'descending', '--distance-weight', '5']),
}
for cost in ('both', 'none'):
    for scale in (2, 4):
        CONDITIONS[f'h4-{cost}-{scale}x'] = (
            cost, ['--torque-limits', str(8 * scale), str(5 * scale),
                   '--torque-normalization-limits', '8', '5'])
CONDITIONS.update({
    'h1-1': ('both', ['--failure-penalty', '1']),
    'h1-2.5': ('both', ['--failure-penalty', '2.5']),
    'h3-zero': ('both', ['--time-weight', '0']),
})
TERMS = ('terminal_reward', 'distance_reward', 'time_cost', 'effort_cost', 'work_cost')
FLIGHT = ('flight_min_distance', 'descending_min_distance', 'torque_saturation_fraction')
BASELINE_DISTANCE = ['--distance-mode', 'progress', '--distance-weight', '0.4']


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def average(values):
    values = [float(value) for value in values if value not in ('', None)]
    return mean(values) if values else None


def training_metrics(run, budget):
    with (run / 'train.monitor.csv').open() as stream:
        next(stream)
        rows = list(csv.DictReader(stream))
    step = 0
    first_success = None
    tail = []
    pre_success_bins = {}
    for row in rows:
        step += int(row['l'])
        if step > budget:
            break
        success = row['is_success'] == 'True'
        if success and first_success is None:
            first_success = step
        if step > budget - 100_000:
            tail.append(row)
        if first_success is None:
            pre_success_bins.setdefault((step - 1) // 100_000, []).append(row)
    successful = [row for row in tail if row['is_success'] == 'True']
    return {
        'first_success_step': first_success,
        'last_100k_success_rate': average(row['is_success'] == 'True' for row in tail),
        'last_100k_release_time_s': average(row['release_time_s'] for row in tail),
        'last_100k_success_costs': {
            key: average(row[key] for row in successful)
            for key in ('normalized_effort', 'absolute_work_j', 'torque_squared_integral')
        },
        'pre_success_flight_by_100k': {
            str((index + 1) * 100_000): {
                'episodes': len(group),
                **{key: average(row.get(key) for row in group) for key in FLIGHT[:2]},
            }
            for index, group in pre_success_bins.items()
        },
    }


def run_case(out, baseline, budget, episodes, mode, condition, seed):
    name = f'{mode}-{condition}-seed{seed}'
    external = condition.startswith('baseline-') and seed in SEEDS
    cost, options = (condition.removeprefix('baseline-'), []) if condition.startswith(
        'baseline-') else CONDITIONS[condition]
    time_options = [] if condition == 'h3-zero' else ['--time-weight', '0.1']
    run = baseline / f'{mode}-free-{cost}-seed{seed}' if external else out / name
    evaluation = out / f'{name}-eval'
    environment = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1'}
    with (out / f'{name}.log').open('a') as log:
        def command(*args):
            subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                           env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)

        if not external and not (run / 'final_model.zip').exists():
            command('train', '--out', run, '--control-mode', mode, '--release-rule', 'free',
                    '--preset', 'time', '--effort-weight', .5 if cost == 'both' else 0,
                    '--work-weight', .02 if cost == 'both' else 0, '--seed', seed,
                    '--timesteps', budget, '--n-steps', 1000, '--batch-size', 250,
                    '--fixed-target', '--target', 1.25, 0, .9, *time_options,
                    *(options if condition.startswith('h2-') else [*BASELINE_DISTANCE, *options]))
        if not (evaluation / 'episodes.csv').exists():
            checkpoint = ['--checkpoint-steps', budget] if external and budget < 1_000_000 else []
            command('evaluate', '--run', run, '--out', evaluation, '--stochastic',
                    '--targets', '1.25,0.9', '--episodes', episodes, '--seed', 27000, *checkpoint)
    report = read_json(evaluation / 'evaluation.json')
    data = report['episodes']
    rate = report['summary']['success_rate']
    return {
        'mode': mode, 'condition': condition, 'seed': seed, 'evaluation_success_rate': rate,
        'seed_group': 'found' if rate >= .5 else 'zero' if rate == 0 else 'intermediate',
        'evaluation_success_costs': report['summary']['successful_episodes'],
        'termination_reasons': {
            reason: sum(row['termination_reason'] == reason for row in data)
            for reason in sorted({row['termination_reason'] for row in data})
        },
        'diagnostic_means': {key: average(row[key] for row in data)
                             for key in (*TERMS, *FLIGHT, 'release_time_s')},
        **training_metrics(run, budget),
    }


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row['mode'], row['condition']), []).append(row)
    summary = []
    for (mode, condition), group in sorted(groups.items()):
        found = sum(row['seed_group'] == 'found' for row in group)
        cost = CONDITIONS.get(condition, (condition.removeprefix('baseline-'), []))[0]
        baseline = groups[mode, f'baseline-{cost}']
        matched = {row['seed'] for row in group}
        delta = found - sum(row['seed'] in matched and row['seed_group'] == 'found'
                            for row in baseline)
        summary.append({
            'mode': mode, 'condition': condition, 'seeds': len(group), 'success_seeds': found,
            'delta_success_seeds': delta,
            'supports_success_criterion': delta >= 3,
            'mean_evaluation_success_rate': mean(row['evaluation_success_rate'] for row in group),
            'mean_last_100k_success_rate': average(row['last_100k_success_rate'] for row in group),
            'mean_last_100k_release_time_s': average(row['last_100k_release_time_s'] for row in group),
            'mean_success_work_j': average(
                row['evaluation_success_costs']['absolute_work_j']['mean'] for row in group),
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--baseline', type=Path, default=Path('runs/torque-position-release-study'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--timesteps', type=int, default=1_000_000)
    parser.add_argument('--pilot', action='store_true',
                        help='Screen H2, H4 and H3 at 100k steps with seeds 42–44')
    args = parser.parse_args()
    seeds = range(42, 45) if args.pilot else SEEDS
    if args.pilot:
        args.timesteps, args.episodes = 100_000, 100
    conditions = {name: condition for name, condition in CONDITIONS.items()
                  if not args.pilot or not name.startswith('h1')}

    if min(args.workers, args.episodes, args.timesteps) <= 0:
        parser.error('workers, episodes and timesteps must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / 'protocol.json', {
        'baseline': str(args.baseline), 'workers': args.workers, 'episodes': args.episodes,
        'timesteps': args.timesteps, 'seeds': list(seeds), 'conditions': conditions,
        'fixed_target': [1.25, 0., .9], 'evaluation_seed': 27000,
        'confirmation_seeds': [] if args.pilot else list(range(48, 52)),
    })
    records = []

    def run_stage(pool, jobs):
        pending = {
            pool.submit(run_case, args.out, args.baseline, args.timesteps, args.episodes, *job): job
            for job in jobs
        }
        for future in as_completed(pending):
            row = future.result()
            records.append(row)
            write_json(args.out / 'progress.json', records)
            print(*pending[future], row['evaluation_success_rate'], flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        run_stage(pool, [(mode, f'baseline-{cost}', seed)
                         for cost in ('both', 'none') for mode in MODES for seed in seeds])
        write_json(args.out / 'diagnosis.json', [
            {'mode': mode, 'seed_group': group, 'seeds': [row['seed'] for row in selected],
             'means': {key: average(row['diagnostic_means'][key] for row in selected)
                       for key in (*TERMS, *FLIGHT, 'release_time_s')}}
            for mode in MODES for group in ('found', 'zero', 'intermediate')
            if (selected := [row for row in records if row['mode'] == mode
                             and row['condition'] == 'baseline-both' and row['seed_group'] == group])
        ])
        stages = (('h2',), ('h4',), ('h3',)) if args.pilot else (('h2', 'h4'), ('h1', 'h3'))
        for hypotheses in stages:
            run_stage(pool, [(mode, condition, seed) for condition in conditions
                             if condition.startswith(hypotheses) for mode in MODES for seed in seeds])
            write_json(args.out / 'summary.json', summarize(records))
        if not args.pilot:
            ranking = [row for row in summarize(records)
                       if row['condition'] in CONDITIONS and CONDITIONS[row['condition']][0] == 'both']
            winner = max(ranking, key=lambda row: (row['delta_success_seeds'],
                                                   row['mean_evaluation_success_rate']))
            write_json(args.out / 'confirmation-condition.json', winner)
            run_stage(pool, [(winner['mode'], condition, seed)
                             for condition in (winner['condition'], 'baseline-both')
                             for seed in range(48, 52)])
    write_json(args.out / 'summary.json', summarize(records))
    write_json(args.out / 'complete.json', {'records': len(records)})


if __name__ == '__main__':
    main()
