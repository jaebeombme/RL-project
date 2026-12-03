"""Aggregate fixed-target checkpoint evaluations and plot mean ± sample SD across seeds."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('MPLCONFIGDIR', '/tmp/rl-mpl-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from .torque_study import study_cases
else:
    from torque_study import study_cases


METRICS = {
    'elapsed_time_s': 'Episode duration (s)',
    'normalized_effort': 'Normalized torque effort (s)',
    'torque_squared_integral': 'Squared torque integral (N·m)²·s',
    'absolute_work_j': 'Absolute mechanical work (J)',
    'elapsed_steps': 'Episode duration (steps)',
}
COLORS = ('#62748a', '#227cc4', '#dd8c21', '#3b9f70')


def mean(values):
    return float(np.mean(values)) if values else None


def stats(values):
    values = [value for value in values if value is not None]
    return {
        'n_seeds': len(values),
        'mean': mean(values),
        'sample_std': float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def summarize(out, protocol):
    seeds = protocol['seeds']
    legacy = 'control_modes' not in protocol
    cases = study_cases(protocol)
    targets = protocol['targets_xz']
    reference = [(x, z, protocol['evaluation_seed'] + i) for i, (x, z) in enumerate(targets)]
    audit = json.loads((out / 'initialization-audit.json').read_text())
    if not audit['passed'] or audit['runs'] != len(cases) * len(seeds):
        raise ValueError('complete fresh-initialization audit required before reporting')

    result = {'protocol': protocol, 'checkpoints': {}}
    flat = []
    checkpoints = protocol['checkpoint_steps']
    if protocol.get('early_stop_steps'):
        first_finish = min(json.loads((out / f'{label}-seed{seed}' / 'config.json').read_text())
                           ['actual_timesteps'] for *_, label in cases for seed in seeds)
        checkpoints = [step for step in checkpoints if step <= first_finish]
    for checkpoint in [*checkpoints, 'final']:
        records = {}
        for seed in seeds:
            reports = {}
            for mode, rule, condition, label in cases:
                name = f'{label}-seed{seed}-eval-{checkpoint}'
                report = json.loads((out / name / 'evaluation.json').read_text())
                observed = [(row['target_x'], row['target_z'], row['seed'])
                            for row in report['episodes']]
                if observed != reference:
                    raise ValueError(f'evaluation targets or seeds differ from protocol: {name}')
                if checkpoint != 'final' and report['checkpoint_timesteps'] != checkpoint:
                    raise ValueError(f'evaluation checkpoint differs from protocol: {name}')
                reports[label] = report
            rows = {label: report['episodes'] for label, report in reports.items()}
            common = [i for i in range(len(reference))
                      if all(episodes[i]['is_success'] for episodes in rows.values())]
            if legacy:
                pair = [i for i in range(len(reference))
                        if rows['none'][i]['is_success'] and rows['both'][i]['is_success']]
            for mode, rule, condition, label in cases:
                report = reports[label]
                summary = report['summary']
                entry = {
                    'seed': seed,
                    'successes': summary['successes'],
                    'success_rate': summary['success_rate'],
                    'actual_checkpoint_steps': report['checkpoint_timesteps'],
                    'all_episodes': {m: summary['all_episodes'][m]['mean'] for m in METRICS},
                    'successful_episodes': {m: summary['successful_episodes'][m]['mean'] for m in METRICS},
                    'common_success_count': len(common),
                    'common_success': {m: mean([rows[label][i][m] for i in common]) for m in METRICS},
                }
                if legacy:
                    entry['none_both_common_count'] = len(pair)
                    entry['none_both_common'] = (
                        {m: mean([rows[label][i][m] for i in pair]) for m in METRICS}
                        if label in ('none', 'both') else None
                    )
                records.setdefault(label, []).append(entry)
                flat.append({
                    'checkpoint': checkpoint, 'actual_checkpoint_steps': report['checkpoint_timesteps'],
                    'control_mode': mode, 'release_rule': rule, 'condition': condition, 'seed': seed,
                    'successes': entry['successes'], 'success_rate': entry['success_rate'],
                    'common_success_count': len(common), **entry['successful_episodes'],
                    **{f'all_{m}': value for m, value in entry['all_episodes'].items()},
                    **{f'common_{m}': value for m, value in entry['common_success'].items()},
                })
        variable_final = checkpoint == 'final' and protocol.get('early_stop_steps')
        if not variable_final and len({row['actual_checkpoint_steps'] for entries in records.values() for row in entries}) != 1:
            raise ValueError(f'unequal training steps at checkpoint {checkpoint}')

        result['checkpoints'][str(checkpoint)] = {
            label: {
                'seeds': entries,
                'success_rate': stats([row['success_rate'] for row in entries]),
                **{group: {m: stats([row[group][m] for row in entries]) for m in METRICS}
                   for group in ('all_episodes', 'successful_episodes', 'common_success')},
            }
            for label, entries in records.items()
        }
    return result, flat


def plot_training_curves(out, protocol, *, success_only=None):
    window = 100
    cases = study_cases(protocol)
    seeds = protocol['seeds']
    paths = [(mode, rule, condition, seed, out / f'{label}-seed{seed}' / 'train.monitor.csv')
             for mode, rule, condition, label in cases for seed in seeds]
    if not all(path.is_file() for *_, path in paths):
        return {}

    metrics = list(METRICS)[:4]
    curves = {}
    for mode, rule, condition, seed, path in paths:
        with path.open(newline='') as stream:
            next(stream)
            rows = list(csv.DictReader(stream))
        if len(rows) < window:
            continue
        steps = np.cumsum([int(row['l']) for row in rows])
        values = np.array([(100. * (row['is_success'] == 'True'), float(row['r']),
                            *(float(row[metric]) for metric in metrics)) for row in rows])
        weights = np.ones(window) / window
        curves[mode, rule, condition, seed] = (
            steps[window - 1:], *(np.convolve(series, weights, mode='valid') for series in values.T))
    if not curves:
        return {}

    modes = protocol.get('control_modes', ['torque'])
    rules = protocol.get('release_rules', ['free'])
    conditions = dict(zip(protocol['conditions'], COLORS))
    charts = [
        ('Training success', 'learning-curve.png', 'Success rate (%)'),
        ('Training reward', 'reward-curve.png', 'Episode return'),
    ]
    if success_only is not None:
        charts = [(charts[0][0], success_only, charts[0][2])]

    def draw(axis, mode, rule, index):
        for condition, color in conditions.items():
            available = [curves[mode, rule, condition, seed] for seed in seeds
                         if (mode, rule, condition, seed) in curves]
            if not available:
                continue
            trajectories = [(series[0], series[index + 1]) for series in available]
            if len(seeds) == 1:
                steps, values = trajectories[0]
                axis.plot(steps, values, color=color, linewidth=.8, alpha=.25)
            start = max(steps[0] for steps, _ in trajectories)
            end = min(steps[-1] for steps, _ in trajectories)
            if start > end:
                continue
            trend_steps = np.arange(start, end + 1, 1000)
            trend_values = np.array([np.interp(trend_steps, steps, values)
                                     for steps, values in trajectories])
            indices = np.arange(len(trend_steps))
            left = np.maximum(0, indices - 12)
            right = np.minimum(len(trend_steps), indices + 13)
            cumulative = np.pad(np.cumsum(trend_values, axis=1), ((0, 0), (1, 0)))
            trends = (cumulative[:, right] - cumulative[:, left]) / (right - left)
            trend = trends.mean(axis=0)
            axis.plot(trend_steps, trend, color=color, linewidth=2, label=condition)
            if len(trends) > 1:
                spread = trends.std(axis=0, ddof=1)
                lower, upper = trend - spread, trend + spread
                if index == 0:
                    lower, upper = np.clip([lower, upper], 0, 100)
                axis.fill_between(trend_steps, lower, upper, color=color, alpha=.16)
        axis.set_xlim(left=0)
        axis.grid(alpha=.2)
        axis.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))

    seed_label = f'seed {seeds[0]}' if len(seeds) == 1 else f'{len(seeds)} seeds'

    def save(figure, axes, title, filename):
        axes[0, 0].legend(loc='lower right')
        caption = (f'Faint: trailing {window} episodes · Bold: 25k-step trend' if len(seeds) == 1
                   else '25k-step trends · Mean with ±1 sample SD across seeds')
        figure.suptitle(f'{title} · {seed_label}\n{caption}')
        figure.supxlabel('Training control steps')
        figure.savefig(out / filename, dpi=160)
        plt.close(figure)

    for index, (title, filename, ylabel) in enumerate(charts):
        figure, axes = plt.subplots(
            len(rules), len(modes), squeeze=False, sharex=True, sharey=True,
            figsize=(max(8, 5.4 * len(modes)), 3.5 * len(rules) + 1), layout='constrained')
        for rule, row in zip(rules, axes):
            for mode, axis in zip(modes, row):
                draw(axis, mode, rule, index)
                axis.set_title(f'{mode} · {rule}')
                if index == 0:
                    axis.set_ylim(0, 102)
                    for threshold in (90, 95):
                        axis.axhline(threshold, color='0.4', linestyle=':', linewidth=.8)
        axes[0, 0].set_ylabel(ylabel)
        save(figure, axes, title, filename)

    plots = {title: filename for title, filename, _ in charts}
    if success_only is not None:
        return plots
    for rule in rules:
        title = f'Training efficiency ({rule})'
        filename = (f'metrics-curves-{rule}.png' if 'release_rules' in protocol
                    else 'metrics-curves.png')
        figure, axes = plt.subplots(
            len(metrics), len(modes), squeeze=False, sharex=True, sharey='row',
            figsize=(max(8, 5.4 * len(modes)), 10), layout='constrained')
        for column, mode in enumerate(modes):
            axes[0, column].set_title(mode)
            for row, metric in enumerate(metrics):
                draw(axes[row, column], mode, rule, row + 2)
                axes[row, 0].set_ylabel(METRICS[metric])
        for axis in axes[:, 0]:
            axis.set_ylim(bottom=0)
        save(figure, axes, title, filename)
        plots[title] = filename
    return plots


def plot_curves(out, result):
    protocol = result['protocol']
    modes = protocol.get('control_modes', ['torque'])
    rules = protocol.get('release_rules', ['free'])
    labels = {(mode, rule, condition): label for mode, rule, condition, label in study_cases(protocol)}
    checkpoints = [data for name, data in result['checkpoints'].items()
                   if name != 'final' or not protocol.get('early_stop_steps')]
    if not checkpoints:
        return {}
    steps = [next(iter(checkpoint.values()))['seeds'][0]['actual_checkpoint_steps']
             for checkpoint in checkpoints]
    seeds = protocol["seeds"]
    title = (f"Training seed {seeds[0]}" if len(seeds) == 1
             else f"Mean ± sample SD across {len(seeds)} training seeds")

    def draw(axis, mode, rule, metric=None):
        for condition, color in zip(protocol['conditions'], COLORS):
            label = labels[mode, rule, condition]
            series = [checkpoint[label]['success_rate'] if metric is None
                      else checkpoint[label]['all_episodes'][metric] for checkpoint in checkpoints]
            scale = 100 if metric is None else 1
            values = np.array([point['mean'] for point in series], dtype=float) * scale
            axis.plot(steps, values, 'o-', color=color, label=condition)
            if len(seeds) > 1:
                deviations = np.array([point['sample_std'] for point in series], dtype=float) * scale
                upper = values + deviations
                axis.fill_between(steps, np.maximum(0, values - deviations),
                                  np.minimum(100, upper) if metric is None else upper,
                                  color=color, alpha=.14)
        axis.grid(alpha=.2)
        axis.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))

    figure, axes = plt.subplots(len(rules), len(modes), squeeze=False, sharex=True, sharey=True,
                                figsize=(max(8, 4.4 * len(modes)), 3.2 * len(rules) + 1),
                                layout='constrained')
    for rule, row in zip(rules, axes):
        for mode, axis in zip(modes, row):
            draw(axis, mode, rule)
            title_label = f'{mode} · {rule}' if 'release_rules' in protocol else mode
            axis.set(title=title_label, ylim=(0, 102))
    axes[0, 0].set_ylabel(f'Success (%) on {len(protocol["targets_xz"])} fixed targets')
    axes[0, 0].legend()
    figure.supxlabel('Training control steps')
    figure.suptitle(title)
    figure.savefig(out / 'checkpoint-success.png', dpi=160)
    plt.close(figure)

    metrics = list(METRICS)[:4]
    efficiency_plots = {}
    for rule in rules:
        figure, axes = plt.subplots(len(metrics), len(modes), squeeze=False, sharex=True, sharey='row',
                                    figsize=(max(7, 4.4 * len(modes)), 10), layout='constrained')
        for column, mode in enumerate(modes):
            axes[0, column].set_title(mode)
            for row, metric in enumerate(metrics):
                draw(axes[row, column], mode, rule, metric)
                axes[row, 0].set_ylabel(METRICS[metric])
        for axis in axes[:, 0]:
            axis.set_ylim(bottom=0)
        axes[0, 0].legend()
        figure.supxlabel('Training control steps')
        if 'release_rules' in protocol:
            filename = f'checkpoint-metrics-{rule}.png'
            plot_name = f'Checkpoint efficiency ({rule})'
        else:
            filename = 'checkpoint-metrics.png'
            plot_name = 'Checkpoint efficiency'
        figure.suptitle(f'{title} · {plot_name} · all evaluation episodes')
        figure.savefig(out / filename, dpi=160)
        plt.close(figure)
        efficiency_plots[plot_name] = filename
    return efficiency_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    out = parser.parse_args().directory
    protocol = json.loads((out / 'protocol.json').read_text())
    result, rows = summarize(out, protocol)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    training_plots = plot_training_curves(out, protocol)
    efficiency_plots = plot_curves(out, result)
    final = result['checkpoints']['final']
    lines = ['# Final success rates', '', '| Condition | Mean (%) | Sample SD (pp) |',
             '|---|---:|---:|']
    for label, metrics in final.items():
        rate = metrics['success_rate']
        sample_std = rate['sample_std']
        spread = f'{100 * sample_std:.2f}' if sample_std is not None else '—'
        lines.append(f"| {label} | {100 * rate['mean']:.2f} | {spread} |")
    lines.extend(['', 'The checkpoint efficiency plots average all evaluation episodes. Summary files also '
                  'include successful and jointly successful targets, with missing subsets left empty.',
                  '', ' · '.join([*[f'[{name}]({filename})' for name, filename in training_plots.items()],
                                   *(['[Checkpoint success](checkpoint-success.png)'] if efficiency_plots else []),
                                   *[f'[{name}]({filename})' for name, filename in efficiency_plots.items()],
                                   '[Summary JSON](summary.json)', '[Summary CSV](summary.csv)'])])
    if protocol.get('final_rollout_gifs'):
        lines.extend(['', '## Final policy rollouts', '',
                      'Each GIF shows the first fixed evaluation target.', ''])
        seeds = protocol['seeds']
        lines.append('| Condition | ' + ' | '.join(f'Seed {seed}' for seed in seeds) + ' |')
        lines.append('|---|' + '---|' * len(seeds))
        for label in final:
            gifs = []
            for seed in seeds:
                path = Path(f'{label}-seed{seed}-eval-final') / 'first_episode.gif'
                if not (out / path).is_file():
                    raise FileNotFoundError(out / path)
                gifs.append(f'[GIF]({path.as_posix()})')
            lines.append(f'| {label} | ' + ' | '.join(gifs) + ' |')
    (out / 'report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
