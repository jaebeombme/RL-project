"""Predeclared from-scratch factorial PPO study; never loads a trained policy for training."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

SCRIPT = Path(__file__).with_name('torque_experiment.py')
SUMMARY_SCRIPT = Path(__file__).with_name('summarize_torque_study.py')
CONTROL_MODES = ('torque', 'position', 'dmp')
RELEASE_RULES = ('direct', 'instant_hit', 'free')


def study_cases(protocol):
    """Return control, release, reward, and path labels in protocol order."""
    rules = protocol.get('release_rules')
    cases = []
    for mode in protocol.get('control_modes', ['torque']):
        for rule in rules or ('free',):
            prefix = [mode] if 'control_modes' in protocol else []
            if rules:
                prefix.append(rule)
            for condition in protocol['conditions']:
                cases.append((mode, rule, condition, '-'.join([*prefix, condition])))
    return cases


def make_protocol(timesteps, seeds, *, modes=CONTROL_MODES, release_rules=None,
                  target_count=300, fixed_target=None, checkpoints=None,
                  n_steps=1024, batch_size=256):
    if timesteps <= 0 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('positive budget and at least one seed and no duplicates required')
    if not modes or len(set(modes)) != len(modes) or set(modes) - set(CONTROL_MODES):
        raise ValueError('select distinct valid control modes')
    if release_rules is not None and (
            not release_rules or len(set(release_rules)) != len(release_rules)
            or set(release_rules) - set(RELEASE_RULES)):
        raise ValueError('select distinct valid release rules')
    if batch_size < 2 or n_steps < 2 or n_steps % batch_size:
        raise ValueError('n_steps and batch_size must be at least 2, and batch_size must divide n_steps')
    if target_count < 1:
        raise ValueError('positive target count required')
    if checkpoints is None:
        checkpoints = [s for s in (100000, 250000, 500000, 750000) if s < timesteps]
    if sorted(set(checkpoints)) != checkpoints or any(
            s <= 0 or s >= timesteps or s % 50_000 for s in checkpoints):
        raise ValueError('checkpoint steps must be increasing multiples of 50,000 below the budget')
    rng = np.random.default_rng(20261127)
    targets = np.column_stack((rng.uniform(1, 1.5, target_count),
                               rng.uniform(.75, 1.1, target_count))).tolist()
    if fixed_target is not None:
        x, z = fixed_target
        if not (.9 <= x <= 3. and .3 <= z <= 2.):
            raise ValueError('fixed target requires x in [0.9,3] and z in [0.3,2]')
        targets = [[x, z]]
    protocol = {
        'training_mode': 'from_scratch', 'requested_timesteps': timesteps,
        'seeds': seeds, 'control_modes': list(modes),
        'conditions': {'none': [0., 0.], 'torque': [.5, 0.], 'work': [0., .02], 'both': [.5, .02]},
        'checkpoint_steps': checkpoints,
        'targets_xz': targets,
        'target_seed': 20261127, 'evaluation_seed': 27000,
        'training_target_x_range': [1., 1.5], 'training_target_z_range': [.75, 1.1],
        'selection': 'predeclared checkpoints and final, no best-checkpoint selection',
        'time_weight': 0., 'distance_mode': 'minimum', 'distance_weight': 5.,
        'torque_limits': [8., 5.], 'torque_reference_s': 2., 'work_reference_j': 50.,
        'final_rollout_gifs': True,
        'n_steps': n_steps, 'batch_size': batch_size,
    }
    if release_rules is not None:
        protocol['release_rules'] = list(release_rules)
    if fixed_target is not None:
        protocol['fixed_training_target_xz'] = targets[0]
        protocol['training_target_x_range'] = None
        protocol['training_target_z_range'] = None
    return protocol


def validate_initializations(configs):
    hashes = {}
    for cfg in configs:
        init = cfg['initialization']
        if (init['mode'] != 'from_scratch' or init['num_timesteps'] != 0
                or not np.isclose(init['observation_count'], .0001, rtol=0, atol=1e-12)):
            raise ValueError('warm start or previously updated normalization detected')
        environment = cfg.get('environment', {})
        # Automatic release removes one action dimension.
        architecture = (environment.get('control_mode', 'torque'),
                        environment.get('release_rule') == 'instant_hit')
        mode_hashes = hashes.setdefault(architecture, {})
        seed = cfg['seed']
        if seed in mode_hashes and mode_hashes[seed] != init['policy_sha256']:
            raise ValueError('conditions within a control mode do not share initial policy for a seed')
        mode_hashes[seed] = init['policy_sha256']
    for mode_hashes in hashes.values():
        if len(set(mode_hashes.values())) != len(mode_hashes):
            raise ValueError('distinct seeds have identical initial policy')


def run_one(out, protocol, mode, rule, condition, label, seed):
    name = f'{label}-seed{seed}'
    run = out / name
    torque, work = protocol['conditions'][condition]
    env = {**os.environ, 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
    env.setdefault('MUJOCO_GL', 'osmesa')
    if 'fixed_training_target_xz' in protocol:
        x, z = protocol['fixed_training_target_xz']
        target_args = ['--fixed-target', '--target', str(x), '0', str(z)]
    else:
        target_args = ['--x-range', *map(str, protocol['training_target_x_range']),
                       '--z-range', *map(str, protocol['training_target_z_range'])]
    start = time.monotonic()
    with (out / f'{name}.log').open('w') as log:
        subprocess.run([sys.executable,str(SCRIPT),'train','--out',str(run),
                        '--control-mode', mode, '--release-rule', rule, '--preset', 'time',
                        '--effort-weight', str(torque), '--work-weight', str(work),
                        '--time-weight', str(protocol['time_weight']),
                        '--distance-mode', protocol['distance_mode'],
                        '--distance-weight', str(protocol['distance_weight']),
                        '--torque-limits', *map(str, protocol['torque_limits']),
                        '--early-stop-steps', str(protocol.get('early_stop_steps', 0)),
                        '--seed',str(seed),'--timesteps',str(protocol['requested_timesteps']),
                        '--torch-threads','1', '--n-steps', str(protocol['n_steps']),
                        '--batch-size', str(protocol['batch_size']), *target_args],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        cfg=json.loads((run/'config.json').read_text())
        validate_initializations([cfg])
        checkpoints = [step for step in protocol['checkpoint_steps'] if step <= cfg['actual_timesteps']]
        for step in [*checkpoints, None]:
            label = str(step) if step is not None else 'final'
            command=[sys.executable,str(SCRIPT),'evaluate','--run',str(run),
                     '--out',str(out/f'{name}-eval-{label}'),'--seed',str(protocol['evaluation_seed']),
                     '--targets',*[f'{x},{z}' for x,z in protocol['targets_xz']]]
            if step is not None:
                command += ['--checkpoint-steps',str(step)]
            elif protocol['final_rollout_gifs']:
                command.append('--gif')
            subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    return {'name':name,'control_mode':mode,'release_rule':rule,'condition':condition,
            'seed':seed,'wall_time_s':time.monotonic()-start,
            'actual_timesteps':cfg['actual_timesteps'],'early_stopped':cfg['early_stopped']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--timesteps',type=int,default=1000000)
    parser.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--early-stop-steps', type=int, default=0)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--control-modes', nargs='+', choices=CONTROL_MODES, default=CONTROL_MODES)
    parser.add_argument('--release-rules', nargs='+', choices=RELEASE_RULES, default=None,
                        help='Cross selected release rules with every control mode, reward, and seed')
    parser.add_argument('--fixed-target', nargs=2, type=float, metavar=('X', 'Z'),
                        help='Use one fixed hoop for training and evaluation')
    parser.add_argument('--n-steps', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--target-count', type=int, default=300)
    parser.add_argument('--checkpoint-steps', nargs='*', type=int)
    parser.add_argument('--no-gifs', action='store_true', help='Generate metric plots without rollout GIFs')
    args=parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    try:
        protocol = make_protocol(args.timesteps, args.seeds, modes=args.control_modes,
                                 release_rules=args.release_rules, fixed_target=args.fixed_target,
                                 target_count=args.target_count, checkpoints=args.checkpoint_steps,
                                 n_steps=args.n_steps, batch_size=args.batch_size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.early_stop_steps < 0:
        parser.error('early-stop-steps must be nonnegative')
    protocol['early_stop_steps'] = args.early_stop_steps
    protocol['final_rollout_gifs'] = not args.no_gifs
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    done=[]
    jobs_to_run = [(*case, seed) for case in study_cases(protocol) for seed in args.seeds]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, args.out, protocol, *case): case for case in jobs_to_run}
        for job in as_completed(jobs):
            mode, rule, condition, label, seed = jobs[job]
            try:
                result = job.result()
                result['status'] = 'complete'
            except Exception as exc:
                name = f'{label}-seed{seed}'
                result = {'name': name, 'control_mode': mode, 'release_rule': rule, 'condition': condition,
                          'seed': seed, 'status': 'failed', 'error': str(exc)}
            done.append(result)
            (args.out/'status.json').write_text(json.dumps(done,indent=2)+'\n')
            print(json.dumps(result),flush=True)
    if any(r['status']!='complete' for r in done):
        raise RuntimeError('Study incomplete; inspect status and per-run logs. No failed run is omitted.')
    configs = [json.loads((args.out / f'{label}-seed{seed}' / 'config.json').read_text())
               for _, _, _, label, seed in jobs_to_run]
    validate_initializations(configs)
    if not args.early_stop_steps and len({c['actual_timesteps'] for c in configs}) != 1:
        raise ValueError('unequal training budgets')
    (args.out/'initialization-audit.json').write_text(json.dumps({'passed':True,'runs':len(configs),'initializations':[{'seed':c['seed'],**c['initialization']} for c in configs]},indent=2)+'\n')
    subprocess.run([sys.executable, str(SUMMARY_SCRIPT), str(args.out)], check=True)


if __name__=='__main__':
    main()
