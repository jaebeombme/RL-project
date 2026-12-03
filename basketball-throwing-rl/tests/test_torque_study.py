import json

from scripts.torque_study import make_protocol, study_cases, validate_initializations
import pytest


def test_protocol_is_predeclared_factorial_seeded_and_random_goals():
    p = make_protocol(1000000, [42, 43, 44])
    assert p == make_protocol(1000000, [42, 43, 44])
    assert p['conditions'] == {'none': [0., 0.], 'torque': [.5, 0.], 'work': [0., .02], 'both': [.5, .02]}
    assert p['control_modes'] == ['torque', 'position', 'dmp']
    assert len(p['seeds']) * len(p['control_modes']) * len(p['conditions']) == 36
    assert p['final_rollout_gifs']
    assert len(p['targets_xz']) == 300
    assert len({tuple(t) for t in p['targets_xz']}) == 300
    assert all(1 <= x <= 1.5 and .75 <= z <= 1.1 for x,z in p['targets_xz'])
    assert p['checkpoint_steps'] == [100000, 250000, 500000, 750000]
    with pytest.raises(ValueError):
        make_protocol(1000000, [42, 42, 44])
    with pytest.raises(ValueError):
        make_protocol(1000000, [42, 43])


def test_initialization_audit_rejects_warm_start_and_unpaired_weights():
    rows=[{'seed':s,'initialization':{'mode':'from_scratch','num_timesteps':0,'observation_count':.0001,'policy_sha256':str(s)}} for s in [42,43,44] for _ in range(4)]
    validate_initializations(rows)
    rows[0]['initialization']['num_timesteps']=1000000
    with pytest.raises(ValueError):
        validate_initializations(rows)
    rows[0]['initialization']['num_timesteps']=0
    rows[0]['initialization']['policy_sha256']='different'
    with pytest.raises(ValueError):
        validate_initializations(rows)
    rows[0]['environment'] = {'control_mode': 'dmp'}
    validate_initializations(rows)

    rows[0]['environment'] = {'control_mode': 'torque', 'release_rule': 'instant_hit'}
    validate_initializations(rows)


def test_full_release_rule_protocol_has_120_unique_runs():
    protocol = make_protocol(1_000_000, list(range(42, 47)), modes=['torque', 'position'],
                             release_rules=['direct', 'instant_hit', 'free'],
                             fixed_target=(1.25, .9), n_steps=1000, batch_size=250)
    cases = study_cases(protocol)
    assert len({f'{label}-seed{seed}' for *_, label in cases for seed in protocol['seeds']}) == 120
    assert protocol['targets_xz'] == [[1.25, .9]]
    assert protocol['n_steps'] == 1000 and protocol['batch_size'] == 250


@pytest.mark.parametrize('rules', [None, ['direct', 'instant_hit', 'free']])
def test_summary_keeps_intermediate_and_final_seed_statistics(tmp_path, rules):
    from scripts.summarize_torque_study import METRICS, plot_curves, summarize

    protocol = make_protocol(100_000, [0, 1, 2], modes=['dmp'],
                             release_rules=rules, target_count=1, checkpoints=[50_000])
    cases = study_cases(protocol)
    (tmp_path / 'initialization-audit.json').write_text(
        json.dumps({'passed': True, 'runs': len(cases) * 3}))
    x, z = protocol['targets_xz'][0]
    for checkpoint, actual_steps in [(50_000, 50_000), ('final', 100_352)]:
        for _, _, _, label in cases:
            for seed in protocol['seeds']:
                evaluation = tmp_path / f'{label}-seed{seed}-eval-{checkpoint}'
                evaluation.mkdir()
                success = seed == 0 or checkpoint == 'final'
                metric_values = {metric: float(seed + 1) for metric in METRICS}
                report = {
                    'checkpoint_timesteps': actual_steps,
                    'episodes': [{'target_x': x, 'target_z': z, 'seed': protocol['evaluation_seed'],
                                  'is_success': success, **metric_values}],
                    'summary': {'successes': int(success), 'success_rate': float(success),
                                'all_episodes': {m: {'mean': v} for m, v in metric_values.items()},
                                'successful_episodes': {m: {'mean': v if success else None}
                                                        for m, v in metric_values.items()}},
                }
                (evaluation / 'evaluation.json').write_text(json.dumps(report))

    result, rows = summarize(tmp_path, protocol)
    label = cases[0][-1]
    intermediate = result['checkpoints']['50000'][label]
    final = result['checkpoints']['final'][label]
    assert len(rows) == len(cases) * 6
    assert intermediate['success_rate']['mean'] == pytest.approx(1 / 3)
    assert intermediate['success_rate']['sample_std'] == pytest.approx(3 ** -.5)
    assert intermediate['common_success']['absolute_work_j']['n_seeds'] == 1
    assert final['all_episodes']['absolute_work_j']['mean'] == pytest.approx(2)
    assert final['seeds'][0]['actual_checkpoint_steps'] == 100_352
    plots = plot_curves(tmp_path, result)
    assert len(plots) == len(rules or ['free'])
    for filename in ('learning-curve.png', *plots.values()):
        assert (tmp_path / filename).read_bytes().startswith(b'\x89PNG')
