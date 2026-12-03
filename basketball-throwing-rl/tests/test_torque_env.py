import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from envs.basketball_torque_env import BasketballTorqueEnv, TorqueConfig, HoopPassage


def test_agent_controls_release_and_reset_restores_hold():
    env = BasketballTorqueEnv()
    env.reset(seed=1)
    # Upright zero-torque equilibrium: no hidden 0.5s release timer.
    for _ in range(30):
        _, _, terminated, truncated, info = env.step([0, 0, -1])
        assert not terminated and not truncated and not info['released']
    _, _, _, _, info = env.step([0, 0, 1])
    assert info['released'] and info['release_time_s'] == pytest.approx(.6)
    assert env.data.eq_active[env.weld_id] == 0
    env.step([0, 0, -1])
    assert env.data.eq_active[env.weld_id] == 0
    env.reset()
    assert env.data.eq_active[env.weld_id] == 1
    assert env.release_time is None


def test_actual_torque_and_integrated_effort():
    env = BasketballTorqueEnv(TorqueConfig(torque_limits=(2., 3.)))
    env.reset()
    _, _, _, _, info = env.step([1, -1, -1])
    np.testing.assert_allclose(env.data.qfrc_actuator[env.vadr], [2, -3])
    assert info['torque_squared_integral'] == pytest.approx(.26)
    assert info['normalized_effort'] == pytest.approx(.04)
    assert info['absolute_work_j'] >= 0
    assert info['elapsed_time_s'] == pytest.approx(.02)
    assert info['elapsed_steps'] == 1


def test_hold_timeout_is_failure_not_free_zero_reward():
    env = BasketballTorqueEnv(TorqueConfig(episode_time=.04))
    env.reset()
    env.step([0, 0, -1])
    _, reward, term, trunc, info = env.step([0, 0, -1])
    assert trunc and not term and not info['is_success']
    assert info['termination_reason'] == 'no_release'
    assert reward < 0
    with pytest.raises(RuntimeError):
        env.step([0, 0, 1])


def test_passage_scores_when_center_reaches_plane():
    detector = HoopPassage(clearance=.09)
    center = np.array([1.25, 0, .9])
    assert detector.update(center + [0, 0, .01], center, center)
    assert detector.entered


@pytest.mark.parametrize('start,end', [
    ([1.25, 0, .8], [1.25, 0, .7]),  # Already below: never entered.
    ([1.25, 0, .8], [1.25, 0, 1.0]), # Upward crossing.
    ([1.5, 0, 1.0], [1.5, 0, .7]),   # Outside aperture.
])
def test_invalid_passages(start, end):
    detector = HoopPassage(.09)
    assert not detector.update(np.array(start), np.array(end), np.array([1.25, 0, .9]))


def test_fast_crossing_uses_interpolated_position():
    center = np.array([0., 0., 1.])
    detector = HoopPassage(.09)
    assert detector.update([-.2, 0., 1.25], [.2, 0., .75], center)
    detector = HoopPassage(.09)
    assert not detector.update([.25, 0., 1.25], [0., 0., .75], center)
    assert not detector.entered


def test_scoring_plane_includes_opening_corners():
    env = BasketballTorqueEnv(TorqueConfig(success_margin=.005))
    assert env.clearance == pytest.approx(.16 * np.cos(np.pi / 12) - .012)
    corner = env.target + [.146, 0, 0]
    assert env.passage.update(corner + [0, 0, .01], corner, env.target)
    outside = env.target + [.15, 0, 0]
    assert not env.passage.update(outside + [0, 0, .01], outside, env.target)


def test_seeded_targets_and_override_move_collision_geometry():
    env = BasketballTorqueEnv(TorqueConfig(target_x_range=(1., 1.5), target_z_range=(.8, 1.1)))
    obs, _ = env.reset(seed=42)
    first = env.target.copy()
    obs2, _ = env.reset(seed=42)
    np.testing.assert_array_equal(obs, obs2)
    np.testing.assert_array_equal(first, env.target)
    obs, _ = env.reset(options={'target': (1.4, 0, 1.)})
    np.testing.assert_allclose(env.data.xpos[env.target_id], [1.4, 0, 1.])
    np.testing.assert_allclose(obs[10:13], [1.4, 0, 1.])
    with pytest.raises(ValueError):
        env.reset(options={'target': (1.4, .5, 1.)})


@pytest.mark.parametrize('action', [[0, 0], [0, 0, np.nan], [0, np.inf, 1]])
def test_invalid_actions_do_not_advance_simulation(action):
    env = BasketballTorqueEnv()
    env.reset()
    with pytest.raises(ValueError):
        env.step(action)
    assert env.data.time == 0


def test_env_contract_and_finite_rollouts():
    env = BasketballTorqueEnv()
    check_env(env, skip_render_check=True)
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        for _ in range(110):
            obs, reward, term, trunc, info = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            if term or trunc:
                break
        assert term or trunc


def test_real_physics_drop_scores_at_rim_plane():
    env = BasketballTorqueEnv()
    env.reset()
    env.step([0, 0, 1])
    env.data.qpos[env.ball_qadr:env.ball_qadr+3] = env.target + [0, 0, .10]
    env.data.qvel[env.ball_vadr:env.ball_vadr+6] = [0, 0, -1, 0, 0, 0]
    mujoco.mj_forward(env.model, env.data)
    for _ in range(30):
        _, _, term, trunc, info = env.step([0, 0, -1])
        if term or trunc:
            break
    assert info['is_success']
    assert env.target[2] - env.ball_radius / 2 < env._ball_position()[2]
    assert env._ball_position()[2] <= env.target[2]
    assert info['success_time_s'] > 0


def test_released_ball_arm_contact_allows_play_to_continue():
    env = BasketballTorqueEnv()
    env.reset()
    _, _, terminated, truncated, _ = env.step([0, 0, 1])
    assert not terminated and not truncated
    link = env.model.body('link2').geomadr[0]
    env.data.qpos[env.ball_qadr:env.ball_qadr + 3] = env.data.geom_xpos[link] + [0, .06, 0]
    env.data.qvel[env.ball_vadr:env.ball_vadr + 6] = 0.
    mujoco.mj_forward(env.model, env.data)
    assert any({contact.geom1, contact.geom2} == {env.ball_geom, link}
               for contact in env.data.contact[:env.data.ncon])
    _, _, terminated, truncated, info = env.step([0, 0, -1])
    assert not terminated and not truncated
    assert info['termination_reason'] == 'running'


def test_costs_integrate_same_physical_duration_across_control_rates():
    results = []
    for dt in (.01, .02):
        env = BasketballTorqueEnv(TorqueConfig(control_dt=dt, torque_limits=(2., 3.)))
        env.reset()
        for _ in range(round(.04/dt)):
            _, _, term, trunc, info = env.step([.5, -1, -1])
            assert not term and not trunc
        results.append(info)
    assert results[0]['torque_squared_integral'] == pytest.approx(.4)
    assert results[1]['torque_squared_integral'] == pytest.approx(.4)
    assert results[0]['absolute_work_j'] == pytest.approx(results[1]['absolute_work_j'])
    assert results[0]['elapsed_steps'] == 4 and results[1]['elapsed_steps'] == 2


def test_cost_weights_change_reward_not_dynamics_or_metrics():
    baseline = BasketballTorqueEnv(TorqueConfig(time_weight=0., effort_weight=0.))
    efficient = BasketballTorqueEnv(TorqueConfig(time_weight=.1, effort_weight=.05))
    baseline.reset(seed=0)
    efficient.reset(seed=0)
    obs1, r1, _, _, i1 = baseline.step([.5, .5, -1])
    obs2, r2, _, _, i2 = efficient.step([.5, .5, -1])
    np.testing.assert_array_equal(obs1, obs2)
    assert r1 - r2 == pytest.approx(.0025)
    assert i1['torque_squared_integral'] == i2['torque_squared_integral']
    assert i1['absolute_work_j'] == i2['absolute_work_j']


@pytest.mark.parametrize('kwargs', [
    {'control_dt': .0001}, {'control_dt': .003}, {'episode_time': 0},
    {'torque_limits': (0, 1)}, {'time_weight': -1}, {'target': (1, 1, 1)},
    {'target_x_range': (2, 1)}, {'target_z_range': (.1, 1)},
    {'success_margin': -.2}, {'effort_weight': float('nan')},
])
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BasketballTorqueEnv(TorqueConfig(**kwargs))


def test_zero_torque_release_has_no_overlap_or_artificial_launch_impulse():
    env = BasketballTorqueEnv()
    env.reset()
    for contact in env.data.contact[:env.data.ncon]:
        assert env.ball_geom not in (contact.geom1, contact.geom2) or contact.dist >= 0
    start = env._ball_position().copy()
    env.step([0, 0, 1])
    np.testing.assert_allclose(env._ball_velocity(), [0, 0, -.1962], atol=1e-5)
    np.testing.assert_allclose(env._ball_position() - start, [0, 0, -.001962], atol=1e-6)


def test_split_costs_change_rewards_not_physics_and_use_step_deltas():
    configs = [(0., 0.), (.5, 0.), (0., .02), (.5, .02)]
    envs = [BasketballTorqueEnv(TorqueConfig(effort_weight=t, work_weight=w)) for t, w in configs]
    try:
        for env in envs:
            env.reset(seed=17)
        previous_c = previous_w = 0.
        for _ in range(5):
            results = [env.step([.7, -.4, -1]) for env in envs]
            base = results[0]
            c = base[4]['normalized_effort'] - previous_c
            w = base[4]['absolute_work_j'] - previous_w
            assert w > 0
            for (t_weight, w_weight), result in zip(configs, results):
                np.testing.assert_array_equal(result[0], base[0])
                assert result[1] == pytest.approx(base[1] - t_weight*c - w_weight*w)
                assert result[4]['work_cost'] == pytest.approx(w_weight*w)
                assert result[4]['effort_cost'] == pytest.approx(t_weight*c)
            previous_c = base[4]['normalized_effort']
            previous_w = base[4]['absolute_work_j']
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_work_weight_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        TorqueConfig(work_weight=value)


@pytest.mark.parametrize('mode, action_size, observation_size', [
    ('torque', 3, 16), ('position', 3, 16), ('dmp', 9, 26),
])
def test_control_modes_share_actuator_limits_and_work_cost(mode, action_size, observation_size):
    env = BasketballTorqueEnv(TorqueConfig(control_mode=mode, torque_limits=(.4, .3),
                                          effort_weight=.2, work_weight=.5))
    obs, _ = env.reset()
    assert obs.shape == (observation_size,)
    assert env.action_space.shape == (action_size,)
    action = np.ones(action_size)
    action[-1] = -1.
    obs, _, _, _, info = env.step(action)
    assert env.observation_space.contains(obs)
    np.testing.assert_array_less(np.abs(env.data.qfrc_actuator[env.vadr]), env.torque_limits + 1e-12)
    assert 0 < info['normalized_effort'] <= 2 * env.dt + 1e-12
    assert info['effort_cost'] == pytest.approx(.2 * info['normalized_effort'])
    assert info['absolute_work_j'] > 0
    assert info['work_cost'] == pytest.approx(.5 * info['absolute_work_j'])
    action[-1] = 1.
    assert env.step(action)[4]['released']


def test_dmp_reference_uses_first_action_weights_until_reset():
    env = BasketballTorqueEnv(TorqueConfig(control_mode='dmp'))
    initial, _ = env.reset()
    action = np.array([.5, 0., 0., 0., 0., 0., 0., 0., -1.])
    first, *_ = env.step(action)
    second, *_ = env.step(action)
    assert initial[16] < first[16] < second[16] < initial[16] + .7
    assert first[17] == pytest.approx(initial[17])
    assert first[18] > 0.
    reset, _ = env.reset()
    np.testing.assert_array_equal(initial, reset)
    action[2:5] = 1.
    shaped, *_ = env.step(action)
    assert shaped[16] > first[16]
    assert shaped[17] == pytest.approx(first[17])
    np.testing.assert_array_equal(shaped[20:23], np.ones(3))
    action[2:5] = -1.
    latched, *_ = env.step(action)
    np.testing.assert_array_equal(latched[20:23], np.ones(3))
    env.reset()
    action[2:5] = 0.
    repeated, *_ = env.step(action)
    np.testing.assert_array_equal(first, repeated)


def test_scheduled_release_uses_first_action_only_and_resets():
    env = BasketballTorqueEnv(TorqueConfig(control_mode='dmp', release_mode='scheduled'))
    obs, _ = env.reset()
    assert obs.shape == (27,) and obs[-1] == -1
    action = np.zeros(9)
    action[-1] = -0.5
    obs, _, _, _, info = env.step(action)
    assert not info['released']
    assert env.scheduled_release_step == 25
    assert obs[-1] == pytest.approx(.48)
    action[-1] = 1.
    for _ in range(24):
        assert not env.step(action)[4]['released']
    assert env.step(action)[4]['release_time_s'] == pytest.approx(.5)
    assert env.reset()[0][-1] == -1
    action[-1] = -1.
    assert env.step(action)[4]['release_time_s'] == 0.


@pytest.mark.parametrize('mode, action_size', [('torque', 2), ('position', 2), ('dmp', 8)])
def test_instant_hit_releases_without_policy_signal(mode, action_size):
    env = BasketballTorqueEnv(TorqueConfig(control_mode=mode, release_rule='instant_hit'))
    env.reset()
    assert env.action_space.shape == (action_size,)
    assert env.step(np.zeros(action_size))[4]['release_time_s'] == 0.


@pytest.mark.parametrize('rule, expect_termination', [('direct', True), ('free', False)])
def test_release_rule_classifies_real_arm_contact(rule, expect_termination):
    env = BasketballTorqueEnv(TorqueConfig(release_rule=rule))
    env.reset()
    env.step([0, 0, 1])
    link = env.model.body('link2').geomadr[0]
    env.data.qpos[env.ball_qadr:env.ball_qadr + 3] = env.data.geom_xpos[link] + [0, .06, 0]
    env.data.qvel[env.ball_vadr:env.ball_vadr + 6] = 0.
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, truncated, info = env.step([0, 0, -1])
    assert terminated is expect_termination and not truncated
    assert info['first_post_release_arm_contact_s'] is not None
    assert info['termination_reason'] == ('arm_contact' if expect_termination else 'running')


@pytest.mark.parametrize('arm_contact', [False, True])
def test_instant_hit_scores_only_after_arm_contact(arm_contact):
    env = BasketballTorqueEnv(TorqueConfig(release_rule='instant_hit'))
    env.reset()
    env.step([0, 0])
    if arm_contact:
        env.first_arm_contact_time = env.data.time
    env.data.qpos[env.ball_qadr:env.ball_qadr + 3] = env.target + [0, 0, .01]
    env.data.qvel[env.ball_vadr:env.ball_vadr + 6] = [0, 0, -1., 0, 0, 0]
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, truncated, info = env.step([0, 0])
    assert terminated is arm_contact and not truncated
    assert info['is_success'] is arm_contact


@pytest.mark.parametrize('mode', ['minimum', 'descending'])
def test_flight_distance_reward_is_terminal_and_tracks_release(mode):
    env = BasketballTorqueEnv(TorqueConfig(distance_mode=mode, distance_weight=5.))
    try:
        env.reset(seed=42)
        _, _, _, _, held = env.step([0, 0, -1])
        assert held['flight_min_distance'] is None
        assert held['distance_reward'] == 0
        while True:
            _, _, terminated, truncated, info = env.step([0, 0, 1])
            if terminated or truncated:
                break
            assert info['distance_reward'] == 0
        key = 'flight_min_distance' if mode == 'minimum' else 'descending_min_distance'
        closest = info[key]
        assert info['flight_min_distance'] is not None
        expected = 0. if closest is None else 5. * max(0., 1. - closest)
        assert info['distance_reward'] == pytest.approx(expected)
    finally:
        env.close()


def test_torque_normalization_uses_reference_even_at_larger_cap():
    env = BasketballTorqueEnv(TorqueConfig(torque_limits=(16., 10.),
                                           torque_normalization_limits=(8., 5.)))
    try:
        env.reset(seed=42)
        _, _, _, _, info = env.step([1, -1, -1])
        assert info['normalized_effort'] == pytest.approx(8 * env.dt)
        assert info['torque_saturation_fraction'] == 1.
    finally:
        env.close()
