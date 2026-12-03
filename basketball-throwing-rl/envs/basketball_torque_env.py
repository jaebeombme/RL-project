"""Basketball control modes with shared hoop scoring and actuator costs."""
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .basketball_throw_env import BasketballThrowEnv

CONTROL_MODES = ('torque', 'position', 'dmp')
RELEASE_MODES = ('step', 'scheduled')
RELEASE_RULES = ('direct', 'instant_hit', 'free')
POSITION_SCALE = 1.4  # rad, matching the legacy position policy
POSITION_GAINS = np.array([35., 30.])
DMP_DURATION = .6  # s
DMP_PHASE_DECAY = 4.
DMP_CENTERS = np.exp(-DMP_PHASE_DECAY * np.linspace(0., 1., 3))
DMP_WIDTHS = 1. / np.square(np.diff(DMP_CENTERS)[[0, 1, 1]])


@dataclass
class TorqueConfig:
    episode_time: float = 2.0
    control_dt: float = 0.02
    target: tuple = (1.25, 0.0, 0.90)
    target_x_range: tuple | None = None
    target_z_range: tuple | None = None
    torque_limits: tuple = (8.0, 5.0)  # N m; simulation settings, not hardware ratings
    success_margin: float = 0.0  # Accepted for older run configs.
    success_reward: float = 10.0
    failure_penalty: float = 5.0
    distance_weight: float = 5.0
    time_weight: float = 0.0
    effort_weight: float = 0.05
    work_weight: float = 0.0  # reward penalty per joule of absolute mechanical work
    control_mode: str = 'torque'
    release_mode: str = 'step'
    release_rule: str = 'free'
    distance_mode: str = 'minimum'
    torque_normalization_limits: tuple | None = None

    def __post_init__(self):
        if self.control_mode not in CONTROL_MODES:
            raise ValueError(f'control_mode must be one of {CONTROL_MODES}')
        if self.release_mode not in RELEASE_MODES:
            raise ValueError(f'release_mode must be one of {RELEASE_MODES}')
        if self.release_rule not in RELEASE_RULES:
            raise ValueError(f'release_rule must be one of {RELEASE_RULES}')
        if self.release_rule == 'instant_hit' and self.release_mode != 'step':
            raise ValueError('instant_hit uses automatic release at episode start')
        for name in ('episode_time', 'control_dt', 'success_reward', 'failure_penalty'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('success_margin', 'distance_weight', 'time_weight', 'effort_weight', 'work_weight'):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.distance_mode not in ('progress', 'minimum', 'descending'):
            raise ValueError('unknown distance_mode')
        for name in ('torque_limits', 'torque_normalization_limits'):
            value = getattr(self, name)
            if name == 'torque_normalization_limits' and value is None:
                continue
            limits = np.asarray(value, dtype=float)
            if limits.shape != (2,) or not np.all(np.isfinite(limits)) or np.any(limits <= 0):
                raise ValueError(f'{name} must contain two positive finite values')
        self.validate_target(self.target)
        for name in ('target_x_range', 'target_z_range'):
            bounds = getattr(self, name)
            if bounds is not None:
                values = np.asarray(bounds, dtype=float)
                if values.shape != (2,) or not np.all(np.isfinite(values)) or values[0] > values[1]:
                    raise ValueError(f'{name} must be finite ordered bounds')
                for value in values:
                    target = list(self.target)
                    target[0 if name == 'target_x_range' else 2] = value
                    self.validate_target(target)

    @staticmethod
    def validate_target(target):
        target = np.asarray(target, dtype=float)
        if (target.shape != (3,) or not np.all(np.isfinite(target))
                or abs(target[1]) > 1e-9 or not .9 <= target[0] <= 3.
                or not .3 <= target[2] <= 2.):
            raise ValueError('target must be planar (y=0), x in [0.9, 3], z in [0.3, 2]')
        return target.copy()


class HoopPassage:
    """Detect a downward crossing inside the rim opening."""

    _angles = np.arange(12) * (np.pi / 6)
    edge_normals = np.column_stack((np.cos(_angles + np.pi / 12),
                                    np.sin(_angles + np.pi / 12)))

    def __init__(self, clearance):
        self.clearance = clearance
        self.entered = False

    def update(self, prev, curr, center):
        prev, curr = np.asarray(prev) - center, np.asarray(curr) - center
        if not (prev[2] > 0 >= curr[2]):
            return False
        fraction = prev[2] / (prev[2] - curr[2])
        crossing = prev[:2] + fraction * (curr[:2] - prev[:2])
        self.entered = bool(np.all(self.edge_normals @ crossing <= self.clearance))
        return self.entered


class BasketballTorqueEnv(BasketballThrowEnv):
    """Actions end with a release signal (>0 means let go).

    DMP takes two joint goals, three forcing weights per joint, and release.
    It adds its reference position, velocity, and latched weights to the observation.
    """
    def __init__(self, config=None, render_mode=None):
        cfg = config or TorqueConfig()
        super().__init__(config=cfg, render_mode=render_mode,
                         xml_path=Path(__file__).resolve().parents[1] / 'assets' / 'planar_torque.xml')
        h = self.model.opt.timestep
        if not np.isclose(self.dt, cfg.control_dt, atol=1e-10, rtol=0):
            raise ValueError('control_dt must be a positive multiple of physics timestep')
        if not np.isclose(cfg.episode_time / h, round(cfg.episode_time / h)):
            raise ValueError('episode_time must be a multiple of physics timestep')
        self.max_physics_steps = round(cfg.episode_time / h)
        self.torque_limits = np.asarray(cfg.torque_limits, dtype=float)
        self.torque_normalization_limits = (
            self.torque_limits if cfg.torque_normalization_limits is None
            else np.asarray(cfg.torque_normalization_limits, dtype=float))
        self.saturation_limits = .99 * self.torque_limits
        self.model.actuator_ctrlrange[:] = np.column_stack((-self.torque_limits, self.torque_limits))
        self.ball_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'ball_geom')
        arm_bodies = {self.model.body(name).id for name in ('base', 'link1', 'link2')}
        self.arm_geoms = {i for i, body in enumerate(self.model.geom_bodyid) if body in arm_bodies}
        self.floor_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
        rim_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'rim_00')
        self.ball_radius = float(self.model.geom_size[self.ball_geom, 0])
        self.rim_radius = float(self.model.geom_size[rim_geom, 0])
        # The rim opening is the dodecagon inset by the tube radius.
        self.clearance = .16 * np.cos(np.pi / 12) - self.rim_radius
        dmp = cfg.control_mode == 'dmp'
        action_size = (8 if dmp else 2) + int(cfg.release_rule != 'instant_hit')
        self.action_space = spaces.Box(-1., 1., (action_size,), dtype=np.float32)
        observation_size = (26 if dmp else 16) + int(cfg.release_mode == 'scheduled')
        self.observation_space = spaces.Box(-np.inf, np.inf, (observation_size,), dtype=np.float32)
        self.joint_limits = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        self.reference_position = np.zeros(2)
        self.reference_velocity = np.zeros(2)
        self.dmp_weights = np.zeros((2, 3))
        self._done = True
        self.passage = HoopPassage(self.clearance)
        self.physics_steps = 0
        self.release_time = None
        self.first_arm_contact_time = None
        self.scheduled_release_step = None
        self.success_time = None
        self.effort = self.normalized_effort = self.work = 0.

    def _obs(self):
        parts = (
            self.data.qpos[self.qadr], self.data.qvel[self.vadr],
            self._ball_position(), self._ball_velocity(), self.target,
            [float(self.released), float(self.passage.entered),
             max(0., self.cfg.episode_time - self.data.time)],
        )
        if self.cfg.control_mode == 'dmp':
            parts += (self.reference_position, self.reference_velocity, self.dmp_weights.ravel())
        if self.cfg.release_mode == 'scheduled':
            countdown = (-1. if self.scheduled_release_step is None
                         else max(0, self.scheduled_release_step - self.step_count) * self.dt)
            parts += ([countdown],)
        return np.concatenate(parts).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        target = np.asarray(self.cfg.target, dtype=float).copy()
        if options and 'target' in options:
            target = TorqueConfig.validate_target(options['target'])
        else:
            for index, bounds in ((0, self.cfg.target_x_range), (2, self.cfg.target_z_range)):
                if bounds is not None:
                    target[index] = self.np_random.uniform(*bounds)
        self.target = target
        self.passage = HoopPassage(self.clearance)
        # Reuse joint placement, then match the torque model's weld transform.
        # Its offset includes a gap so release cannot inject overlap energy.
        super().reset(seed=None)
        link2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'link2')
        offset = self.model.eq_data[self.weld_id, 3:6]
        self.data.qpos[self.ball_qadr:self.ball_qadr + 3] = (
            self.data.xpos[link2] + self.data.xmat[link2].reshape(3, 3) @ offset)
        self.data.qpos[self.ball_qadr + 3:self.ball_qadr + 7] = self.data.xquat[link2]
        self.data.ctrl[:] = 0.
        mujoco.mj_forward(self.model, self.data)
        self.starting_position = self.data.qpos[self.qadr].copy()
        self.reference_position[:] = self.starting_position
        self.reference_velocity[:] = 0.
        self.dmp_weights.fill(0.)
        self.physics_steps = 0
        self.release_time = self.success_time = None
        self.first_arm_contact_time = None
        self.scheduled_release_step = None
        self.effort = self.normalized_effort = self.work = 0.
        self.best_dist = float(np.linalg.norm(self._ball_position() - self.target))
        self.flight_min = self.descending_min = None
        self.saturated_steps = 0
        self._done = False
        return self._obs(), self._info(False, 'running')

    def _info(self, success, reason):
        return {
            'is_success': bool(success), 'released': self.released,
            'hoop_entered': self.passage.entered, 'termination_reason': reason,
            'target': self.target.copy(), 'distance': float(np.linalg.norm(self._ball_position() - self.target)),
            'flight_min_distance': self.flight_min, 'descending_min_distance': self.descending_min,
            'torque_saturation_fraction': self.saturated_steps / max(self.physics_steps, 1),
            'best_distance': self.best_dist, 'elapsed_steps': self.step_count,
            'elapsed_time_s': float(self.data.time), 'release_time_s': self.release_time,
            'success_time_s': self.success_time,
            'first_post_release_arm_contact_s': self.first_arm_contact_time,
            'torque_squared_integral': self.effort,
            'normalized_effort': self.normalized_effort, 'absolute_work_j': self.work,
        }

    def _floor_contact(self):
        return any({int(c.geom1), int(c.geom2)} == {self.ball_geom, self.floor_geom}
                   for c in self.data.contact[:self.data.ncon])

    def _record_arm_contact(self):
        if self.first_arm_contact_time is None and any(
                (c.geom1 == self.ball_geom and c.geom2 in self.arm_geoms)
                or (c.geom2 == self.ball_geom and c.geom1 in self.arm_geoms)
                for c in self.data.contact[:self.data.ncon]):
            self.first_arm_contact_time = float(self.data.time)

    def _tracking_torque(self, goal, timestep):
        position = self.data.qpos[self.qadr]
        if self.cfg.control_mode == 'position':
            return POSITION_GAINS * (goal - position)

        # Exact solution of the canonical system with initial phase 1.
        phase = np.exp(-DMP_PHASE_DECAY * self.data.time / DMP_DURATION)
        bases = np.exp(-DMP_WIDTHS * np.square(phase - DMP_CENTERS))
        forcing = 36 * (self.dmp_weights @ bases) / bases.sum() * phase * (goal - self.starting_position)
        acceleration = (36 * (goal - self.reference_position)
                        - 12 * DMP_DURATION * self.reference_velocity + forcing) / DMP_DURATION**2
        self.reference_velocity += timestep * acceleration
        self.reference_position += timestep * self.reference_velocity
        clipped = np.clip(self.reference_position, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.reference_velocity[clipped != self.reference_position] = 0.
        self.reference_position = clipped
        return (POSITION_GAINS * (self.reference_position - position)
                + .5 * (self.reference_velocity - self.data.qvel[self.vadr]))

    def _record_flight_distance(self, position, distance):
        if self.flight_min is None or distance < self.flight_min:
            self.flight_min = distance
        if position[2] >= self.target[2] and self.data.qvel[self.ball_vadr + 2] < 0:
            if self.descending_min is None or distance < self.descending_min:
                self.descending_min = distance

    def step(self, action):
        if self._done:
            raise RuntimeError('reset() is required before stepping a completed episode')
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.all(np.isfinite(action)):
            raise ValueError(f'action must contain {self.action_space.shape[0]} finite numbers')
        action = np.clip(action, -1., 1.)
        direct_torque = self.cfg.control_mode == 'torque'
        if direct_torque:
            self.data.ctrl[:] = action[:2] * self.torque_limits
        else:
            goal = np.clip(self.starting_position + POSITION_SCALE * action[:2],
                           self.joint_limits[:, 0], self.joint_limits[:, 1])
            if self.cfg.control_mode == 'dmp' and self.physics_steps == 0:
                self.dmp_weights[:] = action[2:8].reshape(2, 3)
        release_now = self.cfg.release_rule == 'instant_hit' or action[-1] > 0
        if self.cfg.release_mode == 'scheduled':
            if self.scheduled_release_step is None:
                last_step = (self.max_physics_steps - 1) // self.frame_skip
                self.scheduled_release_step = round((action[-1] + 1) * .5 * last_step)
            release_now = self.step_count >= self.scheduled_release_step
        if not self.released and release_now:
            self.released = True
            self.release_time = float(self.data.time)
            self.data.eq_active[self.weld_id] = 0
            position = self._ball_position()
            self._record_flight_distance(position, float(np.linalg.norm(position - self.target)))
            self._record_arm_contact()
        start_time = self.data.time
        start_effort = self.normalized_effort
        start_work = self.work
        prev = self._ball_position()
        initial_distance = (float(np.linalg.norm(prev - self.target))
                            if self.cfg.distance_mode == 'progress' and self.released else None)
        success, reason = False, 'running'
        h = self.model.opt.timestep
        for _ in range(min(self.frame_skip, self.max_physics_steps - self.physics_steps)):
            if not direct_torque:
                torque = self._tracking_torque(goal, h)
                self.data.ctrl[:] = np.clip(torque, -self.torque_limits, self.torque_limits)
            # Refresh derived state before measuring actual actuator torque/velocity.
            mujoco.mj_forward(self.model, self.data)
            tau = self.data.qfrc_actuator[self.vadr].copy()
            velocity = self.data.qvel[self.vadr].copy()
            self.effort += float(tau @ tau) * h
            self.normalized_effort += float(np.sum((tau / self.torque_normalization_limits) ** 2)) * h
            self.saturated_steps += int(abs(tau[0]) >= self.saturation_limits[0]
                                        or abs(tau[1]) >= self.saturation_limits[1])
            self.work += float(np.sum(np.abs(tau * velocity))) * h
            mujoco.mj_step(self.model, self.data)
            self.physics_steps += 1
            # mj_step integrates qpos; derived xpos must correspond to the new qpos.
            mujoco.mj_forward(self.model, self.data)
            curr = self._ball_position()
            if self.released:
                self._record_arm_contact()
                distance = float(np.linalg.norm(curr - self.target))
                self.best_dist = min(self.best_dist, distance)
                self._record_flight_distance(curr, distance)
                if self.cfg.release_rule == 'direct' and self.first_arm_contact_time is not None:
                    reason = 'arm_contact'
                else:
                    score_allowed = (self.cfg.release_rule != 'instant_hit'
                                     or self.first_arm_contact_time is not None)
                    success = self.passage.update(prev, curr, self.target) and score_allowed
            if reason == 'arm_contact':
                break
            if success:
                self.success_time = float(self.data.time)
                reason = 'success'
            elif self._floor_contact() or curr[2] <= self.ball_radius:
                reason = 'floor'
            elif curr[0] < -1.5 or curr[0] > 3.5 or abs(curr[1]) > 1.:
                reason = 'out_of_bounds'
            prev = curr
            if reason != 'running':
                break
        self.step_count += 1
        terminated = reason != 'running'
        truncated = not terminated and self.physics_steps >= self.max_physics_steps
        if truncated:
            reason = 'timeout' if self.released else 'no_release'
        self._done = terminated or truncated
        distance_reward = 0.
        if initial_distance is not None:
            distance_reward = self.cfg.distance_weight * (
                initial_distance - float(np.linalg.norm(prev - self.target)))
        elif self._done and self.cfg.distance_mode != 'progress':
            closest = self.flight_min if self.cfg.distance_mode == 'minimum' else self.descending_min
            distance_reward = (self.cfg.distance_weight * max(0., 1. - closest)
                               if closest is not None else 0.)
        time_cost = self.cfg.time_weight * (self.data.time - start_time)
        effort_cost = self.cfg.effort_weight * (self.normalized_effort - start_effort)
        work_cost = self.cfg.work_weight * (self.work - start_work)
        terminal_reward = self.cfg.success_reward if success else (-self.cfg.failure_penalty if self._done else 0.)
        reward = distance_reward + terminal_reward - time_cost - effort_cost - work_cost
        info = self._info(success, reason)
        info.update(distance_reward=distance_reward, time_cost=time_cost,
                    effort_cost=effort_cost, work_cost=work_cost, terminal_reward=terminal_reward)
        return self._obs(), float(reward), bool(terminated), bool(truncated), info
