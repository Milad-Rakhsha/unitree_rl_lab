"""Run 1 bipedal task with per-episode terrain selection and a shallow RFT bed."""

import csv
import math
import torch

from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion.robots.go2 import bipedal_mdp as mdp
from unitree_rl_lab.tasks.locomotion.robots.go2.bipedal_scc_env import BipedalSCCEnv
from unitree_rl_lab.tasks.locomotion.robots.go2.bipedal_scc_env_cfg import (
    BipedalRoughSCCEnvCfg,
    BipedalSCCRunnerCfg,
)

from .bed import BedCfg, MixedKamino, SandContacts
from .common import STEPS, MixedTerrainMixin
from .substrate import MixedTerrain

DOMAINS = ("flat", "run1", "sand", "buried")


@configclass
class Schedule:
    # Probabilities at reset, ordered as in DOMAINS. Run 1 includes its own flat tiles.
    weights: tuple = (
        (0.60, 0.30, 0.10, 0.00),
        (0.25, 0.40, 0.35, 0.00),
        (0.10, 0.45, 0.30, 0.15),
        (0.00, 0.50, 0.30, 0.20),
    )
    milestones: tuple = (1000, 4000, 8000)
    initial_stage: int = 1
    check_interval: int = 100
    min_episodes: int = 64
    completion: float = 0.75
    tracking: float = 0.60
    alignment: float = 0.70
    sand_height_rmse_m: float = 0.12
    initial_max_depth: float = 0.025
    stronger_fraction: float = 0.5


def promote(cfg, stage, start, update, rows):
    # Totals cover only completed episodes from this stage. A long survival in a
    # four-legged pose must not qualify as successful rear-leg balance.
    rules = cfg.schedule
    if stage == 4 or update < rules.milestones[stage - 1]:
        return stage
    if stage == 2 and update - start < cfg.bed.ramp_updates:
        return stage
    if stage == 3 and update - start < 1000:
        return stage
    for i, (p, row) in enumerate(zip(rules.weights[stage - 1], rows, strict=True)):
        if not p:
            continue
        n, finished, tracking, alignment, seconds, squared_error, _ = row
        if not all(map(math.isfinite, row)) or n < rules.min_episodes or seconds <= 0:
            return stage
        if finished < n * rules.completion or tracking < n * rules.tracking or alignment < n * rules.alignment:
            return stage
        if i >= 2 and squared_error > rules.sand_height_rmse_m**2 * seconds:
            return stage
    return stage + 1


def height_cost(env, target_height):
    return mdp.base_height_l2(env, target_height + env.bed_height)


def clearance(env, asset_cfg, target_height, std, tanh_mult, command_name):
    return mdp.feet_clearance_reward(
        env, asset_cfg, target_height + env.bed_height[:, None], std, tanh_mult, command_name
    )


def low(env, minimum_height):
    return env.scene["robot"].data.root_pos_w.torch[:, 2] - env.bed_height < minimum_height


def orientation(env, desired_gravity, max_angle_to_target, falling_vel_threshold):
    falling = mdp.bad_bipedal_orientation(env, desired_gravity, max_angle_to_target, falling_vel_threshold)
    settling = (env.bed_height > 0) & (env.episode_length_buf * env.step_dt <= env.cfg.bed.startup_grace_s)
    return falling & ~settling


class MixedBiped(MixedTerrainMixin, BipedalSCCEnv):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        assert self.observation_manager.group_obs_dim["critic"] == (60,)
        assert self.sim.backend_manager.backend.solver._config.scc.inequality_sweeps_per_iteration == 10
        self._init_terrain(
            ("alignment", "height_rmse_m", "steps", "strong_fraction", "active", "mean_surface_m", "level")
        )
        self.rigid_origins = self.scene.env_origins.clone()
        self.spawn_stage = torch.zeros_like(self.domain)
        self.stats = torch.zeros((4, 7), device=self.device)
        self.track_max = self.reward_manager.get_term_cfg("track_lin_vel_xy").weight * self.max_episode_length_s
        self.align_max = self.reward_manager.get_term_cfg("orientation_align").weight * self.max_episode_length_s
        self.height_weight = self.reward_manager.get_term_cfg("base_height").weight
        assert self.height_weight < 0

    def _record(self, ids):
        # Exclude the last episodes of the previous distribution after a stage change.
        ids = ids[self.spawn_stage[ids] == self.stage]
        rewards = self.reward_manager._episode_sums
        seconds = self.episode_length_buf[ids].float() * self.step_dt
        self.stats.index_add_(
            0,
            self.domain[ids],
            torch.stack(
                (
                    torch.ones_like(seconds),
                    (~self.reset_terminated[ids]).float(),
                    rewards["track_lin_vel_xy"][ids] / self.track_max,
                    rewards["orientation_align"][ids] / self.align_max,
                    seconds,
                    rewards["base_height"][ids] / self.height_weight,
                    self.stronger[ids].float(),
                ),
                dim=1,
            ),
        )

    def _reset_idx(self, env_ids):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids
        if self.common_step_counter > 0:
            self._record(ids)
        level = self._sample_terrain(ids, self.rigid_origins[ids])
        self.spawn_stage[ids] = self.stage
        super()._reset_idx(env_ids)
        self.extras["log"].update({"Mixed/stage": float(self.stage), "Mixed/material_level": level})

    def _check_stage(self):
        update = self.common_step_counter // STEPS
        rows = self.stats.tolist()
        self.stats.zero_()
        current, level = self.stage, self.level()
        self.stage = promote(self.cfg, current, self.stage_start, update, rows)
        if current != self.stage:
            self.stage_start = update
        active, depths = self._domain_stats()
        print(f"Bipedal curriculum at {update} updates, stage {current} -> {self.stage}, live worlds {active}")
        if self.csv_path:
            with self.csv_path.open("a", newline="") as f:
                for i, (n, done, v, upright, sec, err, high) in enumerate(rows):
                    metrics = (
                        (
                            done / n,
                            v / n,
                            upright / n,
                            math.sqrt(max(0.0, err / sec)),
                            sec / n / self.step_dt,
                            high / n,
                        )
                        if n and sec
                        else ()
                    )
                    vals = [round(m, 6) for m in metrics] if metrics else [""] * 6
                    csv.writer(f).writerow(
                        (
                            update,
                            current,
                            self.stage,
                            DOMAINS[i],
                            int(n),
                            *vals,
                            active[i],
                            round(depths[i], 7),
                            round(level, 5),
                        )
                    )


@configclass
class MixedCfg(BipedalRoughSCCEnvCfg):
    class_type = MixedBiped
    schedule: Schedule = Schedule()
    bed: BedCfg = BedCfg(rigid_fraction=0.0, firm_fraction=1 / 3, ramp_updates=3000)

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.class_type = MixedTerrain
        self.sim.physics.solver_cfg.class_type = MixedKamino
        self.scene.contact_forces.class_type = SandContacts
        self.rewards.base_height.func = height_cost
        self.rewards.rear_feet_clearance.func = clearance
        self.terminations.base_too_low.func = low
        self.terminations.bad_orientation.func = orientation


@configclass
class MixedRunnerCfg(BipedalSCCRunnerCfg):
    experiment_name = "unitree_go2_bipedal_walk_scc_mixed"
