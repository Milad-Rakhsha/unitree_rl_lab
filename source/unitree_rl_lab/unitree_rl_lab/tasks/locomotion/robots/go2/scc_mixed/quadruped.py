"""Reconstruct the Go2 rough velocity task for the SCC solver and shallow granular beds."""

import csv
import torch
from copy import deepcopy
from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass

from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.robots.go2.bipedal_scc_env_cfg import (
    BipedalRoughSCCEnvCfg,
    BipedalSCCRunnerCfg,
    RobotSceneCfg,
)
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

from .bed import BedCfg, MixedKamino, SandContacts
from .common import STEPS, MixedTerrainMixin
from .substrate import MixedTerrain
from .terms import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)


def joints(legs):
    return [f"{leg}_{part}_joint" for leg in legs for part in ("hip", "thigh", "calf")]


class Quadruped(ManagerBasedRLEnv):
    """Check solver and deployed policy compatibility before collecting any samples."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        solver = self.sim.backend_manager.backend.solver
        fd = solver._solver_kamino.solver_fd
        assert fd._use_schur_complement and fd._max_alternating_iterations == 4
        assert solver._config.scc.inequality_sweeps_per_iteration == 10
        dims = self.observation_manager.group_obs_dim
        print("Quadruped SCC Schur 4 x 10", dims, "contacts/world", max(solver.world_contact_capacity))
        assert dims["policy"] == (45,) and dims["critic"] == (247,)
        assert self.action_manager.total_action_dim == 12
        order = joints(("FL", "FR", "RL", "RR"))
        assert self.scene["robot"].joint_names == order
        assert self.action_manager.get_term("JointPositionAction").action_names == order
        sensor = self.scene.sensors["contact_forces"]
        assert {s + "_foot" for s in ("FL", "FR", "RL", "RR")} <= set(sensor.sensor_names)
        if cfg.log_dir and not (Path(cfg.log_dir) / "params/deploy.yaml").exists():
            motor = cfg.scene.robot.actuators["GO2HV"]
            export_deploy_cfg(
                self,
                cfg.log_dir,
                joint_sdk_names=joints(("FR", "FL", "RR", "RL")),
                nominal_gains=(motor.stiffness, motor.damping),
            )

    def step(self, action):
        result = super().step(action)
        if self.common_step_counter == 24 or self.common_step_counter % 2400 == 0:
            self.sim.backend_manager.backend.solver.check_contact_capacity()
        return result


@configclass
class Scene(RobotSceneCfg):
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )


@configclass
class Curriculum:
    lin_vel_cmd_levels = CurrTerm(func=mdp.lin_vel_cmd_levels)
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class RoughCfg(ManagerBasedRLEnvCfg):
    class_type = Quadruped
    decimation = 4
    episode_length_s = 20.0
    sim = deepcopy(BipedalRoughSCCEnvCfg().sim)
    scene: Scene = Scene(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: Curriculum = Curriculum()

    def __post_init__(self):
        terrain = self.scene.terrain
        terrain.physics_material.static_friction = 1.0
        self.sim.physics_material = terrain.physics_material
        terrain.terrain_generator = gen = deepcopy(ROUGH_TERRAINS_CFG)
        terrain.max_init_terrain_level = 5
        gen.curriculum = True
        gen.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        gen.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        gen.sub_terrains["random_rough"].noise_step = 0.01

    def play_mode(self):
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


DOMAINS = ("flat", "rough", "sand", "buried")


@configclass
class Schedule:
    # Relative probabilities for resetting worlds, in DOMAINS order.
    weights: tuple = (
        (0.70, 0.10, 0.20, 0.0),
        (0.25, 0.35, 0.40, 0.0),
        (0.10, 0.35, 0.35, 0.20),
        (0.10, 0.30, 0.20, 0.40),
    )
    check_interval: int = 100
    milestones: tuple = (800, 3000, 7500)
    min_episodes: int = 64
    completion: float = 0.75
    tracking: float = 0.60
    initial_max_depth: float = 0.025
    initial_strength: float = 1.3
    stronger_fraction: float = 0.5
    initial_stage: int = 1


def advance(schedule, stage, update, records):
    """Require every active terrain to meet its own gate, including dry controls."""
    if stage == len(schedule.weights) or update < schedule.milestones[stage - 1]:
        return stage
    for probability, (n, complete, tracking, *_) in zip(schedule.weights[stage - 1], records, strict=True):
        if probability and (
            n < schedule.min_episodes or complete < n * schedule.completion or tracking < n * schedule.tracking
        ):
            return stage
    return stage + 1


class MixedQuadruped(MixedTerrainMixin, Quadruped):
    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        self._init_terrain(("steps", "strong_fraction", "active", "mean_surface_m"))
        self.stats = torch.zeros((4, 5), device=self.device)
        self.tracking_max = self.reward_manager.get_term_cfg("track_lin_vel_xy").weight * self.max_episode_length_s

    def _record_episodes(self, ids):
        group = self.domain[ids]
        complete = (~self.reset_terminated[ids]).float()
        tracking = self.reward_manager._episode_sums["track_lin_vel_xy"][ids] / self.tracking_max
        lengths = self.episode_length_buf[ids].float()
        self.stats.index_add_(
            0,
            group,
            torch.stack((torch.ones_like(tracking), complete, tracking, lengths, self.stronger[ids].float()), dim=1),
        )
        # Only distance walked on the original rough grid updates its difficulty.
        mdp.terrain_levels_vel(self, ids[group == 1])

    def _reset_idx(self, env_ids):
        ids = torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice) else env_ids
        if self.common_step_counter > 0:
            self._record_episodes(ids)
        terrain = self.scene.terrain
        if self.stage == 1:
            terrain.terrain_levels[ids] = terrain.terrain_levels[ids].clamp_max(1)
        rough = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]
        level = self._sample_terrain(ids, rough, self.cfg.schedule.initial_strength)
        super()._reset_idx(env_ids)
        self.extras["log"].update({"Mixed/stage": float(self.stage), "Mixed/material_level": level})

    def _check_stage(self):
        update = self.common_step_counter // STEPS
        records = self.stats.tolist()
        self.stats.zero_()
        stage = self.stage
        self.stage = advance(self.cfg.schedule, stage, update, records)
        if stage == 2 and update - self.stage_start < self.cfg.bed.ramp_updates:
            self.stage = stage
        if stage != self.stage:
            self.stage_start = update
        active, means = self._domain_stats()
        print(f"Mixed curriculum after {update} updates, stage {stage} -> {self.stage}, live worlds {active}")
        if self.csv_path:
            with self.csv_path.open("a", newline="") as f:
                for i, (n, *values) in enumerate(records):
                    csv.writer(f).writerow(
                        (
                            update,
                            stage,
                            self.stage,
                            DOMAINS[i],
                            int(n),
                            *(round(v / n, 6) if n else "" for v in values),
                            active[i],
                            round(means[i], 7),
                        )
                    )


@configclass
class MixedCfg(RoughCfg):
    class_type = MixedQuadruped
    schedule: Schedule = Schedule()
    bed: BedCfg = BedCfg(rigid_fraction=0.0, firm_fraction=1 / 3, ramp_updates=2200)

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.class_type = MixedTerrain
        self.scene.terrain.max_init_terrain_level = 1
        self.curriculum.terrain_levels = None
        self.sim.physics.solver_cfg.class_type = MixedKamino
        self.scene.contact_forces.class_type = SandContacts


@configclass
class MixedRunnerCfg(BipedalSCCRunnerCfg):
    experiment_name = "unitree_go2_velocity_scc_mixed"
