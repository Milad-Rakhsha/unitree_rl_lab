"""Go2 rear-leg walking on the Unitree mixed terrain with Newton Kamino SCC."""

import math

from isaaclab_newton.physics import (
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2RoughPPORunnerCfg,
)

from unitree_rl_lab.assets.robots.unitree_actuators import UnitreeActuatorCfg_Go2HV
from unitree_rl_lab.tasks.locomotion import mdp

from . import bipedal_mdp
from .bipedal_scc_env import BipedalSCCEnv


@configclass
class SchurSCCCfg(KaminoSCCCfg):
    """Pass Newton's explicit Schur selection through Isaac Lab's SCC adapter."""

    use_schur_complement: bool = True
    max_alternating_iterations: int = 4
    inequality_sweeps_per_iteration: int = 10
    bilateral_solver_type: str = "LLTBRCM"


@configclass
class Go2SCCSolverCfg(KaminoSCCSolverCfg):
    """Use the same per-world capacity for Newton's collision pipeline and Kamino."""

    def to_solver_config(self):
        cfg = super().to_solver_config()
        cfg.max_contacts_per_world = self.max_contacts_per_world
        cfg.validate()
        return cfg


@configclass
class BipedalSCCRunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    seed = 42
    max_iterations = 20000
    save_interval = 100
    experiment_name = "unitree_go2_bipedal_walk_rough_scc"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}


GO2_BIPEDAL_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.35, noise_range=(0.01, 0.04), noise_step=0.01, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.25, slope_range=(0.0, 0.15), platform_width=1.5, border_width=0.25
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1, grid_width=0.45, grid_height_range=(0.025, 0.08), platform_width=1.5
        ),
    },
)

# ---------------------------------------------------------------------------
# Stance constants (rear-legs stance only)
# ---------------------------------------------------------------------------

# projected_gravity_b of the body in the target stance pose (unit vector):
# rear stance (nose up, hind legs on ground) -> body pitched ~+pi/2 about
# body-y so world-down maps to -body_x.
DESIRED_GRAVITY_REAR = [-1.0, 0.0, 0.0]

# World-frame base z target when fully upright on two legs (Go2 specific).
BIPEDAL_TARGET_BASE_Z = 0.55

# History length for proprioceptive observations fed to the actor (Stage 2).
OBS_HISTORY_LENGTH = 4


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=GO2_BIPEDAL_TERRAIN_CFG,
        max_init_terrain_level=0,
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.2,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = replace(
        UNITREE_GO2_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=replace(UNITREE_GO2_CFG.spawn, articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)]),
        actuators={
            "GO2HV": UnitreeActuatorCfg_Go2HV(
                joint_names_expr=[".*"],
                stiffness=25.0,
                damping=0.5,
                friction=0.01,
                armature=0.01,
                actuator_effort_limit=23.4,
                actuator_velocity_limit=30.0,
                max_delay=0,
            )
        },
    )
    # Current Isaac Lab retains fixed foot and head bodies. Sense those bodies directly.
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, update_period=0.005
    )


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.3),
            "dynamic_friction_range": (0.5, 1.3),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.5),
            "operation": "add",
        },
    )

    add_rear_leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["R[LR]_thigh", "R[LR]_calf"]),
            "mass_distribution_params": (-0.15, 0.25),
            "operation": "add",
        },
    )

    randomize_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {
                "x": (-0.03, 0.03),
                "y": (-0.03, 0.03),
                "z": (-0.02, 0.02),
            },
        },
    )

    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.3, 0.3),
                "y": (-0.3, 0.3),
                "yaw": (-3.14, 3.14),
                "roll": (-0.14, 0.14),
                "pitch": (-0.14, 0.14),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (-1.0, 1.0)},
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={
            "velocity_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (-0.3, 0.3),
            }
        },
    )


@configclass
class CommandsCfg:
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=False,
        pitch_invariant_yaw=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.1, 0.1),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


@configclass
class ActionsCfg:
    JointPositionAction = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.2, n_max=0.2),
            history_length=OBS_HISTORY_LENGTH,
            flatten_history_dim=True,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.05, n_max=0.05),
            history_length=OBS_HISTORY_LENGTH,
            flatten_history_dim=True,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            clip=(-100, 100),
            params={"command_name": "base_velocity"},
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            clip=(-100, 100),
            noise=Unoise(n_min=-0.01, n_max=0.01),
            history_length=OBS_HISTORY_LENGTH,
            flatten_history_dim=True,
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            clip=(-100, 100),
            noise=Unoise(n_min=-1.5, n_max=1.5),
            history_length=OBS_HISTORY_LENGTH,
            flatten_history_dim=True,
        )
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    track_lin_vel_xy = RewTerm(
        func=bipedal_mdp.track_lin_vel_xy_bipedal_frame_exp,
        weight=2.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )

    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_world_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(1.0)},
    )

    orientation_align = RewTerm(
        func=bipedal_mdp.orientation_align,
        weight=2.0,
        params={"desired_gravity": DESIRED_GRAVITY_REAR},
    )

    orientation_xy = RewTerm(func=bipedal_mdp.orientation_xy_sq, weight=-0.03)

    base_height = RewTerm(
        func=bipedal_mdp.base_height_l2,
        weight=-2.0,
        params={"target_height": BIPEDAL_TARGET_BASE_Z},
    )

    lin_vel_z = RewTerm(func=bipedal_mdp.lin_vel_z_world_l2, weight=-0.5)

    ang_vel_xy = RewTerm(func=bipedal_mdp.ang_vel_xy_world_l2, weight=-0.05)

    front_hip_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.25,
        params={"joint_patterns": ["F[LR]_hip_joint"]},
    )

    front_thigh_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.10,
        params={"joint_patterns": ["F[LR]_thigh_joint"]},
    )

    front_calf_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.10,
        params={"joint_patterns": ["F[LR]_calf_joint"]},
    )

    front_leg_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["F[LR]_.*"]),
        },
    )

    rear_hip_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.05,
        params={"joint_patterns": ["R[LR]_hip_joint"]},
    )

    rear_thigh_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.015,
        params={"joint_patterns": ["R[LR]_thigh_joint"]},
    )

    rear_calf_motion = RewTerm(
        func=bipedal_mdp.joint_deviation_from_default_l1,
        weight=-0.015,
        params={"joint_patterns": ["R[LR]_calf_joint"]},
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)

    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)

    rear_feet_air_time = RewTerm(
        func=mdp.feet_air_time_positive_biped,
        weight=0.75,
        params={
            "command_name": "base_velocity",
            "threshold": 0.25,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="R[LR]_foot"),
        },
    )

    rear_feet_flight = RewTerm(
        func=bipedal_mdp.feet_both_airborne,
        weight=-0.75,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="R[LR]_foot"),
        },
    )

    rear_feet_clearance = RewTerm(
        func=bipedal_mdp.feet_clearance_reward,
        weight=0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="R[LR]_foot"),
            "target_height": 0.10,
            "std": 0.05,
            "tanh_mult": 2.0,
            "command_name": "base_velocity",
        },
    )

    rear_feet_slide = RewTerm(
        func=bipedal_mdp.feet_slide_reward,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="R[LR]_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names="R[LR]_foot"),
        },
    )

    thigh_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh"),
        },
    )

    calf_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf"),
        },
    )

    front_foot_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.5,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="F[LR]_foot"),
        },
    )

    head_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.5,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Head_.*"]),
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            "threshold": 1.0,
        },
    )
    hip_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_hip"),
            "threshold": 1.0,
        },
    )

    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.18})
    bad_orientation = DoneTerm(
        func=bipedal_mdp.bad_bipedal_orientation,
        params={"desired_gravity": DESIRED_GRAVITY_REAR, "max_angle_to_target": 1.6, "falling_vel_threshold": 0.5},
    )


@configclass
class CurriculumCfg:
    lin_vel_cmd_levels = CurrTerm(func=mdp.lin_vel_cmd_levels)

    ang_vel_cmd_levels = CurrTerm(
        func=mdp.ang_vel_cmd_levels,
        params={"reward_threshold_fraction": 0.6},
    )


@configclass
class BipedalRoughSCCEnvCfg(ManagerBasedRLEnvCfg):
    class_type = BipedalSCCEnv
    only_positive_rewards: bool = True
    decimation = 4
    episode_length_s = 20.0
    sim = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        use_newton_actuators=False,  # Execute the Unitree torque-speed and passive friction law.
        physics=NewtonCfg(
            solver_cfg=Go2SCCSolverCfg(
                sparse_jacobian=True,
                sparse_dynamics=True,
                max_contacts_per_world=64,
                dynamics_solver_cfg=SchurSCCCfg(),
            ),
            num_substeps=2,
            default_shape_cfg=NewtonShapeCfg(margin=0.0, gap=0.005),
            collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        ),
    )
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.terrain.terrain_generator.curriculum = False

    def play_mode(self):
        super().play_mode()
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.add_rear_leg_mass = None
        self.events.randomize_base_com = None
        self.events.randomize_actuator_gains = None
        self.events.push_robot = None
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
