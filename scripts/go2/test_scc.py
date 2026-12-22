"""Check the archived Go2 SCC policy and reproduce the first three PPO updates."""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import torch
import unittest
import yaml
from pathlib import Path

from evaluate_scc import OnnxActor
from export_scc import load_actor

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import read_file
from isaaclab.utils.types import ArticulationActions

from unitree_rl_lab.tasks.locomotion.robots.go2.bipedal_scc_env_cfg import (
    BipedalRoughSCCEnvCfg,
    BipedalSCCRunnerCfg,
)
from unitree_rl_lab.utils.export_deploy_cfg import _deploy_observation

HERE = Path(__file__).resolve().parent
EXPERIMENT = Path("logs/rsl_rl/unitree_go2_bipedal_walk_rough_scc")
BEST = HERE.parents[1] / EXPERIMENT / "0_best"


class TestBipedalSCC(unittest.TestCase):
    def test_solver(self):
        """Check the config after Isaac Lab converts it into Newton's native config."""
        cfg = BipedalRoughSCCEnvCfg()
        solver = cfg.sim.physics.solver_cfg
        native = solver.to_solver_config()
        self.assertEqual(native.dynamics_solver, "scc")
        self.assertIs(native.scc.use_schur_complement, True)
        self.assertEqual(native.scc.max_alternating_iterations, 4)
        self.assertEqual(native.scc.inequality_sweeps_per_iteration, 10)
        self.assertEqual(native.scc.bilateral_solver_type, "LLTBRCM")
        self.assertEqual(native.max_contacts_per_world, 64)
        self.assertEqual(solver.max_contacts_per_world, native.max_contacts_per_world)
        self.assertEqual(cfg.sim.physics.num_substeps, 2)
        self.assertFalse(cfg.sim.use_newton_actuators)
        self.assertEqual(cfg.sim.physics.collision_decimation, 0)
        self.assertEqual(cfg.sim.physics.default_shape_cfg.margin, 0.0)
        self.assertEqual(cfg.sim.physics.default_shape_cfg.gap, 0.005)
        self.assertEqual(cfg.rewards.rear_feet_air_time.weight, 0.75)
        self.assertEqual(cfg.scene.robot.actuators["GO2HV"].armature, 0.01)
        self.assertEqual(BipedalSCCRunnerCfg().max_iterations, 20000)

    def test_policy(self):
        """Keep the deployable inputs in their original order and the critic privileged."""
        cfg = BipedalRoughSCCEnvCfg()
        self.assertAlmostEqual(cfg.sim.dt * cfg.decimation, 0.02)
        actor = cfg.observations.policy
        terms = [(key, max(1, term.history_length)) for key, term in vars(actor).items() if hasattr(term, "func")]
        self.assertEqual(
            terms,
            [
                ("base_ang_vel", 4),
                ("projected_gravity", 4),
                ("velocity_commands", 1),
                ("joint_pos_rel", 4),
                ("joint_vel_rel", 4),
                ("last_action", 1),
            ],
        )
        self.assertEqual(BipedalSCCRunnerCfg().obs_groups, {"actor": ["policy"], "critic": ["critic"]})
        self.assertEqual(cfg.actions.JointPositionAction.scale, 0.25)
        self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
        terrain = cfg.scene.terrain.terrain_generator
        self.assertEqual(
            {name: t.proportion for name, t in terrain.sub_terrains.items()},
            {"flat": 0.3, "random_rough": 0.35, "hf_pyramid_slope": 0.25, "boxes": 0.1},
        )

    def test_deployment_yaml(self):
        """Ensure default Isaac Lab entity selectors do not leak Python types into MuJoCo YAML."""
        term = BipedalRoughSCCEnvCfg().observations.policy.joint_pos_rel
        term.params["asset_cfg"] = SceneEntityCfg("robot")
        exported = _deploy_observation(term.copy())
        self.assertEqual(yaml.safe_load(yaml.safe_dump(exported))["params"], {})
        self.assertEqual(exported["history_length"], 4)
        self.assertIn("asset_cfg", term.params)

    def test_motor(self):
        """Exercise motoring, braking, speed roll-off and friction after clipping."""
        cfg = BipedalRoughSCCEnvCfg().scene.robot.actuators["GO2HV"]
        motor = cfg.class_type(cfg, ["FL_hip_joint"], slice(None), 6, "cpu")
        speed = torch.tensor([1.0, -1.0, 21.75, -21.75, 30.0, 0.0]).reshape(-1, 1)
        zero = torch.zeros_like(speed)
        cmd = ArticulationActions(joint_positions=zero + 4.0, joint_velocities=zero, joint_efforts=zero)
        result = motor.compute(cmd, zero, speed)
        limits = torch.tensor([20.2, 23.4, 10.1, 11.7, 0.0, 23.4]).reshape(-1, 1)
        torch.testing.assert_close(result.joint_efforts, limits - 0.2 * torch.tanh(speed / 0.01) - 0.1 * speed)
        self.assertIsNone(result.joint_positions)

    def test_revisions(self):
        """Check the code Python actually imports, including editable checkouts."""
        for line in (BEST / "params/revisions.txt").read_text().splitlines():
            package, expected = line.split()
            with self.subTest(package=package):
                folder = Path(importlib.util.find_spec(package).origin).resolve().parent
                revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True)
                self.assertEqual(revision.strip(), expected, str(folder))

    def test_robot_assets(self):
        """Check the raw remote USD layers before Isaac Lab rewrites their references."""
        root = BipedalRoughSCCEnvCfg().scene.robot.spawn.usd_path.rsplit("/", 1)[0]
        for line in (BEST / "params/robot.sha256").read_text().splitlines():
            expected, filename = line.split()
            with self.subTest(asset=filename):
                with read_file(f"{root}/{filename}") as stream:
                    self.assertEqual(hashlib.sha256(stream.getbuffer()).hexdigest(), expected)

    @torch.inference_mode()
    def test_archived_actor(self):
        """Check inference against the original PyTorch actor on a zero observation."""
        actor = OnnxActor(BEST / "exported/policy.onnx")
        expected = torch.tensor(
            [
                1.4015839,
                -1.625176,
                1.1727184,
                0.0734282,
                -1.0388987,
                2.1885991,
                0.5912941,
                7.2518053,
                -4.8432884,
                -1.4304562,
                4.5214086,
                -0.6236439,
            ]
        )
        actions = actor({"policy": torch.zeros(2, 135)})
        torch.testing.assert_close(actions, expected.expand(2, -1), atol=1e-4, rtol=0)


class TestTraining(unittest.TestCase):
    def test_run1(self):
        """Train from scratch in a temporary directory with the original rollout size."""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(HERE / "train_scc.py"), "--max_iterations", "3", "--run_name", "schur4x10_seed42"],
                cwd=tmp,
                check=True,
            )
            (run,) = (Path(tmp) / EXPERIMENT).glob("*_schur4x10_seed42")
            for name in ("env.yaml", "agent.yaml", "deploy.yaml"):
                with self.subTest(file=name):
                    expected = (BEST / "params" / name).read_text()
                    # Keep ordering, including the order of policy inputs. The archive uses portable YAML.
                    actual = (run / "params" / name).read_text().replace(" !!python/tuple", "")
                    if name == "env.yaml":
                        expected = expected.replace("\nlog_dir: null\n", f"\nlog_dir: {run}\n")
                    if name == "agent.yaml":
                        expected = expected.replace("max_iterations: 20000", "max_iterations: 3")
                    self.assertMultiLineEqual(actual, expected)
            initial = load_actor(run / "model_0.pt")
            final = load_actor(run / "model_2.pt")
            self.assertFalse(torch.equal(initial[0].weight, final[0].weight))
            self.assertTrue(all(torch.isfinite(p).all() for p in final.parameters()))


if __name__ == "__main__":
    unittest.main()
