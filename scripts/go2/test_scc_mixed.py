"""Verify the two mixed Go2 archives and compare fresh PPO rollouts to the training configs."""

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import torch
import unittest
import yaml
from pathlib import Path

from evaluate_scc import OnnxActor
from export_scc import load_actor

HERE = Path(__file__).resolve().parent
LOGS = Path("logs/rsl_rl")
POLICIES = (
    ("unitree_go2_velocity_scc_mixed", 45, 247),
    ("unitree_go2_bipedal_walk_scc_mixed", 135, 60),
)


def archive(experiment):
    return HERE.parents[1] / LOGS / experiment / "0_best"


class TestArchives(unittest.TestCase):
    def test_integrity(self):
        for experiment, actor_dim, critic_dim in POLICIES:
            best = archive(experiment)
            with self.subTest(experiment=experiment):
                metadata = json.loads((best / "params/run.json").read_text())
                for row in (best / "SHA256SUMS").read_text().splitlines():
                    digest, name = row.split(maxsplit=1)
                    self.assertEqual(hashlib.sha256((best / name).read_bytes()).hexdigest(), digest, name)
                self.assertEqual(metadata["source_checkpoint"], "model_19999.pt")
                self.assertEqual(metadata["observation_size"], actor_dim)
                self.assertEqual(metadata["critic_size"], critic_dim)
                for path in ("exported/policy.onnx", "params/deploy.yaml"):
                    self.assertEqual(
                        metadata["source_sha256"][path], hashlib.sha256((best / path).read_bytes()).hexdigest()
                    )
                with (best / "curriculum.csv").open() as f:
                    rows = list(csv.DictReader(f))
                promotions = [int(r["update"]) for r in rows if r["stage"] != r["next_stage"] and r["domain"] == "flat"]
                cfg = yaml.safe_load((best / "params/env.yaml").read_text())
                self.assertEqual(promotions, cfg["schedule"]["milestones"])
                self.assertEqual(rows[-1]["update"], "20000")
                self.assertEqual(rows[-1]["stage"], "4")

    @torch.inference_mode()
    def test_exports(self):
        """Reference actions were recorded from model_19999.pt for a zero observation."""
        expected = {
            "unitree_go2_velocity_scc_mixed": [
                0.0831257,
                -0.3573126,
                0.7442293,
                -0.0451334,
                -0.0879087,
                0.8061473,
                -0.0314542,
                -0.1883785,
                0.5516955,
                0.1083654,
                -0.2010127,
                0.6280795,
            ],
            "unitree_go2_bipedal_walk_scc_mixed": [
                0.195006,
                -0.094179,
                0.1563245,
                -1.5341576,
                -0.2860185,
                -0.0668324,
                -0.2867277,
                6.205255,
                0.8771048,
                1.4511255,
                7.9815798,
                -6.7106833,
            ],
        }
        for experiment, inputs, _ in POLICIES:
            with self.subTest(experiment=experiment):
                actor = OnnxActor(archive(experiment) / "exported/policy.onnx")
                actions = actor({"policy": torch.zeros(2, inputs)})
                torch.testing.assert_close(actions, torch.tensor(expected[experiment]).expand(2, -1), atol=1e-4, rtol=0)


class TestEnvironment(unittest.TestCase):
    def test_dependencies(self):
        params = archive(POLICIES[0][0]) / "params"
        for experiment, _, _ in POLICIES[1:]:
            for name in ("revisions.txt", "newton-rft.sha256"):
                self.assertEqual(
                    (archive(experiment) / "params" / name).read_bytes(), (params / name).read_bytes(), name
                )
        revisions = dict(line.split() for line in (params / "revisions.txt").read_text().splitlines())
        for package in ("newton", "isaaclab"):
            root = Path(importlib.util.find_spec(package).origin).resolve().parent
            self.assertEqual(
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                revisions[package],
            )
        newton = Path(importlib.util.find_spec("newton").origin).resolve().parents[1]
        for row in (params / "newton-rft.sha256").read_text().splitlines():
            digest, path = row.split(maxsplit=1)
            self.assertEqual(hashlib.sha256((newton / path).read_bytes()).hexdigest(), digest, path)

    def test_promotion(self):
        from unitree_rl_lab.tasks.locomotion.robots.go2.scc_mixed import bipedal, quadruped

        quad = quadruped.Schedule()
        records = [[100, 90, 80]] * 4
        for stage, step in enumerate(quad.milestones, 1):
            self.assertEqual(quadruped.advance(quad, stage, step - 1, records), stage)
            self.assertEqual(quadruped.advance(quad, stage, step, records), stage + 1)
            for failed in ([50, 50, 50], [100, 74, 95], [100, 85, 59]):
                self.assertEqual(quadruped.advance(quad, stage, step, [*records[:2], failed, records[3]]), stage)
        cfg = bipedal.MixedCfg()
        rows = [[100, 90, 82, 78, 1900, 15, 0]] * 4
        start = 0
        for stage, step in enumerate(cfg.schedule.milestones, 1):
            self.assertEqual(bipedal.promote(cfg, stage, start, step - 1, rows), stage)
            self.assertEqual(bipedal.promote(cfg, stage, start, step, rows), stage + 1)
            for col, value in ((0, 63), (1, 74), (2, 59), (3, 69), (5, 45), (2, float("nan"))):
                bad = [row.copy() for row in rows]
                bad[2][col] = value
                self.assertEqual(bipedal.promote(cfg, stage, start, step, bad), stage)
            start = step
        self.assertEqual(bipedal.promote(cfg, 2, 1400, 4300, rows), 2)
        self.assertEqual(bipedal.promote(cfg, 3, 7900, 8000, rows), 3)


class TestTraining(unittest.TestCase):
    def test_fresh_updates(self):
        """Keep the 4096-world rollout size and compare ordered YAML, including the observation order."""
        for experiment, _, _ in POLICIES:
            with self.subTest(experiment=experiment), tempfile.TemporaryDirectory() as tmp:
                params = archive(experiment) / "params"
                task = json.loads((params / "run.json").read_text())["task"]
                label = yaml.safe_load((params / "agent.yaml").read_text())["run_name"]
                subprocess.run(
                    [
                        sys.executable,
                        str(HERE / "train_scc.py"),
                        "--task",
                        task,
                        "--num_envs",
                        "4096",
                        "--seed",
                        "42",
                        "--max_iterations",
                        "3",
                        "--run_name",
                        label,
                    ],
                    cwd=tmp,
                    check=True,
                )
                (run,) = (Path(tmp) / LOGS / experiment).glob(f"*_{label}")
                for name in ("env.yaml", "agent.yaml", "deploy.yaml", "surfaces.json"):
                    original = (params / name).read_text()
                    if name == "env.yaml":
                        original = original.replace("\nlog_dir: null\n", f"\nlog_dir: {run}\n")
                    if name == "agent.yaml":
                        original = original.replace("max_iterations: 20000", "max_iterations: 3")
                    actual = (run / "params" / name).read_text().replace(" !!python/tuple", "")
                    self.assertMultiLineEqual(original, actual)
                initial = load_actor(run / "model_0.pt")
                final = load_actor(run / "model_2.pt")
                self.assertFalse(torch.equal(initial[0].weight, final[0].weight))
                self.assertTrue(all(torch.isfinite(p).all() for p in final.parameters()))


if __name__ == "__main__":
    unittest.main()
