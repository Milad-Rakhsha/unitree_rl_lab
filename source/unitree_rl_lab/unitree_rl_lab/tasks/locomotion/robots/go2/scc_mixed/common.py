"""Reset worlds on rigid terrain or a finite RFT layer without changing the policy interface."""

import csv
import json
import shutil
import torch
from pathlib import Path

import warp as wp

from .bed import MAX_DEPTH_M, SandContacts, sample_material
from .substrate import RELIEF, SIDE, X0

# Each curriculum window counts PPO updates, with 24 control steps per rollout.
STEPS = 24


def start_log(log_dir, inventory, columns):
    """Save the environment and surface selection once, leaving checkpoint playback read-only."""
    if not log_dir:
        return None
    path = Path(log_dir) / "curriculum.csv"
    if path.exists():
        return None
    params = path.parent / "params"
    destination = params / "scc_mixed"
    destination.mkdir(parents=True, exist_ok=True)
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copy2(source, destination / source.name)
    (params / "surfaces.json").write_text(json.dumps(inventory, indent=2) + "\n")
    with path.open("x", newline="") as f:
        csv.writer(f).writerow(
            ("update", "stage", "next_stage", "domain", "episodes", "completion", "tracking", *columns)
        )
    return path


class MixedTerrainMixin:
    """Share the domain sampler. Each gait keeps its own rewards, origins and promotion gates."""

    def _init_terrain(self, columns):
        cfg = self.cfg
        ops = self.sim.backend_manager.backend.solver_ops
        self.layer = ops.bed
        sensor = self.scene.sensors["contact_forces"]
        if not isinstance(sensor, SandContacts):
            raise TypeError("Mixed tasks require rigid and granular contact forces")
        self.bodies = wp.to_torch(sensor.sand_ids).long().reshape(self.num_envs, -1)
        worlds = wp.to_torch(self.layer.model.body_world)[self.bodies]
        if not torch.all(worlds == torch.arange(self.num_envs, device=self.device)[:, None]):
            raise ValueError("The contact sensor maps bodies to the wrong worlds")
        # A sloped rigid tile may have a nonzero spawn height but never has a granular layer.
        self.bed_height = wp.to_torch(self.layer.surface_height)[: self.num_envs]
        self.domain = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.stronger = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.stage = cfg.schedule.initial_stage
        self.stage_start = 0
        weights = torch.tensor(cfg.schedule.weights, device=self.device)
        if not (
            weights.shape == (4, 4)
            and (weights >= 0).all()
            and torch.allclose(weights.sum(1), torch.ones(4, device=self.device))
            and 1 <= self.stage <= 4
        ):
            raise ValueError("Expected four probability distributions and an initial stage in [1, 4]")
        lo, hi = cfg.bed.depth
        if not (
            RELIEF[0] + 0.002 <= lo <= cfg.schedule.initial_max_depth <= hi <= MAX_DEPTH_M
            and hi >= RELIEF[1] + 0.002
            and cfg.bed.ramp_updates > 0
        ):
            raise ValueError("Check the depth limits, buried relief and ramp duration")
        self.thresholds = weights.cumsum(1)[:, :-1]
        self.csv_path = start_log(cfg.log_dir, ops.inventory, columns)

    def level(self):
        if self.stage == 1:
            return 0.0
        if self.stage >= 3:
            return 1.0
        return min(1.0, max(0.0, (self.common_step_counter / STEPS - self.stage_start) / self.cfg.bed.ramp_updates))

    def _sample_terrain(self, ids, rigid_origins, initial_strength=1.0):
        """Set the free surface and material in place so the captured physics graph stays valid."""
        n = len(ids)
        cfg = self.cfg.schedule
        level = self.level()
        group = (torch.rand((n, 1), device=self.device) >= self.thresholds[self.stage - 1]).sum(dim=1)
        strong = (group == 3) & (self.stage == 4) & (torch.rand(n, device=self.device) < cfg.stronger_fraction)
        self.domain[ids] = group
        self.stronger[ids] = strong
        material = sample_material(n, self.cfg.bed, level, self.device)
        if initial_strength != 1.0:
            material[:, 3] *= 1 + (1 - level) * (initial_strength - 1)
        lo, hi = self.cfg.bed.depth
        low = torch.where(strong, RELIEF[1] + 0.002, lo)
        high = cfg.initial_max_depth + level * (hi - cfg.initial_max_depth)
        height = torch.where(group >= 2, low + torch.rand(n, device=self.device) * (high - low), 0.0)
        self.bed_height[ids] = height
        wp.to_torch(self.layer.material)[ids] = material
        origin = torch.zeros_like(rigid_origins)
        origin[:, 0] = X0 + SIDE / 2
        origin[:, 1] = torch.where(group == 3, torch.where(strong, SIDE, -SIDE), 0)
        origin[:, :2] += torch.empty_like(origin[:, :2]).uniform_(-2.0, 2.0)
        origin[:, 2] = height
        self.scene.env_origins[ids] = torch.where((group == 1)[:, None], rigid_origins, origin)
        return level

    def _domain_stats(self):
        counts = torch.bincount(self.domain, minlength=4)
        sums = torch.zeros(4, device=self.device).index_add_(0, self.domain, self.bed_height)
        return counts.tolist(), (sums / counts.clamp_min(1)).tolist()

    def step(self, action):
        result = super().step(action)
        if self.common_step_counter % (STEPS * self.cfg.schedule.check_interval) == 0:
            self._check_stage()
        return result
