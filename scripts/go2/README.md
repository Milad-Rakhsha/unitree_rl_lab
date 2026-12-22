# Go2 Bipedal Walking Scripts

Convenience scripts for training, evaluating, and recording Go2 bipedal walking policies.

## Reproduce SCC Run 1

[Run 1 actor and configs](../../logs/rsl_rl/unitree_go2_bipedal_walk_rough_scc/0_best)
come from `2026-12-15_21-12-35_schur4x10_seed42`. The archived ONNX actor comes
from `model_19999.pt` after 20,000 PPO updates. The original
mean training reward over the last 50 updates was **86.04**. The ONNX and
deployment YAML are the exact pair used for the L1 + Up robot test.

### Rebuild the training environment

Run these commands from the root of this branch. Use fresh sibling directories
or equivalent detached worktrees to keep other experiments separate. The launcher
also accepts absolute paths in `ISAACLAB_ROOT` and `NEWTON_ROOT`.

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab switch --detach 2753351239eee0e7b0d514a2dd029f9c227d9740
git clone https://github.com/newton-physics/newton.git ../newton
git -C ../newton switch --detach b7be442aebaeef7ee66fe9659f9bf0ec06de27b2

(cd ../IsaacLab && uv sync --python 3.12.15 --frozen --no-install-package newton)
uv pip install --python ../IsaacLab/.venv/bin/python --no-deps -e ../newton
uv pip install --python ../IsaacLab/.venv/bin/python imageio==2.38.2
```

The training source was Unitree RL Lab `2f55b67078f0b0e80589697374fcfd413d6c0454`
plus the SCC changes saved at launch. This branch includes those changes.
Isaac Lab 3.1.0 and Newton 1.10.0.dev0 used clean upstream commits. Install
Newton separately as above because the Isaac Lab lockfile selects a different
revision. The original Linux machine used an RTX PRO 4500 Blackwell, Python
3.12.15, uv 0.12.23, PyTorch 2.11.0+cu130 and Warp 1.20.1.

### Verify the archive and evaluate the policy

```bash
best=logs/rsl_rl/unitree_go2_bipedal_walk_rough_scc/0_best
(cd "$best" && sha256sum --check SHA256SUMS)
uv pip freeze --python ../IsaacLab/.venv/bin/python | grep -v '^-e ' | diff -u "$best/params/packages.txt" -
scripts/go2/train_scc.sh --test -v
scripts/go2/train_scc.sh --evaluate --checkpoint "$best/exported/policy.onnx" --num_envs 64 --seed 42
```

The tests check the imported Isaac Lab and Newton revisions, remote Go2 USD
layers, native solver settings, motor response, observation order and ONNX
actions against reference outputs from the original training actor. The GPU test runs three PPO updates in a
temporary directory with all 4,096 environments. It checks that the actor updates
and compares every field and its ordering against the original environment,
agent and deployment YAMLs. The only runtime substitutions are the log directory
and the shorter update count. The archived YAMLs store Python tuples as ordinary
sequences. The package list excludes editable source checkouts.

Evaluation scores the first episode of each environment in play mode. Report
the time-out fraction and mean duration alongside reward. The episode limit
is 20 s. Play mode disables observation noise, pushes and startup randomization
and uses the full command ranges. Its reward is separate from training reward.

In two 64-environment checks of the same checkpoint, 62 and 64 episodes
reached the time limit. Mean durations were 19.686 s and 20.000 s. ONNX Runtime
1.22.0 reproduced all 1,000 actions from the archived MuJoCo replay with a
maximum absolute difference of 0.0000067 when given the recorded observations.

### Train from scratch

```bash
scripts/go2/train_scc.sh --num_envs 4096 --max_iterations 20000 --seed 42 --run_name schur4x10_seed42
```

The task `Unitree-Go2-Bipedal-Walk-Rough-SCC` writes timestamped runs alongside
`0_best`. The GPU simulation has determinism disabled, so fresh runs can produce
different learning curves and weights even at the same seed. Use the archived
policy to repeat a transfer evaluation with identical weights.

| Setting | Run 1 |
| --- | --- |
| Solver | Kamino SCC, Schur, LLTBRCM, 4 iterations × 10 PGS sweeps, 64 contacts per world |
| Stabilization | Joint α 0.1, limit β 0.01, contact γ 0.01 |
| Timing | Policy 50 Hz, physics and collision detection every 5 ms, two 2.5 ms substeps per tick |
| Collision | Zero margin, 5 mm gap, separate foot and head bodies |
| Terrain | 30% flat, 35% random rough, 25% slopes, 10% boxes |
| Motors | Explicit Go2HV, armature 0.01 kg·m², nominal Kp 25 and Kd 0.5, gains randomized ±15% |
| Commands | Forward ±1 m/s and yaw ±1 rad/s after curriculum, no lateral velocity |
| Rewards | Rear foot air time 0.75, world-frame height targets, total reward floored at zero |
| PPO | 24 steps per environment, 5 epochs, 4 mini-batches, actor and critic widths 512/256/128 |

### Export a checkpoint

```bash
# Set run to the timestamped training directory.
uv run --no-project --python ../IsaacLab/.venv/bin/python python scripts/go2/export_scc.py "$run/model_19999.pt"
```

Use the checkpoint's own `params/deploy.yaml` with `exported/policy.onnx`.
The standalone opset 17 graph maps `obs` of shape [1, 135] to `actions` of shape
[1, 12] and contains all weights. It needs no external data file. The archive tracks only ONNX weights in ordinary Git.
Keep PyTorch checkpoints locally to resume training with critic and optimizer state.
The controller reads the joint mapping, scales and nominal gains from the YAML.

## Earlier MJWarp and PhysX workflows

```bash
# 1. Train a Newton policy (recommended for sim2sim/sim2real)
./train_newton.sh

# 2. Test sim2sim transfer in MuJoCo
./sim2sim_test.sh logs/rsl_rl/unitree_go2_bipedal_walk_newton/<run>/model_3000.pt --cmd-vx 0.3

# 3. Record a video of the transfer
./record_sim2sim.sh logs/rsl_rl/unitree_go2_bipedal_walk_newton/<run>/model_3000.pt result.mp4

# 4. Export checkpoint for deployment
./export_policy.sh logs/.../model_3000.pt deployed_policy.pt
```

## Scripts

| Script | Purpose |
|--------|---------|
| `train_newton.sh` | Train bipedal policy with Newton (MuJoCo Warp) backend. **Use this for sim2sim/sim2real.** |
| `train_physx.sh` | Train with PhysX backend. Fast prototyping only — does NOT transfer to MuJoCo. |
| `sim2sim_test.sh` | Run MuJoCo sim2sim evaluation (terminal output, optional CSV logging). |
| `record_sim2sim.sh` | Record MuJoCo sim2sim video (480p @ 25fps MP4). |
| `record_isaaclab.sh` | Record Isaac Lab playback video using Newton headless renderer. |
| `export_policy.sh` | Export checkpoint to JIT torchscript for deployment. |

## Backend Choice: Newton vs PhysX

| | Newton | PhysX |
|---|--------|-------|
| **Sim2sim transfer** | ✅ 15s+ stable | ❌ ~3s max |
| **Training speed** | Slightly slower | Faster |
| **Use case** | Deployment, sim2real | Fast reward/behavior iteration |

The sim2sim gap is caused by fundamental contact dynamics differences between PhysX (soft PGS solver) and MuJoCo (stiff Newton solver). Newton uses MuJoCo Warp internally, so policies transfer directly.

## Key Parameters

- **Control frequency**: 50 Hz (dt=0.005, decimation=4 in Isaac Lab; dt=0.002, substeps=10 in MuJoCo)
- **Observation**: 135-dim (ang_vel×4, gravity×4, cmd×1, jpos×4, jvel×4, last_action×1)
- **Action**: 12-dim joint position offsets, scaled by 0.25
- **Actuator**: Explicit PD (kp≈25, kd≈0.5) + torque-speed clipping + friction

## Environment Variables

All scripts accept overrides via environment variables:

```bash
NUM_ENVS=2048 SEED=123 MAX_ITER=5000 ./train_newton.sh
SCENE=/path/to/scene.xml ./sim2sim_test.sh checkpoint.pt
```

## Dependencies

- Conda environment: `go2`
- Isaac Lab 3.0 + `isaaclab-newton` + `isaaclab-visualizers`
- MuJoCo (for sim2sim): `mujoco`, `mediapy`, `torch`
- Go2 MuJoCo model: `unitree_mujoco/unitree_robots/go2/scene_flat.xml`
