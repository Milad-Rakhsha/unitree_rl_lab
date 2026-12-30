# Reproduce the Go2 mixed SCC policies

Each gait has a single actor for rigid ground and shallow sand. These are the final
checkpoints from two independent runs trained from scratch with seed 42.

| Gait | Gym task | Actor / critic inputs | Final run | Deployment |
| --- | --- | ---: | --- | --- |
| Quadruped | `Unitree-Go2-Velocity-SCC-Mixed` | 45 / 247 | [0_best](../../logs/rsl_rl/unitree_go2_velocity_scc_mixed/0_best) | [ONNX](../../logs/rsl_rl/unitree_go2_velocity_scc_mixed/0_best/exported/policy.onnx) · [YAML](../../logs/rsl_rl/unitree_go2_velocity_scc_mixed/0_best/params/deploy.yaml) |
| Bipedal | `Unitree-Go2-Bipedal-Walk-SCC-Mixed` | 135 / 60 | [0_best](../../logs/rsl_rl/unitree_go2_bipedal_walk_scc_mixed/0_best) | [ONNX](../../logs/rsl_rl/unitree_go2_bipedal_walk_scc_mixed/0_best/exported/policy.onnx) · [YAML](../../logs/rsl_rl/unitree_go2_bipedal_walk_scc_mixed/0_best/params/deploy.yaml) |

Each `0_best/exported/policy.onnx` comes from `model_19999.pt` after 20,000 PPO updates.
The self-contained actors are ordinary Git files. Keep full checkpoints locally
if you need to resume PPO with the critic and optimizer.
Use the deployment file from the same row as the actor. Both actors produce
12 joint targets at 50 Hz and receive no terrain label. The quadruped critic
also receives a height scan. The bipedal actor retains the Run 1 history.

## Rebuild the dependency checkouts

Use uv, a CUDA GPU and an SSH key with read access to both forks. To start
from a new directory, clone the policy branch with LFS downloads disabled.
The three SCC actors and their controller settings are ordinary Git files.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch solver_scc --single-branch \
    git@github.com:Milad-Rakhsha/unitree_rl_lab.git unitree_rl_lab-scc
cd unitree_rl_lab-scc
```

Run the remaining commands from the Unitree RL Lab root. Use fresh sibling
directories. If you already have the exact revisions below and a matching
environment, set the two absolute paths and skip the installation steps.

| Dependency | Revision | Purpose |
| --- | --- | --- |
| Isaac Lab 3.1.0 | [2753351239](https://github.com/isaac-sim/IsaacLab/commit/2753351239eee0e7b0d514a2dd029f9c227d9740) | Unmodified upstream training environment |
| Newton 1.10.0.dev0 with RFT | [ee47476863](https://github.com/Milad-Rakhsha/newton/commit/ee4747686371e3a3b654902d139b73d25e70e725) | Kamino SCC and the granular solver in one checkout |

The Newton branch includes all six RFT files used by both mixed runs. The
[uneven-floor integration](../../source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/scc_mixed/layer.py)
stays in Unitree RL Lab. Keep the [Run 1 Newton checkout](README.md#reproduce-scc-run-1)
separate if you also want to run the original rough-only regression tests.

```bash
export ISAACLAB_ROOT="$PWD/../IsaacLab"
export NEWTON_ROOT="$PWD/../newton-sand"
git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_ROOT"
git -C "$ISAACLAB_ROOT" switch --detach 2753351239eee0e7b0d514a2dd029f9c227d9740
git clone --branch milad/go2-biped-scc-sand --single-branch \
    git@github.com:Milad-Rakhsha/newton.git "$NEWTON_ROOT"
git -C "$NEWTON_ROOT" switch --detach ee4747686371e3a3b654902d139b73d25e70e725

(cd "$ISAACLAB_ROOT" && uv sync --python 3.12.15 --frozen --no-install-package newton)
uv pip install --python "$ISAACLAB_ROOT/.venv/bin/python" --no-deps -e "$NEWTON_ROOT"
uv pip install --python "$ISAACLAB_ROOT/.venv/bin/python" imageio==2.38.2
```

The recorded machine used an RTX PRO 4500 Blackwell, PyTorch 2.11.0+cu130
and Warp 1.20.1. Isaac Lab reads the Go2 USD layers from its asset service.
The hashes in `params/robot.sha256` identify those layers.

## Verify and evaluate

```bash
quad=logs/rsl_rl/unitree_go2_velocity_scc_mixed/0_best
biped=logs/rsl_rl/unitree_go2_bipedal_walk_scc_mixed/0_best
for best in "$quad" "$biped"; do (cd "$best" && sha256sum --check SHA256SUMS); done
manifest="$PWD/$quad/params/newton-rft.sha256"
(cd "$NEWTON_ROOT" && sha256sum --check "$manifest")
uv pip freeze --python "$ISAACLAB_ROOT/.venv/bin/python" | grep -v '^-e ' | diff -u "$quad/params/packages.txt" -
(cd "$NEWTON_ROOT" && uv run --no-project --python "$ISAACLAB_ROOT/.venv/bin/python" python -m unittest newton.tests.rft.test_rft)
scripts/go2/train_scc.sh --test-mixed -v

scripts/go2/train_scc.sh --task Unitree-Go2-Velocity-SCC-Mixed \
    --evaluate --checkpoint "$quad/exported/policy.onnx" --num_envs 64 --seed 42 env.schedule.initial_stage=4
scripts/go2/train_scc.sh --task Unitree-Go2-Bipedal-Walk-SCC-Mixed \
    --evaluate --checkpoint "$biped/exported/policy.onnx" --num_envs 64 --seed 42 env.schedule.initial_stage=4
```

Newton tests exercise the granular force law, finite layers and per-world
materials on available devices. The Unitree tests compare ONNX actions to
recorded PyTorch outputs, check dependency versions and promotion gates,
and run three PPO updates per gait in temporary directories. They compare the ordered environment, PPO and controller settings
and the selected collision surfaces to each archive. For an archive-only check,
run `scripts/go2/train_scc.sh --test-mixed -v TestArchives`.

Evaluation scores the first episode of each world. The stage override selects
the final reset distribution. Without it, a new environment starts at stage 1.

## Train from scratch

```bash
scripts/go2/train_scc.sh --task Unitree-Go2-Velocity-SCC-Mixed \
    --num_envs 4096 --max_iterations 20000 --seed 42 --run_name quad_mixed_schur4x10_seed42
scripts/go2/train_scc.sh --task Unitree-Go2-Bipedal-Walk-SCC-Mixed \
    --num_envs 4096 --max_iterations 20000 --seed 42 --run_name biped_mixed_schur4x10_seed42
```

New runs go into timestamped directories beside `0_best`. To export either
actor, run `uv run --no-project --python "$ISAACLAB_ROOT/.venv/bin/python" python scripts/go2/export_scc.py "$run/model_19999.pt"`
with `run` set to the new run directory. The output goes into `$run/exported`.

Both runs used Kamino SCC, Schur coupling, LLTBRCM, four coupling iterations
with ten PGS sweeps each, 64 contacts per world, a 5 ms simulation step with
two substeps and four simulation steps per action. Each PPO update collects
24 actions from each of 4,096 worlds. GPU simulation can produce different
weights and promotion times on a repeat run.

## Terrain and curriculum

The numbers below are reset probabilities in percent. The update column
records when each original run first entered that stage. Each world changes
terrain at its next reset. The original bipedal terrain includes some flat tiles.

| Gait | Stage | Update | Extra rigid flat | Original rigid terrain | Sand on flat | Sand over relief |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadruped | 1 | 0 | 70 | 10 | 20 | 0 |
| Quadruped | 2 | 800 | 25 | 35 | 40 | 0 |
| Quadruped | 3 | 3,000 | 10 | 35 | 35 | 20 |
| Quadruped | 4 | 7,500 | 10 | 30 | 20 | 40 |
| Bipedal | 1 | 0 | 60 | 30 | 10 | 0 |
| Bipedal | 2 | 1,000 | 25 | 40 | 35 | 0 |
| Bipedal | 3 | 4,000 | 10 | 45 | 30 | 15 |
| Bipedal | 4 | 8,000 | 0 | 50 | 30 | 20 |

Every 100 updates each active terrain must independently meet the promotion
criteria of at least 64 ended episodes, 75% completion and 0.60 normalized
tracking. Bipedal promotion also requires 0.70 upright alignment and at most
0.12 m base height RMSE on sand. The original `curriculum.csv` files record
the measurements and actual transitions.

Stage 1 uses 10–25 mm of sand. Stage 2 widens the material distribution and
raises the maximum fill to 58.978 mm over 2,200 quadruped or 3,000 bipedal
updates. Stage 3 adds up to 8 mm of rigid relief under the bed. Stage 4
uses up to 24 mm of relief for half the buried resets, with at least 26 mm
of fill on those tiles. Heights are measured from the lowest floor point.
The RFT free surface stays horizontal. The force integration uses the same
triangulation as the rigid floor and excludes material below each triangle.
This model omits grain transport and persistent footprints.

## Training provenance

The original runs used Newton `b7be442ae` with the RFT package and solver
registry from `e1151d8c7`. The pinned Newton commit preserves those files
byte for byte. Its optional static-contact support is separate from the
explicit `apply_forces` path used by both Go2 policies.

Each archive records the dependency pins in `params/revisions.txt`.
Entries beginning with `training_` identify historical sources for audit.
For reproduction, use the [mixed task package](../../source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/scc_mixed)
on this branch. The archived YAML uses package import paths, portable
sequences and a null log directory. `params/run.json` records the original
file hashes. `SHA256SUMS` covers each packaged archive and its ONNX actor.
