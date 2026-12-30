#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
lab=${ISAACLAB_ROOT:-"$PWD/../IsaacLab"}
newton=${NEWTON_ROOT:-"$PWD/../newton"}
[[ -f "$newton/newton/__init__.py" ]] || { echo "Missing Newton checkout at $newton" >&2; exit 1; }
[[ -x "$lab/.venv/bin/python" ]] || { echo "Missing Isaac Lab environment at $lab/.venv" >&2; exit 1; }
for repo in "$lab" "$newton" "$PWD"; do
    echo "$repo $(git -C "$repo" rev-parse HEAD)"
done
newton=$(realpath "$newton")
export PYTHONPATH="$newton:$PWD/source/unitree_rl_lab${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
script=train_scc.py
if [[ ${1:-} == --test ]]; then
    script=test_scc.py
    shift
elif [[ ${1:-} == --test-mixed ]]; then
    script=test_scc_mixed.py
    shift
fi
exec uv run --no-project --python "$lab/.venv/bin/python" python "scripts/go2/$script" "$@"
