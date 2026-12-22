"""Train or evaluate Go2 SCC policies with Isaac Lab's RSL-RL entry points."""

import argparse
import sys

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_play_cli, run_train_cli  # noqa: E402

import unitree_rl_lab.tasks  # noqa: E402, F401

if __name__ == "__main__":
    args = sys.argv[1:]
    if not any(arg == "--task" or arg.startswith("--task=") for arg in args):
        args = ["--task", "Unitree-Go2-Bipedal-Walk-Rough-SCC", *args]
    run = run_train_cli
    if "--evaluate" in args:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--checkpoint", default="")
        options, _ = parser.parse_known_args(args)
        if options.checkpoint.endswith(".onnx"):
            from evaluate_scc import evaluate_onnx

            run = evaluate_onnx
        else:
            run = run_play_cli
    raise SystemExit(run(args))
