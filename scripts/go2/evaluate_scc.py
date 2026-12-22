"""Evaluate a standalone Go2 ONNX actor with Isaac Lab's episode scoring."""

import contextlib
import numpy as np
import torch

import onnx
from onnx.reference import ReferenceEvaluator


class OnnxActor:
    """Adapt the stateless Unitree actor to the RSL-RL vector environment."""

    def __init__(self, path):
        model = onnx.load(path)
        onnx.checker.check_model(model)
        (obs,) = model.graph.input
        (actions,) = model.graph.output
        self.width = obs.type.tensor_type.shape.dim[1].dim_value
        if obs.name != "obs" or actions.name != "actions" or actions.type.tensor_type.shape.dim[1].dim_value != 12:
            raise ValueError("Expected the Go2 obs to actions interface with 12 outputs")
        # These feedforward policies operate independently on each row.
        # Keep the deployed batch of one on disk and vectorize only the in-memory copy.
        for tensor in (obs, actions):
            tensor.type.tensor_type.shape.dim[0].dim_param = "worlds"
        self.evaluator = ReferenceEvaluator(model)

    def __call__(self, observations):
        x = observations["policy"]
        if x.shape[1] != self.width:
            raise ValueError(f"Actor expects {self.width} observations, task supplied {x.shape[1]}")
        # Reference ELU computes exp(x) even on the unused positive branch.
        with np.errstate(over="ignore"):
            (actions,) = self.evaluator.run(["actions"], {"obs": x.detach().cpu().numpy()})
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite Go2 actions")
        return torch.from_numpy(actions).to(x.device)

    def reset(self, dones):
        """The episode scorer calls reset even for actors without recurrent state."""


def evaluate_onnx(argv):
    from isaaclab_rl.entrypoints.backends import play_rsl_rl as play

    args = play._parse_args(argv)
    actor = OnnxActor(args.checkpoint)
    cfg, agent = play.resolve_task_config(args.task, args.agent, play_mode=not args.train_env_cfg)
    play.pre_launch_video_config(cfg, args)
    with play.launch_simulation(cfg, args), contextlib.ExitStack() as cleanup:
        agent = play.cli_args.update_rsl_rl_cfg(agent, args)
        play.apply_env_overrides(args, cfg)
        cfg.seed = agent.seed
        cfg.log_dir = None
        play.configure_rsl_rl_env_cfg(cfg, agent, inference=not args.train_env_cfg)
        env = play.create_isaaclab_env(args.task, cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(play.close_env, env)
        episodes, reward, seconds, endings = play.score_policy(play.wrap_rsl_rl_env(env, agent), actor)
        print(f"{episodes} episodes, mean reward {reward:.3f}, mean duration {seconds:.3f} s")
        for name, fraction in endings.items():
            print(f"  {name}: {fraction:.2%}")
