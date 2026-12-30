"""Export the deterministic Go2 SCC actor for the Unitree controller."""

import argparse
import torch
from pathlib import Path
from torch import nn

import onnx


def load_actor(checkpoint: Path) -> nn.Sequential:
    """Go2 SCC uses a 45- or 135-input ELU actor without observation normalization."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
    inputs = state["mlp.0.weight"].shape[1]
    if inputs not in (45, 135):
        raise ValueError(f"Unexpected Go2 observation size {inputs}")
    actor = nn.Sequential(
        nn.Linear(inputs, 512),
        nn.ELU(),
        nn.Linear(512, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 12),
    )
    # The learned distribution width is only used for sampling during training.
    actor.load_state_dict({k.removeprefix("mlp."): v for k, v in state.items() if k.startswith("mlp.")})
    return actor.eval()


def export_actor(checkpoint: Path, output: Path) -> None:
    actor = load_actor(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    model = output / "policy.onnx"
    torch.onnx.export(
        actor,
        torch.zeros(1, actor[0].in_features),
        str(model),
        opset_version=17,
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )
    onnx.checker.check_model(str(model))
    torch.jit.script(actor).save(str(output / "policy.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Go2 SCC best.pt or model_N.pt")
    parser.add_argument("--output", type=Path, help="Defaults to exported/ beside the checkpoint")
    args = parser.parse_args()
    export_actor(args.checkpoint, args.output or args.checkpoint.parent / "exported")
