"""Convert the original EuroSAT ResNet-18 checkpoint to an FP16 TorchScript export.

The checkpoint contains architecture, preprocessing, and model weights. Rebuild
the ten-class model, load its parameters, and cast the floating-point tensors
to FP16 before tracing on a model-sized example input. This step does not train
the model.

    python convert_c6_fp16.py RESNET_CHECKPOINT --output c6_fp16_torchscript.pt

The original checkpoint is under Portfolio 2/Common/Exercise_2 in the project.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Original FP32 EuroSAT checkpoint.")
    parser.add_argument(
        "--output", type=Path, default=Path("c6_fp16_torchscript.pt"),
        help="Destination for the FP16 TorchScript export.",
    )
    args = parser.parse_args()

    if args.checkpoint.resolve() == args.output.resolve():
        parser.error("The export path must differ from the original checkpoint path.")

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_info = checkpoint["model"]
    if model_info["architecture"] != "resnet18":
        raise ValueError(f"Expected ResNet-18, got {model_info['architecture']}.")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, model_info["num_classes"])
    model.load_state_dict(model_info["state_dict"])
    model.eval().half()

    size = checkpoint["dataset"]["image_size"]
    example = torch.zeros(1, 3, size, size, dtype=torch.float16)
    with torch.inference_mode():
        traced = torch.jit.trace(model, example)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(args.output))
    print(f"Saved {args.output} ({args.output.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    main()
