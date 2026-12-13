import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model


SCRIPT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = SCRIPT_DIR / "waterbirds_erm_resnet18_biased.pt"
TEST_IMAGES_DIR = SCRIPT_DIR / "Test Images"
OUTPUT_DIR = SCRIPT_DIR / "gradcam_results"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

parser = argparse.ArgumentParser(
    description="Generate Grad-CAM visualizations for a set of images."
)
parser.add_argument(
    "--experiment",
    default="original_images",
    help="Name of the experiment subfolder inside gradcam_results.",
)
parser.add_argument(
    "--input-dir",
    type=Path,
    help="Image folder; relative paths are resolved from this script's folder.",
)
args = parser.parse_args()

if not args.experiment or Path(args.experiment).name != args.experiment:
    parser.error("--experiment must be a single folder name.")

known_experiments = {
    "original_images": TEST_IMAGES_DIR / "images",
    "birds_only": TEST_IMAGES_DIR / "only_birds",
}
if args.input_dir is not None:
    image_dir = args.input_dir
    if not image_dir.is_absolute():
        image_dir = SCRIPT_DIR / image_dir
elif args.experiment in known_experiments:
    image_dir = known_experiments[args.experiment]
else:
    parser.error(
        f"Use --input-dir to specify images for experiment '{args.experiment}'."
    )

experiment_output_dir = OUTPUT_DIR / args.experiment

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(CHECKPOINT_PATH, device)

resize = transforms.Resize(256)
center_crop = transforms.CenterCrop(224)
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

# Grad-CAM uses activations and their gradients from ResNet's final residual block.
captured = {}


def capture_activation(module, module_input, module_output):
    captured["activation"] = module_output
    module_output.register_hook(
        lambda gradient: captured.__setitem__("gradient", gradient)
    )


hook = model.layer4[-1].register_forward_hook(capture_activation)

image_paths = sorted(
    path
    for path in image_dir.iterdir()
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)
if not image_paths:
    hook.remove()
    raise FileNotFoundError(f"No supported images found in {image_dir}")

experiment_output_dir.mkdir(parents=True, exist_ok=True)
print(
    f"Loaded model on {device}. Experiment: {args.experiment}. "
    f"Saving heatmaps to {experiment_output_dir}:\n"
)

predictions_path = experiment_output_dir / "predictions.csv"
try:
    with predictions_path.open("w", newline="", encoding="utf-8") as predictions_file:
        writer = csv.DictWriter(
            predictions_file,
            fieldnames=[
                "image",
                "predicted_class",
                "confidence_percent",
                "landbird_percent",
                "waterbird_percent",
                "heatmap_image",
            ],
        )
        writer.writeheader()

        for image_path in image_paths:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                display_image = center_crop(resize(image))
                input_tensor = normalize(to_tensor(display_image)).unsqueeze(0).to(device)

            model.zero_grad(set_to_none=True)
            captured.clear()
            logits = model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted_index = int(probabilities.argmax().item())
            probability = float(probabilities[predicted_index].item())
            logits[0, predicted_index].backward()

            activation = captured["activation"]
            gradient = captured["gradient"]
            channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (channel_weights * activation).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(
                cam,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam = cam.detach().cpu().numpy()
            cam_max = float(cam.max())
            if cam_max > 0:
                cam /= cam_max

            # A simple blue-to-red color map makes low and high activation easy to compare.
            heatmap_rgb = np.stack(
                (
                    np.clip(1.5 - np.abs(4 * cam - 3), 0, 1),
                    np.clip(1.5 - np.abs(4 * cam - 2), 0, 1),
                    np.clip(1.5 - np.abs(4 * cam - 1), 0, 1),
                ),
                axis=-1,
            )
            heatmap_image = Image.fromarray((heatmap_rgb * 255).astype(np.uint8))
            overlay = Image.blend(display_image, heatmap_image, alpha=0.45)

            result = Image.new("RGB", (448, 250), "white")
            draw = ImageDraw.Draw(result)
            class_name = CLASS_NAMES[predicted_index]
            draw.text(
                (8, 5),
                f"Prediction: {class_name} ({probability:.1%})",
                fill="black",
            )
            draw.text((8, 25), "Input", fill="black")
            draw.text((232, 25), "Grad-CAM overlay", fill="black")
            result.paste(display_image, (0, 42))
            result.paste(overlay, (224, 42))

            output_path = experiment_output_dir / f"{image_path.stem}_gradcam.png"
            result.save(output_path)
            writer.writerow(
                {
                    "image": image_path.name,
                    "predicted_class": class_name,
                    "confidence_percent": f"{probability * 100:.2f}",
                    "landbird_percent": f"{float(probabilities[0].item()) * 100:.2f}",
                    "waterbird_percent": f"{float(probabilities[1].item()) * 100:.2f}",
                    "heatmap_image": output_path.name,
                }
            )
            print(
                f"{image_path.name}: {class_name} ({probability:.1%}) "
                f"-> {output_path.name}"
            )
finally:
    hook.remove()

print(f"\nPredictions saved to {predictions_path}")
