import csv
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import (
    load_model,
    CLASS_NAMES,
)

SCRIPT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = SCRIPT_DIR / "waterbirds_erm_resnet18_biased.pt"
TEST_IMAGES_DIR = SCRIPT_DIR / "Test Images"
IMAGE_DIR = TEST_IMAGES_DIR / "images"
ONLY_BIRDS_DIR = TEST_IMAGES_DIR / "only_birds"
RESULTS_DIR = SCRIPT_DIR / "quantitative_results" / "prediction_score_comparison"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TRUE_CLASS_BY_SPECIES = {
    "Cape_May_Warbler": "landbird",
    "Common_Tern": "waterbird",
    "Slaty_Backed_Gull": "waterbird",
    "Sooty_Albatross": "waterbird",
    "White_Pelican": "waterbird",
}

preprocess = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = load_model(
    CHECKPOINT_PATH,
    device,
)

def get_true_class(image_path):
    species = next(
        (
            name
            for name in TRUE_CLASS_BY_SPECIES
            if image_path.stem.startswith(f"{name}_")
        ),
        None,
    )
    if species is None:
        raise ValueError(f"No ground-truth class configured for {image_path.name}")
    return TRUE_CLASS_BY_SPECIES[species]


def get_image_paths(image_dir):
    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in {image_dir}")
    return image_paths


run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
run_dir = RESULTS_DIR / run_name
run_dir.mkdir(parents=True, exist_ok=False)
results_path = run_dir / "predictions.csv"

experiments = (
    ("original_images", IMAGE_DIR),
    ("only_birds", ONLY_BIRDS_DIR),
)

with results_path.open("w", newline="", encoding="utf-8") as results_file:
    writer = csv.DictWriter(
        results_file,
        fieldnames=[
            "experiment",
            "image",
            "true_class",
            "predicted_class",
            "confidence_percent",
            "landbird_percent",
            "waterbird_percent",
            "correct",
        ],
    )
    writer.writeheader()

    for experiment_name, image_dir in experiments:
        image_paths = get_image_paths(image_dir)
        print(
            f"\n--- {experiment_name} ({len(image_paths)} images) on {device} ---\n"
        )

        with torch.inference_mode():
            for image_path in image_paths:
                with Image.open(image_path) as image:
                    input_tensor = (
                        preprocess(image.convert("RGB")).unsqueeze(0).to(device)
                    )

                probabilities = torch.softmax(model(input_tensor)[0], dim=0).cpu()
                predicted_index = int(probabilities.argmax())
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100
                landbird_percent = float(probabilities[0]) * 100
                waterbird_percent = float(probabilities[1]) * 100
                true_class = get_true_class(image_path)

                writer.writerow(
                    {
                        "experiment": experiment_name,
                        "image": image_path.name,
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "confidence_percent": f"{confidence:.2f}",
                        "landbird_percent": f"{landbird_percent:.2f}",
                        "waterbird_percent": f"{waterbird_percent:.2f}",
                        "correct": predicted_class == true_class,
                    }
                )

                scores = ", ".join(
                    f"{CLASS_NAMES[index]}: {float(probability) * 100:.1f}%"
                    for index, probability in enumerate(probabilities)
                )
                print(
                    f"{image_path.name}: {predicted_class} "
                    f"({confidence:.1f}%) | {scores}"
                )

print(f"\nPredictions saved to {results_path}")