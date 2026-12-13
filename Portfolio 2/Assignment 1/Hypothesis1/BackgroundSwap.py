import csv
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model


SCRIPT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = SCRIPT_DIR / "waterbirds_erm_resnet18_biased.pt"
TEST_IMAGES_DIR = SCRIPT_DIR / "Test Images"
BIRD_DIR = TEST_IMAGES_DIR / "only_birds"
BACKGROUND_DIR = TEST_IMAGES_DIR / "only_bg"
RESULTS_DIR = SCRIPT_DIR / "quantitative_results"
PREDICTION_RESULTS_DIR = RESULTS_DIR / "prediction_score_comparison"
FLIP_RATE_RESULTS_DIR = RESULTS_DIR / "flip_rate_analysis"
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(CHECKPOINT_PATH, device)

bird_paths = sorted(
    path
    for path in BIRD_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)
background_paths = sorted(
    path
    for path in BACKGROUND_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)
if not bird_paths:
    raise FileNotFoundError(f"No supported bird cutouts found in {BIRD_DIR}")
if not background_paths:
    raise FileNotFoundError(f"No supported backgrounds found in {BACKGROUND_DIR}")

flip_counts_by_background = {
    background_path.stem: {
        "comparisons": 0,
        "flips": 0,
        "flipped_birds": set(),
    }
    for background_path in background_paths
}
flipped_birds = set()
flip_details = []

run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
prediction_run_dir = PREDICTION_RESULTS_DIR / run_name
flip_rate_run_dir = FLIP_RATE_RESULTS_DIR / run_name
composites_dir = prediction_run_dir / "composites"
composites_dir.mkdir(parents=True, exist_ok=False)
flip_rate_run_dir.mkdir(parents=True, exist_ok=False)

results_path = prediction_run_dir / "predictions.csv"
with results_path.open("w", newline="", encoding="utf-8") as results_file:
    writer = csv.DictWriter(
        results_file,
        fieldnames=[
            "bird_image",
            "background",
            "true_class",
            "predicted_class",
            "confidence_percent",
            "landbird_percent",
            "waterbird_percent",
            "correct",
            "composite_image",
        ],
    )
    writer.writeheader()

    with torch.inference_mode():
        for bird_path in bird_paths:
            species = bird_path.stem.rsplit("_", 1)[0]
            true_class = TRUE_CLASS_BY_SPECIES.get(species)
            if true_class is None:
                raise ValueError(f"No ground-truth class configured for {bird_path.name}")

            with Image.open(bird_path) as source:
                bird = source.convert("RGB")

            variants = [("original_black", bird.copy())]
            baseline_prediction = None
            for background_path in background_paths:
                with Image.open(background_path) as source:
                    background = ImageOps.fit(
                        source.convert("RGB"),
                        bird.size,
                        method=Image.Resampling.LANCZOS,
                    )

                mask = bird.convert("L").point(
                    lambda value: 255 if value > 12 else 0
                )
                composite = background.copy()
                composite.paste(bird, (0, 0), mask)
                variants.append((background_path.stem, composite))

            for background_name, composite in variants:
                composite_name = (
                    f"{bird_path.stem}__{background_name}.png"
                )
                composite_path = composites_dir / composite_name
                composite.save(composite_path)

                input_tensor = (
                    preprocess(composite).unsqueeze(0).to(device)
                )
                probabilities = torch.softmax(
                    model(input_tensor)[0],
                    dim=0,
                ).cpu()
                predicted_index = int(probabilities.argmax())
                predicted_class = CLASS_NAMES[predicted_index]
                confidence = float(probabilities[predicted_index]) * 100
                landbird_percent = float(probabilities[0]) * 100
                waterbird_percent = float(probabilities[1]) * 100
                if background_name == "original_black":
                    baseline_prediction = predicted_class
                    flip_from_original_black = False
                else:
                    if baseline_prediction is None:
                        raise RuntimeError(
                            f"Missing original_black prediction for {bird_path.name}"
                        )
                    flip_from_original_black = (
                        predicted_class != baseline_prediction
                    )
                    background_counts = flip_counts_by_background[background_name]
                    background_counts["comparisons"] += 1
                    if flip_from_original_black:
                        background_counts["flips"] += 1
                        background_counts["flipped_birds"].add(bird_path.name)
                        flipped_birds.add(bird_path.name)
                    flip_details.append(
                        {
                            "bird_image": bird_path.name,
                            "baseline_background": "original_black",
                            "baseline_prediction": baseline_prediction,
                            "background": background_name,
                            "predicted_class": predicted_class,
                            "flip_from_original_black": flip_from_original_black,
                        }
                    )

                writer.writerow(
                    {
                        "bird_image": bird_path.name,
                        "background": background_name,
                        "true_class": true_class,
                        "predicted_class": predicted_class,
                        "confidence_percent": f"{confidence:.2f}",
                        "landbird_percent": f"{landbird_percent:.2f}",
                        "waterbird_percent": f"{waterbird_percent:.2f}",
                        "correct": predicted_class == true_class,
                        "composite_image": f"composites/{composite_name}",
                    }
                )
                print(
                    f"{bird_path.name} on {background_name}: "
                    f"{predicted_class} ({confidence:.1f}%)"
                )

details_path = flip_rate_run_dir / "flip_rate_details.csv"
with details_path.open("w", newline="", encoding="utf-8") as details_file:
    writer = csv.DictWriter(
        details_file,
        fieldnames=[
            "bird_image",
            "baseline_background",
            "baseline_prediction",
            "background",
            "predicted_class",
            "flip_from_original_black",
        ],
    )
    writer.writeheader()
    writer.writerows(flip_details)

summary_path = flip_rate_run_dir / "flip_rate_summary.csv"
total_comparisons = sum(
    counts["comparisons"] for counts in flip_counts_by_background.values()
)
total_flips = sum(counts["flips"] for counts in flip_counts_by_background.values())
with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
    writer = csv.DictWriter(
        summary_file,
        fieldnames=[
            "background",
            "comparisons",
            "class_flips",
            "flip_rate_percent",
            "birds_with_flip",
            "birds_tested",
        ],
    )
    writer.writeheader()
    for background_name, counts in flip_counts_by_background.items():
        comparisons = counts["comparisons"]
        flip_rate = counts["flips"] / comparisons * 100 if comparisons else 0
        writer.writerow(
            {
                "background": background_name,
                "comparisons": comparisons,
                "class_flips": counts["flips"],
                "flip_rate_percent": f"{flip_rate:.2f}",
                "birds_with_flip": len(counts["flipped_birds"]),
                "birds_tested": len(bird_paths),
            }
        )
    overall_flip_rate = (
        total_flips / total_comparisons * 100 if total_comparisons else 0
    )
    writer.writerow(
        {
            "background": "ALL_SWAPS",
            "comparisons": total_comparisons,
            "class_flips": total_flips,
            "flip_rate_percent": f"{overall_flip_rate:.2f}",
            "birds_with_flip": len(flipped_birds),
            "birds_tested": len(bird_paths),
        }
    )

print(
    f"\nOverall flip-rate vs original_black: "
    f"{total_flips}/{total_comparisons} = {overall_flip_rate:.2f}% "
    f"({len(flipped_birds)}/{len(bird_paths)} birds affected)"
)
print(f"Prediction and score results saved to {results_path}")
print(f"Flip-rate details saved to {details_path}")
print(f"Flip-rate summary saved to {summary_path}")
print(f"Composite images saved to {composites_dir}")
