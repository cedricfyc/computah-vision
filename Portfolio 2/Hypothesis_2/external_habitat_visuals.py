"""Grad-CAM, Logit-SHAP, and Guided Backpropagation on `data/external_habitat_test/`.

Saves all outputs separately from the main experiments in:
    results/external_habitat_visuals/

Usage:
    python external_habitat_visuals.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

# ---------- Settings ----------
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "waterbirds_erm_resnet18_biased.pt"
EXT_DIR = BASE / "data" / "external_habitat_test"
OUT_DIR = BASE / "results" / "external_habitat_visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

WATER = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
to_tensor = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])

GROUPS = [
    ("Slaty_Backed_Gull", "waterbird", [
        ("Land", "Slaty_Backed_Gull_land.jpg"),
        ("Mixed", "Slaty_Backed_Gull_mix.jpg"),
        ("Water", "Slaty_backed_Gull_water.jpg"),
    ]),
    ("Sooty_Albatross", "waterbird", [
        ("Land", "Sooty_Albatross_with_land.jpg"),
        ("Mixed", "Sooty_Albatross_with_mix.jpg"),
        ("Water", "Sooty_Albatross_with_water.jpg"),
    ]),
    ("Cape_May_Warbler", "landbird", [
        ("Land", "Cape_May_Warbler_land.jpg"),
        ("Water", "Cape_May_Warbler_water.jpg"),
    ]),
]


def compute_shap(img_224: Image.Image, model: nn.Module, device: torch.device) -> np.ndarray:
    """Compute signed Partition SHAP on logit(waterbird) - logit(landbird)."""
    def predict_logit_diff(images):
        t = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        with torch.no_grad():
            logits = model(normalize(t).to(device))
            return (logits[:, WATER] - logits[:, LAND]).cpu().numpy()[:, None]

    arr = np.array(img_224)
    explainer = shap.Explainer(predict_logit_diff, shap.maskers.Image("blur(64,64)", arr.shape))
    vals = explainer(arr[None], max_evals=500, batch_size=50, silent=True)
    return vals.values[0, :, :, :, 0].sum(axis=-1)


def attach_guided_relu_hooks(model: nn.Module) -> None:
    """Clamp negative ReLU gradients during backward pass (Guided Backpropagation)."""
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
            module.register_full_backward_hook(
                lambda m, grad_in, grad_out: (torch.clamp(grad_in[0], min=0.0),)
            )


def compute_guided_backprop(img: Image.Image, gb_model: nn.Module, device: torch.device, pred_idx: int) -> np.ndarray:
    x = to_tensor(img).unsqueeze(0).to(device).requires_grad_(True)
    logits = gb_model(x)
    gb_model.zero_grad()
    logits[0, pred_idx].backward()

    gb = x.grad[0].detach().cpu().numpy().transpose(1, 2, 0)
    gb = gb - gb.mean()
    gb = gb / (gb.std() + 1e-8) * 0.15 + 0.5
    return np.clip(gb, 0.0, 1.0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Separate model instances so Guided Backprop ReLU hooks never affect Grad-CAM
    model = load_model(MODEL_PATH, device)
    model.eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    gb_model = load_model(MODEL_PATH, device)
    gb_model.eval()
    attach_guided_relu_hooks(gb_model)

    for bird_name, true_cls, items in GROUPS:
        rows = []
        for bg_label, filename in items:
            path = EXT_DIR / filename
            img = Image.open(path).convert("RGB")
            img_224 = img.resize((224, 224))
            x = to_tensor(img).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(x)[0]
                probs = torch.softmax(logits, dim=0)
            pred_idx = probs.argmax().item()
            pred_name = CLASS_NAMES[pred_idx]
            conf = float(probs[pred_idx])
            diff = float(logits[WATER] - logits[LAND])

            print(f"Processing {filename:32s} -> {pred_name:9s} {conf:6.2%} (logit {diff:+6.2f})")

            gcam = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred_idx)])[0]
            shap_map = compute_shap(img_224, model, device)
            gb_map = compute_guided_backprop(img, gb_model, device, pred_idx)

            rows.append({
                "bg": bg_label, "img": img_224, "pred": pred_name, "conf": conf,
                "diff": diff, "ok": pred_name == true_cls,
                "gcam": gcam, "shap": shap_map, "gb": gb_map,
            })

        # Plot 4 rows: Image | Grad-CAM | Logit-SHAP | Guided Backprop
        fig, axes = plt.subplots(4, len(rows), figsize=(3.6 * len(rows) + 1.2, 13.0), squeeze=False)
        shap_limit = max(np.abs(r["shap"]).max() for r in rows) + 1e-8

        for col, r in enumerate(rows):
            axes[0, col].imshow(r["img"])
            axes[0, col].set_title(
                f"{r['bg']} background\n{r['pred']} {r['conf']:.1%}, logit {r['diff']:+.2f} ({'correct' if r['ok'] else 'WRONG'})",
                fontsize=8.5,
                color="green" if r["ok"] else "red",
            )
            axes[1, col].imshow(show_cam_on_image(np.array(r["img"]) / 255.0, r["gcam"], use_rgb=True))
            axes[2, col].imshow(r["img"].convert("L"), cmap="gray", alpha=0.4)
            im = axes[2, col].imshow(
                r["shap"], cmap=shap.plots.colors.red_transparent_blue, vmin=-shap_limit, vmax=shap_limit
            )
            axes[3, col].imshow(r["gb"])

        for ax in axes.ravel():
            ax.axis("off")
        for row_i, lbl in enumerate(["Image", "Grad-CAM", "SHAP (logit diff)", "Guided Backprop"]):
            axes[row_i, 0].text(
                -0.06, 0.5, lbl, transform=axes[row_i, 0].transAxes,
                rotation=90, va="center", ha="right", fontsize=9.5,
            )

        fig.suptitle(f"{bird_name} (true: {true_cls}) — External Online Habitat Test", fontsize=12, y=0.985)
        fig.colorbar(
            im, ax=axes[2, :], location="right", fraction=0.025, pad=0.02,
            label="red = waterbird, blue = landbird",
        )
        plt.savefig(OUT_DIR / f"external_{bird_name}.png", dpi=200, bbox_inches="tight")
        plt.close()

    print(f"\n[External Habitat Visuals Complete] Saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
