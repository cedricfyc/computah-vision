"""Guided Backpropagation (Springenberg et al., 2015) for Assignment 1 (Waterbirds).

Saves all results separately from Grad-CAM and SHAP in `results/guided_backprop/`:
  - results/guided_backprop/customer_images/     (original 5 customer images)
  - results/guided_backprop/exp1_no_background/  (plain gray, 30%–95%)
  - results/guided_backprop/exp2_with_background/ (real backgrounds, 30%–95%)

Usage:
    python guided_backprop.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

# ---------- Settings ----------
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "waterbirds_erm_resnet18_biased.pt"
OUT_ROOT = BASE / "results" / "guided_backprop"

SCALES = [30, 50, 75, 95]
IMG_EXTS = {".jpg", ".jpeg", ".png"}

WATER = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def attach_guided_relu_hooks(model: nn.Module) -> None:
    """Modify ReLU backward pass to keep only positive gradients (Guided Backpropagation)."""
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
            module.register_full_backward_hook(
                lambda m, grad_in, grad_out: (torch.clamp(grad_in[0], min=0.0),)
            )


def guided_backprop(img: Image.Image, model: nn.Module, device: torch.device):
    """Compute Guided Backpropagation map for the predicted class."""
    x = to_tensor(img).unsqueeze(0).to(device).requires_grad_(True)
    logits = model(x)
    probs = torch.softmax(logits[0], dim=0)
    pred_idx = probs.argmax().item()
    conf = float(probs[pred_idx].item())
    logit_diff = float((logits[0, WATER] - logits[0, LAND]).item())

    model.zero_grad()
    logits[0, pred_idx].backward()

    # Standard gray-centered RGB visualization of Guided Backprop gradients
    gb = x.grad[0].detach().cpu().numpy().transpose(1, 2, 0)  # (224, 224, 3)
    gb = gb - gb.mean()
    gb = gb / (gb.std() + 1e-8) * 0.15 + 0.5
    gb = np.clip(gb, 0.0, 1.0)
    return CLASS_NAMES[pred_idx], conf, logit_diff, gb


def save_panel(rows: list[dict], save_path: Path, title: str) -> None:
    """Save 2-row figure: Row 1 = Image, Row 2 = Guided Backpropagation."""
    fig, axes = plt.subplots(2, len(rows), figsize=(3.4 * len(rows), 6.8), squeeze=False)
    for col, r in enumerate(rows):
        ok = r["pred"] == r["true"]
        axes[0, col].imshow(r["img"])
        axes[0, col].set_title(
            f"{r['label']}\n{r['pred']} {r['conf']:.1%}, logit {r['diff']:+.2f} ({'correct' if ok else 'WRONG'})",
            fontsize=8,
            color="green" if ok else "red",
        )
        axes[1, col].imshow(r["gb"])

    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].text(-0.06, 0.5, "Image", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.06, 0.5, "Guided Backprop", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")

    fig.suptitle(title, fontsize=11, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def run_guided_backprop() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)
    model.eval()
    attach_guided_relu_hooks(model)

    # 1. Original 5 customer images
    cust_out = OUT_ROOT / "customer_images"
    cust_out.mkdir(parents=True, exist_ok=True)
    cust_rows = []
    for p in sorted((BASE / "data" / "customer_images").iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        bird = p.stem.rsplit("_", 2)[0]
        true_cls = "landbird" if "warbler" in bird.lower() else "waterbird"
        img = Image.open(p).convert("RGB")
        pred, conf, diff, gb = guided_backprop(img, model, device)
        cust_rows.append({
            "label": bird, "true": true_cls, "img": img.resize((224, 224)),
            "pred": pred, "conf": conf, "diff": diff, "gb": gb,
        })
    save_panel(cust_rows, cust_out / "guided_backprop_customer_5_images.png", "Guided Backpropagation — Original 5 Customer Images")

    # 2. Both scaled experiments (30%–95%)
    experiments = [
        ("exp1_no_background", "Scale Only (Plain Gray, 30%–95%)", BASE / "results" / "exp1_no_background" / "images"),
        ("exp2_with_background", "Scale + Background (30%–95%)", BASE / "results" / "exp2_with_background" / "images"),
    ]
    for exp_key, exp_title, img_root in experiments:
        out_dir = OUT_ROOT / exp_key
        out_dir.mkdir(parents=True, exist_ok=True)

        for bird_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
            bird = bird_dir.name
            true_cls = "landbird" if "warbler" in bird.lower() else "waterbird"
            rows = []
            for pct in SCALES:
                img = Image.open(bird_dir / f"{bird}_{pct:02d}pct.jpg").convert("RGB")
                pred, conf, diff, gb = guided_backprop(img, model, device)
                rows.append({
                    "label": f"{pct}% of canvas", "true": true_cls, "img": img.resize((224, 224)),
                    "pred": pred, "conf": conf, "diff": diff, "gb": gb,
                })
            save_panel(rows, out_dir / f"guided_backprop_{bird}.png", f"{bird} (true: {true_cls}) — {exp_title}")

    print("\n[Guided Backpropagation Complete] Exact output folder locations:")
    print(f"  - customer_images     : {OUT_ROOT / 'customer_images'}")
    print(f"  - exp1_no_background  : {OUT_ROOT / 'exp1_no_background'}")
    print(f"  - exp2_with_background: {OUT_ROOT / 'exp2_with_background'}")


if __name__ == "__main__":
    run_guided_backprop()
