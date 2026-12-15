from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "waterbirds_erm_resnet18_biased.pt"
QUANT_DIR = BASE / "results" / "quantitative"
EXPERIMENTS = [
    ("no_background", "No Background (Plain Gray)", BASE / "results" / "exp1_no_background"),
    ("with_background", "With Real Background", BASE / "results" / "exp2_with_background"),
]
SCALES = [30, 50, 75, 95]
GRAY = (124, 116, 104)

WATER = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def run_scale_curves() -> None:
    """Evaluate 30%–95% images, export Excel table, and save Scale Comparison Curves plot."""
    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)
    model.eval()

    # 0% blank gray baseline
    blank = Image.new("RGB", (448, 448), GRAY)
    with torch.no_grad():
        l0 = model(to_tensor(blank).unsqueeze(0).to(device))[0]
    gray_0_diff = float(l0[WATER] - l0[LAND])

    rows = []
    for exp_key, _, exp_dir in EXPERIMENTS:
        for bird_dir in sorted(p for p in (exp_dir / "images").iterdir() if p.is_dir()):
            bird = bird_dir.name
            true_cls = "landbird" if "warbler" in bird.lower() else "waterbird"
            for pct in SCALES:
                img = Image.open(bird_dir / f"{bird}_{pct:02d}pct.jpg").convert("RGB")
                with torch.no_grad():
                    logits = model(to_tensor(img).unsqueeze(0).to(device))[0]
                    probs = torch.softmax(logits, dim=0)
                pred_idx = probs.argmax().item()
                pred_name = CLASS_NAMES[pred_idx]
                rows.append({
                    "experiment": exp_key,
                    "bird": bird,
                    "true_class": true_cls,
                    "scale_pct": pct,
                    "pred_class": pred_name,
                    "correct": int(pred_name == true_cls),
                    "confidence_pct": round(float(probs[pred_idx]) * 100, 2),
                    "logit_diff": round(float(logits[WATER] - logits[LAND]), 3),
                })

    df = pd.DataFrame(rows)
    xlsx_path = QUANT_DIR / "scale_curves.xlsx"
    df.to_excel(xlsx_path, sheet_name="Scale_Curves_Data", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    for ax, (exp_key, exp_label, _) in zip(axes, EXPERIMENTS):
        for bird, grp in df[df["experiment"] == exp_key].groupby("bird"):
            ax.plot(grp["scale_pct"], grp["logit_diff"], marker="o", linewidth=2.4, markersize=6.5, label=bird.replace("_", " "))
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.3)
        if exp_key == "no_background":
            ax.axhline(gray_0_diff, color="gray", linestyle=":", linewidth=1.6, label=f"0% blank gray ({gray_0_diff:+.2f})")
        ax.set_title(f"{exp_label} (30%–95%)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Bird size (% of canvas)", fontsize=11.5)
        ax.set_xticks(SCALES)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("logit(waterbird) - logit(landbird)", fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=11, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.11, 1, 1])
    out_png = QUANT_DIR / "01_scale_comparison_curves.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[Scale Curves] Excel: {xlsx_path}")
    print(f"[Scale Curves] Plot : {out_png}")


if __name__ == "__main__":
    run_scale_curves()
