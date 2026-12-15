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
EXP2_DIR = BASE / "results" / "exp2_with_background"
QUANT_DIR = BASE / "results" / "quantitative"
SCALES = [30, 95]

WATER = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def run_shap_waterfall() -> None:
    """Compute Region SHAP (BG vs. FG) for 30% vs. 95% With Background, export Excel, and plot waterfall."""
    QUANT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)
    model.eval()

    img_root, npy_dir = EXP2_DIR / "images", EXP2_DIR / "npy"
    rows = []
    for bird_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        bird = bird_dir.name
        true_cls = "landbird" if "warbler" in bird.lower() else "waterbird"
        bg_224 = np.array(Image.open(bird_dir / f"{bird}_00pct_bg_only.jpg").convert("RGB").resize((224, 224))).astype(int)

        for pct in SCALES:
            img = Image.open(bird_dir / f"{bird}_{pct:02d}pct.jpg").convert("RGB")
            img_224 = np.array(img.resize((224, 224))).astype(int)
            bird_mask = np.abs(img_224 - bg_224).max(axis=2) > 15

            with torch.no_grad():
                logits = model(to_tensor(img).unsqueeze(0).to(device))[0]
            fx = float(logits[WATER] - logits[LAND])

            shap_map = np.load(npy_dir / f"shap_{bird}_{pct:02d}pct.npy")
            bird_shap = float(shap_map[bird_mask].sum())
            bg_shap = float(shap_map[~bird_mask].sum())
            rows.append({
                "bird": bird,
                "true_class": true_cls,
                "scale_pct": pct,
                "base_value": round(fx - bird_shap - bg_shap, 3),
                "bg_shap": round(bg_shap, 3),
                "bird_shap": round(bird_shap, 3),
                "fx_logit_diff": round(fx, 3),
            })

    df = pd.DataFrame(rows)
    xlsx_path = QUANT_DIR / "shap_waterfall.xlsx"
    df.to_excel(xlsx_path, sheet_name="SHAP_Waterfall_Data", index=False)

    birds = sorted(df["bird"].unique())
    fig, axes = plt.subplots(2, len(birds), figsize=(21.0, 8.2), sharex=True)
    for row_i, pct in enumerate(SCALES):
        for col_i, bird in enumerate(birds):
            ax = axes[row_i, col_i]
            r = df[(df["bird"] == bird) & (df["scale_pct"] == pct)].iloc[0]
            base, bg_val, bird_val, fx = r["base_value"], r["bg_shap"], r["bird_shap"], r["fx_logit_diff"]

            curr = base
            for y, val in enumerate([bg_val, bird_val]):
                color = "#FF0051" if val >= 0 else "#008BFB"
                ax.barh(y, val, left=curr, height=0.55, color=color, alpha=0.92)
                if abs(val) >= 5.2:
                    ax.text(curr + val / 2, y, f"{val:+.2f}", va="center", ha="center", color="white", fontsize=11, fontweight="bold")
                else:
                    ax.text(curr + val + (0.45 if val >= 0 else -0.45), y, f"{val:+.2f}",
                            va="center", ha="left" if val >= 0 else "right", color=color, fontsize=11, fontweight="bold")
                curr += val

            ok = ("waterbird" if fx > 0 else "landbird") == r["true_class"]
            fx_color = "#1E7A3E" if ok else "#C5221F"
            ax.axvline(base, color="#888888", linestyle=":", linewidth=1.2, ymin=0.04, ymax=0.28)
            ax.axvline(fx, color="#333333", linestyle="--", linewidth=1.2, ymin=0.72, ymax=0.98)
            ax.axvline(0.0, color="black", linewidth=1.2, alpha=0.6)
            ax.text(base, -0.58, f"E[f(X)]={base:+.2f}", ha="center", va="top", fontsize=10.5, color="#444444")
            ax.text(fx, 1.52, f"f(x)={fx:+.2f} ({'W' if fx > 0 else 'L'})", ha="center", va="bottom",
                    fontsize=11, fontweight="bold", color=fx_color)

            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Background (BG)", "Bird (FG)"] if col_i == 0 else [], fontsize=11)
            ax.tick_params(axis="x", labelsize=11)
            ax.set_ylim(-0.85, 2.02)
            ax.set_title(bird.replace("_", " "), fontsize=12, fontweight="bold", color=fx_color, pad=12)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="x", alpha=0.2)
        axes[row_i, 0].set_ylabel(f"With BG ({pct}%)", fontsize=12, fontweight="bold")

    axes[0, 0].set_xlim(-17.0, 19.0)
    for col_i in range(len(birds)):
        axes[1, col_i].set_xlabel("logit(W) - logit(L)", fontsize=11)

    fig.suptitle(
        "Region SHAP Waterfall\nAll 5 Birds With Real Background: Small (30%) vs. Large (95%)",
        fontsize=15, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_png = QUANT_DIR / "05_shap_waterfall_all_birds_30_vs_95.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[SHAP Waterfall] Excel: {xlsx_path}")
    print(f"[SHAP Waterfall] Plot : {out_png}")


if __name__ == "__main__":
    run_shap_waterfall()
