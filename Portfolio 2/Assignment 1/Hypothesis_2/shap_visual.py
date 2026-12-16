import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "waterbirds_erm_resnet18_biased.pt"
EXPERIMENTS = [
    ("no_background", "Scale Only (Plain Gray, 30%–95%)", BASE / "results" / "exp1_no_background"),
    ("with_background", "Scale + Background (30%–95%)", BASE / "results" / "exp2_with_background"),
]
SCALES = [30, 50, 75, 95]

WATER = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
to_tensor = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])


def run_shap(recompute: bool = False) -> None:
    """Compute and save separate Logit-SHAP plots (Image + Logit-SHAP) for both experiments."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)
    model.eval()

    def predict_logit_diff(images):
        t = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        with torch.no_grad():
            logits = model(normalize(t).to(device))
            return (logits[:, WATER] - logits[:, LAND]).cpu().numpy()[:, None]

    for exp_key, exp_label, exp_dir in EXPERIMENTS:
        img_root = exp_dir / "images"
        out_dir = exp_dir / "plots" / "shap"
        npy_dir = exp_dir / "npy"
        out_dir.mkdir(parents=True, exist_ok=True)
        npy_dir.mkdir(parents=True, exist_ok=True)

        for bird_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
            bird = bird_dir.name
            true_cls = "landbird" if "warbler" in bird.lower() else "waterbird"
            rows = []

            for pct in SCALES:
                img = Image.open(bird_dir / f"{bird}_{pct:02d}pct.jpg").convert("RGB")
                img_224 = img.resize((224, 224))
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(x)[0]
                    probs = torch.softmax(logits, dim=0)
                pred_idx = probs.argmax().item()

                shap_f = npy_dir / f"shap_{bird}_{pct:02d}pct.npy"
                if (not recompute) and shap_f.exists():
                    shap_map = np.load(shap_f)
                else:
                    arr = np.array(img_224)
                    explainer = shap.Explainer(predict_logit_diff, shap.maskers.Image("blur(64,64)", arr.shape))
                    vals = explainer(arr[None], max_evals=1500, batch_size=50, silent=True)
                    shap_map = vals.values[0, :, :, :, 0].sum(axis=-1)
                    np.save(shap_f, shap_map)

                rows.append({
                    "pct": pct, "img": img_224, "pred": CLASS_NAMES[pred_idx],
                    "conf": float(probs[pred_idx]), "diff": float(logits[WATER] - logits[LAND]), "shap": shap_map,
                })

            fig, axes = plt.subplots(2, len(rows), figsize=(17.0, 7.6), squeeze=False)
            limit = max(np.abs(r["shap"]).max() for r in rows) + 1e-8
            for col, r in enumerate(rows):
                ok = r["pred"] == true_cls
                axes[0, col].imshow(r["img"])
                axes[0, col].set_title(
                    f"{r['pct']}% of canvas\n{r['pred']} {r['conf']:.1%}, logit {r['diff']:+.2f} ({'correct' if ok else 'WRONG'})",
                    fontsize=11, color="green" if ok else "red", pad=8,
                )
                axes[1, col].imshow(r["img"].convert("L"), cmap="gray", alpha=0.4)
                im = axes[1, col].imshow(r["shap"], cmap=shap.plots.colors.red_transparent_blue, vmin=-limit, vmax=limit)

            for ax in axes.ravel():
                ax.axis("off")
            for row_i, lbl in enumerate(["Image", "Logit-SHAP"]):
                axes[row_i, 0].text(-0.06, 0.5, lbl, transform=axes[row_i, 0].transAxes,
                                    rotation=90, va="center", ha="right", fontsize=11, fontweight="bold")

            fig.suptitle(f"Logit-SHAP: {bird.replace('_', ' ')} (true: {true_cls})\n{exp_label}",
                         fontsize=12, fontweight="bold", y=0.99)
            plt.tight_layout(rect=[0.02, 0, 0.94, 0.92])
            cbar = fig.colorbar(im, ax=axes[1, :], location="right", fraction=0.022, pad=0.02)
            cbar.set_label("red = waterbird, blue = landbird", fontsize=11)
            cbar.ax.tick_params(labelsize=11)
            plt.savefig(out_dir / f"{exp_key}_shap_{bird}.png", dpi=200, bbox_inches="tight")
            plt.close()

        print(f"[Logit-SHAP | {exp_key}] saved in: {out_dir}")


if __name__ == "__main__":
    run_shap(recompute="--recompute" in sys.argv)
