import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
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

to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def run_gradcam(recompute: bool = False) -> None:
    """Compute and save separate Grad-CAM plots (Image + Grad-CAM) for both experiments."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODEL_PATH, device)
    model.eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    for exp_key, exp_label, exp_dir in EXPERIMENTS:
        img_root = exp_dir / "images"
        out_dir = exp_dir / "plots" / "gradcam"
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

                gcam_f = npy_dir / f"gradcam_{bird}_{pct:02d}pct.npy"
                if (not recompute) and gcam_f.exists():
                    gcam = np.load(gcam_f)
                else:
                    gcam = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred_idx)])[0]
                    np.save(gcam_f, gcam)

                rows.append({
                    "pct": pct, "img": img_224, "pred": CLASS_NAMES[pred_idx],
                    "conf": float(probs[pred_idx]), "diff": float(logits[WATER] - logits[LAND]), "gcam": gcam,
                })

            fig, axes = plt.subplots(2, len(rows), figsize=(16.0, 7.6), squeeze=False)
            for col, r in enumerate(rows):
                ok = r["pred"] == true_cls
                axes[0, col].imshow(r["img"])
                axes[0, col].set_title(
                    f"{r['pct']}% of canvas\n{r['pred']} {r['conf']:.1%}, logit {r['diff']:+.2f} ({'correct' if ok else 'WRONG'})",
                    fontsize=11, color="green" if ok else "red", pad=8,
                )
                axes[1, col].imshow(show_cam_on_image(np.array(r["img"]) / 255.0, r["gcam"], use_rgb=True))

            for ax in axes.ravel():
                ax.axis("off")
            for row_i, lbl in enumerate(["Image", "Grad-CAM"]):
                axes[row_i, 0].text(-0.06, 0.5, lbl, transform=axes[row_i, 0].transAxes,
                                    rotation=90, va="center", ha="right", fontsize=11, fontweight="bold")

            fig.suptitle(f"Grad-CAM: {bird.replace('_', ' ')} (true: {true_cls})\n{exp_label}",
                         fontsize=12, fontweight="bold", y=0.99)
            plt.tight_layout(rect=[0.02, 0, 1, 0.92])
            plt.savefig(out_dir / f"{exp_key}_gradcam_{bird}.png", dpi=200, bbox_inches="tight")
            plt.close()

        print(f"[Grad-CAM | {exp_key}] saved in: {out_dir}")


if __name__ == "__main__":
    run_gradcam(recompute="--recompute" in sys.argv)
