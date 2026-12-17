import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "waterbirds_erm_resnet18_biased.pt"
IMG_EXTS = {".jpg", ".jpeg", ".png"}

WATER_IDX = next(k for k, v in CLASS_NAMES.items() if v == "waterbird")
LAND_IDX = next(k for k, v in CLASS_NAMES.items() if v == "landbird")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

folder_arg = sys.argv[1] if len(sys.argv) > 1 else "data/customer_images"
image_dir = Path(folder_arg)
if not image_dir.is_absolute() and not image_dir.exists():
    image_dir = BASE_DIR / image_dir

if not image_dir.is_dir():
    print(f"Folder not found: {image_dir}")
    sys.exit(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model(MODEL_PATH, device)
model.eval()

paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
print(f"Folder: {image_dir} ({len(paths)} images)")
print("-" * 78)

for path in paths:
    img = Image.open(path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)[0]
        probs = torch.softmax(logits, dim=0)

    pred = probs.argmax().item()
    logit_diff = (logits[WATER_IDX] - logits[LAND_IDX]).item()
    print(f"{path.name:40s} -> {CLASS_NAMES[pred]:10s} (conf={probs[pred]:6.2%}, logit_W-L={logit_diff:+6.2f})")
