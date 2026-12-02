# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')


from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
inputs = Path("/kaggle/input")

checkpoint_path = next(
    inputs.rglob("eurosat_resnet18_dense_student_checkpoint.pt")
)
split_root = next(
    folder for folder in inputs.rglob("EuroSAT_split")
    if all((folder / split).is_dir() for split in ("train", "val", "test"))
)

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
model_info = checkpoint["model"]
data_info = checkpoint["dataset"]

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, model_info["num_classes"])
model.load_state_dict(model_info["state_dict"])
model = model.to(device).eval()

size = data_info["image_size"]
normalize = transforms.Normalize(**data_info["normalization"])

train_transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    normalize,
])
eval_transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    normalize,
])

train_dataset = datasets.ImageFolder(split_root / "train", transform=train_transform)
val_dataset = datasets.ImageFolder(split_root / "val", transform=eval_transform)
test_dataset = datasets.ImageFolder(split_root / "test", transform=eval_transform)

classes = list(data_info["classes"])
for dataset in (train_dataset, val_dataset, test_dataset):
    assert dataset.classes == classes, "Class order differs from the checkpoint."

loader_options = dict(num_workers=2, pin_memory=device.type == "cuda")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, **loader_options)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, **loader_options)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, **loader_options)

print("Device:", device)
print("Dataset folder:", split_root)
print("Train / validation / test:", len(train_dataset), len(val_dataset), len(test_dataset))


from copy import deepcopy
from torchvision.models.resnet import BasicBlock

c2_model = deepcopy(model).cpu()
dense_params = sum(p.numel() for p in c2_model.parameters())
kept_channels = {}
pruning_fraction = 0.20

for name, block in c2_model.named_modules():
    if not isinstance(block, BasicBlock):
        continue

    conv1, bn1, conv2 = block.conv1, block.bn1, block.conv2

    scores = conv1.weight.detach().abs().sum(dim=(1, 2, 3))
    n_remove = round(pruning_fraction * conv1.out_channels)
    keep = scores.argsort()[n_remove:].sort().values
    width = keep.numel()

    block.conv1 = nn.Conv2d(
        conv1.in_channels, width, conv1.kernel_size,
        stride=conv1.stride, padding=conv1.padding, bias=False,
    )
    block.bn1 = nn.BatchNorm2d(width, eps=bn1.eps, momentum=bn1.momentum)
    block.conv2 = nn.Conv2d(
        width, conv2.out_channels, conv2.kernel_size,
        stride=conv2.stride, padding=conv2.padding, bias=False,
    )

    with torch.no_grad():
        block.conv1.weight.copy_(conv1.weight[keep])
        block.conv2.weight.copy_(conv2.weight[:, keep])
        for attr in ("weight", "bias", "running_mean", "running_var"):
            getattr(block.bn1, attr).copy_(getattr(bn1, attr)[keep])
        block.bn1.num_batches_tracked.copy_(bn1.num_batches_tracked)

    kept_channels[name] = keep.tolist()
    print(f"{name}: {conv1.out_channels} → {width} channels")

pruned_params = sum(p.numel() for p in c2_model.parameters())
assert len(kept_channels) == 8 and pruned_params < dense_params

c2_model = c2_model.to(device).float().eval()
example = torch.zeros(1, 3, size, size)
with torch.inference_mode():
    assert c2_model(example.to(device)).shape == (1, len(classes))

print(f"Parameters: {dense_params:,} → {pruned_params:,}")
print(f"Whole-model parameter reduction: {1 - pruned_params / dense_params:.1%}")


import csv
from sklearn.metrics import f1_score

output_dir = Path("/kaggle/working/C2")
output_dir.mkdir(parents=True, exist_ok=True)
best_path = output_dir / "c2_best_fp32.pt"

epochs = 10
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    c2_model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0001,
)

@torch.inference_mode()
def evaluate(net, loader):
    net.eval()
    total_loss = 0.0
    predictions, targets = [], []

    for images, labels in loader:
        logits = net(images.to(device))
        total_loss += criterion(logits, labels.to(device)).item() * labels.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.tolist())

    return {
        "loss": total_loss / len(targets),
        "accuracy_pct": 100 * sum(p == y for p, y in zip(predictions, targets)) / len(targets),
        "macro_f1_pct": 100 * f1_score(
            targets, predictions, labels=list(range(len(classes))),
            average="macro", zero_division=0,
        ),
    }

best_accuracy = -1.0

with (output_dir / "training_log.csv").open("w", newline="") as log:
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy_pct", "val_macro_f1_pct"])

    for epoch in range(1, epochs + 1):
        c2_model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(c2_model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        train_loss /= len(train_loader.dataset)
        val = evaluate(c2_model, val_loader)

        if val["accuracy_pct"] > best_accuracy:
            best_accuracy = val["accuracy_pct"]
            torch.save({
                "epoch": epoch,
                "state_dict": {k: v.cpu() for k, v in c2_model.state_dict().items()},
                "kept_channels": kept_channels,
                "pruning_fraction": pruning_fraction,
                "classes": classes,
                "image_size": size,
                "validation": val,
            }, best_path)

        writer.writerow([epoch, train_loss, val["loss"], val["accuracy_pct"], val["macro_f1_pct"]])
        log.flush()
        print(f"Epoch {epoch:02d}/{epochs} | loss {train_loss:.4f} | val accuracy {val['accuracy_pct']:.2f}%")


dict(
    id="C2",
    kind="torchscript",
    path="/kaggle/working/C2/c2_fp32_torchscript.pt",
    precision="FP32",
)
