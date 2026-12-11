"""Distil the provided EuroSAT ResNet-18 into Analog Devices' ai85nascifarnet."""

import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import ai8x
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18


class PairedViews:
    def __init__(self, teacher_size, teacher_normalization):
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        ])
        self.teacher_transform = transforms.Compose([
            transforms.Resize((teacher_size, teacher_size)),
            transforms.ToTensor(),
            transforms.Normalize(**teacher_normalization),
        ])
        self.student_transform = transforms.Compose([
            transforms.Resize((32, 32)), transforms.ToTensor(),
            ai8x.normalize(args=SimpleNamespace(act_mode_8bit=False)),
        ])

    def __call__(self, image):
        image = self.augment(image)
        return self.student_transform(image), self.teacher_transform(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("eurosat32_distilled.pth.tar"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.teacher, map_location="cpu", weights_only=True)
    metadata = checkpoint["dataset"]
    model_info = checkpoint["model"]
    teacher = resnet18(weights=None, num_classes=model_info["num_classes"])
    teacher.load_state_dict(model_info["state_dict"])
    teacher = teacher.to(device).eval().requires_grad_(False)

    ai8x.set_device(85, False, False)
    vendor = runpy.run_path("models/ai85net-nas-cifar.py")
    student = vendor["ai85nascifarnet"](num_classes=10, bias=True).to(device)
    adapter = runpy.run_path("datasets/eurosat_max78000.py")
    classes = list(adapter["CLASSES"])
    train = datasets.ImageFolder(
        args.dataset / "train",
        transform=PairedViews(metadata["image_size"], metadata["normalization"]),
    )
    if train.classes != classes or list(metadata["classes"]) != classes:
        raise ValueError("Training classes and teacher class order must match.")
    if len(train) != adapter["SPLIT_SIZES"]["train"]:
        raise ValueError("Use the original 18,900-image EuroSAT training split.")
    val = adapter["load_split"](args.dataset, "val", SimpleNamespace(act_mode_8bit=False))

    options = dict(batch_size=args.batch_size, num_workers=2, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, shuffle=False, **options)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
    temperature, alpha = 4.0, 0.7
    best_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        student.train()
        loss_sum = 0.0
        for (images_32, images_224), labels in train_loader:
            labels = labels.to(device)
            with torch.no_grad():
                target = F.softmax(teacher(images_224.to(device)) / temperature, dim=1)
            logits = student(images_32.to(device))
            soft_loss = F.kl_div(
                F.log_softmax(logits / temperature, dim=1), target, reduction="batchmean"
            ) * temperature**2
            loss = alpha * soft_loss + (1 - alpha) * F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)

        student.eval()
        correct = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                prediction = student(images.to(device)).argmax(dim=1)
                correct += (prediction == labels.to(device)).sum().item()
        accuracy = correct / len(val)
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {loss_sum / len(train):.4f} | val accuracy {accuracy:.2%}", flush=True)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({
                "arch": "ai85nascifarnet",
                # Load as pre-QAT weights in a fresh vendor fine-tuning run.
                "epoch": 0,
                "state_dict": {name: tensor.cpu() for name, tensor in student.state_dict().items()},
                "distillation_epoch": epoch,
                "validation_accuracy": accuracy,
            }, args.output)

    print(f"Best validation accuracy: {best_accuracy:.2%}. Saved {args.output}.")


if __name__ == "__main__":
    main()
