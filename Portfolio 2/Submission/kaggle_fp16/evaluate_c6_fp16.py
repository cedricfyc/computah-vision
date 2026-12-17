"""Evaluate the FP16 ResNet-18 export on GPU and benchmark a batch-one input on Linux.

The GPU pass uses the checkpoint's preprocessing and classes on the held-out
EuroSAT test set. The CPU pass reports forward latency, throughput, and peak RSS.

    python evaluate_c6_fp16.py gpu-test c6_fp16_torchscript.pt --checkpoint RESNET_CHECKPOINT --dataset EUROSAT
    python evaluate_c6_fp16.py cpu-timing c6_fp16_torchscript.pt
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch


def load_model(path, device):
    model = torch.jit.load(str(path), map_location=device).eval()
    if next(model.parameters()).dtype != torch.float16:
        raise ValueError("Expected the C6 FP16 TorchScript export.")
    return model


@torch.inference_mode()
def test_metrics(model, loader, device, num_classes):
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    loss_sum = 0.0
    for batch_number, (images, labels) in enumerate(loader, start=1):
        logits = model(images.to(device=device, dtype=torch.float16))
        loss_sum += torch.nn.functional.cross_entropy(
            logits.float(), labels.to(device), reduction="sum"
        ).item()
        predictions = logits.argmax(dim=1).cpu()
        confusion += torch.bincount(
            labels * num_classes + predictions, minlength=num_classes**2,
        ).reshape(num_classes, num_classes)

        if batch_number % 20 == 0 or batch_number == len(loader):
            print(f"C6: {batch_number}/{len(loader)} batches", flush=True)

    total = confusion.sum().item()
    correct = confusion.diag().double()
    per_class_f1 = 2 * correct / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return {
        "Accuracy (%)": round(100 * correct.sum().item() / total, 2),
        "Macro-F1 (%)": round(100 * per_class_f1.mean().item(), 2),
        "Test loss": round(loss_sum / total, 6),
    }

def evaluate_on_gpu(args):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    if not torch.cuda.is_available():
        raise RuntimeError("The test evaluation requires a CUDA GPU.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    metadata = checkpoint["dataset"]
    size = metadata["image_size"]
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(**metadata["normalization"]),
    ])
    test_set = datasets.ImageFolder(args.dataset / "test", transform=transform)
    if len(test_set) != 4050 or test_set.classes != list(metadata["classes"]):
        raise ValueError("Expected the 4,050-image EuroSAT test split and checkpoint class order.")

    batch_size = 32
    loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )
    model = load_model(args.model, "cuda")
    return {
        **test_metrics(model, loader, "cuda", len(test_set.classes)),
        "Test images": len(test_set),
        "Evaluation batch size": batch_size,
        "GPU": torch.cuda.get_device_name(0),
    }


def time_on_cpu(args):
    proc_status = Path("/proc/self/status")
    if not proc_status.is_file():
        raise RuntimeError("CPU timing requires Linux to record peak RAM via VmHWM.")

    threads, warmups, passes = 2, 5, 15
    torch.set_num_threads(threads)
    model = load_model(args.model, "cpu")
    image = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(0)).half()
    times_ms = []
    with torch.inference_mode():
        for _ in range(warmups):
            model(image)
        for _ in range(passes):
            start = time.perf_counter()
            model(image)
            times_ms.append((time.perf_counter() - start) * 1000)

    peak_ram = next(
        int(line.split()[1]) / 1024
        for line in proc_status.read_text().splitlines()
        if line.startswith("VmHWM:")
    )
    return {
        "Model size (MiB)": round(args.model.stat().st_size / 2**20, 2),
        "Parameters (M)": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "Latency B=1 (ms)": round(statistics.median(times_ms), 3),
        "Throughput B=1 (img/s)": round(1000 / statistics.mean(times_ms), 2),
        "Peak RAM, VmHWM (MiB)": round(peak_ram, 1),
        "CPU threads": threads,
        "Warm-up passes": warmups,
        "Timed passes": passes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    gpu = commands.add_parser("gpu-test", help="Evaluate the held-out EuroSAT images on CUDA.")
    gpu.add_argument("model", type=Path, help="C6 FP16 TorchScript export.")
    gpu.add_argument("--checkpoint", type=Path, required=True, help="Original EuroSAT checkpoint.")
    gpu.add_argument("--dataset", type=Path, required=True, help="EuroSAT split root containing test/.")
    gpu.add_argument("--output", type=Path, default=Path("c6_gpu_accuracy.csv"))
    gpu.set_defaults(run=evaluate_on_gpu)

    cpu = commands.add_parser("cpu-timing", help="Measure batch-1 timing and peak RAM on Linux.")
    cpu.add_argument("model", type=Path, help="C6 FP16 TorchScript export.")
    cpu.add_argument("--output", type=Path, default=Path("c6_cpu_timing.csv"))
    cpu.set_defaults(run=time_on_cpu)

    args = parser.parse_args()
    row = {"ID": "C6", "Precision": "FP16", **args.run(args)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
