"""Convert and benchmark the FP16 versions of the team's distilled, pruned ShuffleNetV2 x0.5 models.

Use the pruned FP32 TorchScript exports from Assignment 2/shufflenetv2x0_5_dist_spruned_ft
(or a copy mounted in Kaggle). Conversion casts the floating-point tensors without
retraining and preserves the class order, image preprocessing, and pruning metadata.

Run the commands below with your actual paths. The EuroSAT directory contains test/.
    python run_shufflenet_fp16.py convert --source-dir FP32_DIR --output-dir OUTPUT_DIR
    python run_shufflenet_fp16.py gpu-test --source-dir FP32_DIR --output-dir OUTPUT_DIR --dataset EUROSAT
    python run_shufflenet_fp16.py cpu-timing --source-dir FP32_DIR --output-dir OUTPUT_DIR

The GPU pass evaluates the 4,050 held-out images for both precisions. The CPU
pass uses a prepared input, batch size one, and two threads. It reports the
median forward time, throughput based on the mean, and Linux peak RSS.
"""

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F


PRUNING_LEVELS = (20, 40, 50, 60)
DTYPES = {"FP32": torch.float32, "FP16": torch.float16}


def load_export(path, precision, device="cpu"):
    extra = {"metadata.json": ""}
    model = torch.jit.load(str(path), map_location=device, _extra_files=extra).eval()
    if next(model.parameters()).dtype != DTYPES[precision]:
        raise ValueError(f"Expected a {precision} model at {path}.")
    return model, json.loads(extra["metadata.json"])


def convert_model(source, destination, level):
    model, metadata = load_export(source, "FP32")
    if round(100 * metadata["pruning_fraction"]) != level:
        raise ValueError(f"Pruning metadata does not match the requested {level}% model.")
    model.half()
    metadata["precision"] = "FP16"
    torch.jit.save(model, str(destination), _extra_files={"metadata.json": json.dumps(metadata)})
    print(f"Saved {destination} ({destination.stat().st_size / 2**20:.2f} MiB)")


@torch.inference_mode()
def classification_metrics(model, loader, device, dtype, class_count):
    confusion = torch.zeros(class_count, class_count, dtype=torch.long)
    loss_sum = 0.0
    for batch, (images, labels) in enumerate(loader, start=1):
        logits = model(images.to(device=device, dtype=dtype))
        loss_sum += F.cross_entropy(logits.float(), labels.to(device), reduction="sum").item()
        predictions = logits.argmax(dim=1).cpu()
        counts = torch.bincount(labels * class_count + predictions, minlength=class_count**2)
        confusion += counts.reshape(class_count, class_count)
        if batch % 32 == 0 or batch == len(loader):
            print(f"  {batch}/{len(loader)} batches", flush=True)

    total = confusion.sum().item()
    correct = confusion.diag().double()
    per_class_f1 = 2 * correct / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return {
        "Accuracy (%)": round(100 * correct.sum().item() / total, 2),
        "Macro-F1 (%)": round(100 * per_class_f1.mean().item(), 2),
        "Test loss": round(loss_sum / total, 6),
    }


def evaluate_on_gpu(path, precision, dataset_root):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    model, metadata = load_export(path, precision, device="cuda")
    size = metadata["image_size"]
    preprocess = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(**metadata["normalization"]),
    ])
    dataset = datasets.ImageFolder(dataset_root / "test", transform=preprocess)
    if len(dataset) != 4050 or dataset.classes != metadata["classes"]:
        raise ValueError("Expected the 4,050-image EuroSAT test split and the saved class order.")

    batch_size = 32
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return {
        **classification_metrics(model, loader, "cuda", DTYPES[precision], len(dataset.classes)),
        "Test images": len(dataset),
        "Evaluation batch size": batch_size,
        "GPU": torch.cuda.get_device_name(0),
    }


def time_on_cpu(path, precision):
    proc_status = Path("/proc/self/status")
    if not proc_status.is_file():
        raise RuntimeError("Run CPU timing on Linux to measure peak RAM with VmHWM.")

    threads, warmups, passes = 2, 5, 15
    torch.set_num_threads(threads)
    model, metadata = load_export(path, precision)
    size = metadata["image_size"]
    image = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(0))
    image = image.to(DTYPES[precision])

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
        for line in proc_status.read_text().splitlines() if line.startswith("VmHWM:")
    )
    return {
        "Parameters (M)": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "Model size (MiB)": round(path.stat().st_size / 2**20, 2),
        "Latency B=1 (ms)": round(statistics.median(times_ms), 3),
        "Throughput B=1 (img/s)": round(1000 / statistics.mean(times_ms), 2),
        "Peak RAM, VmHWM (MiB)": round(peak_ram, 1),
        "CPU threads": threads,
        "Warm-up passes": warmups,
        "Timed passes": passes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("convert", "gpu-test", "cpu-timing"))
    parser.add_argument("--source-dir", type=Path, required=True, help="Folder containing the FP32 exports.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for FP16 exports and CSVs.")
    parser.add_argument("--levels", type=int, nargs="+", choices=PRUNING_LEVELS, default=PRUNING_LEVELS)
    parser.add_argument("--dataset", type=Path, help="EuroSAT split root containing test/ for gpu-test.")
    args = parser.parse_args()

    if args.command == "gpu-test":
        if args.dataset is None:
            parser.error("gpu-test requires --dataset.")
        if not torch.cuda.is_available():
            raise RuntimeError("gpu-test requires a CUDA GPU.")

    levels = sorted(set(args.levels))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for level in levels:
        prefix = f"shufflenet-v2-x0-5-distilled_pruned{level}"
        fp32_name = f"{prefix}_fp32_torchscript.pt"
        inputs = sorted(args.source_dir.rglob(fp32_name))
        if len(inputs) != 1:
            raise ValueError(f"Expected one {fp32_name} under {args.source_dir}, found {len(inputs)}.")
        fp32_path = inputs[0]
        fp16_path = args.output_dir / f"{prefix}_fp16_torchscript.pt"
        if args.command == "convert":
            convert_model(fp32_path, fp16_path, level)
        else:
            if not fp16_path.is_file():
                raise FileNotFoundError(f"Run convert first to create {fp16_path}.")
            jobs.extend([(level, "FP32", fp32_path), (level, "FP16", fp16_path)])

    if args.command == "convert":
        return

    rows = []
    if args.command == "gpu-test":
        for level, precision, path in jobs:
            print(f"Evaluating {level}% {precision} on GPU", flush=True)
            metrics = evaluate_on_gpu(path, precision, args.dataset)
            rows.append({"Pruning (%)": level, "Precision": precision, **metrics})
    else:
        # Measure one model at a time, each in a fresh process for peak RAM.
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
            for level, precision, path in jobs:
                print(f"Timing {level}% {precision} on CPU", flush=True)
                metrics = pool.submit(time_on_cpu, path, precision).result()
                rows.append({"Pruning (%)": level, "Precision": precision, **metrics})

    level_tag = "_".join(str(level) for level in levels)
    report = args.output_dir / f"shufflenet_{args.command.replace('-', '_')}_{level_tag}.csv"
    with report.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"Saved to {report}")


if __name__ == "__main__":
    main()
