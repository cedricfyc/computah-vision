"""Benchmark the FP32 TorchScript exports on the Raspberry Pi 5.

Run from the root of the extracted EuroSAT split so ./test contains the ten
classes. Pass the absolute path to either TorchScript model from
Assignment 2/models_dist. Requires torch, numpy, and Pillow.

    python /path/to/benchmark_pi.py /path/to/shufflenet_v2_x0_5_distilled.pt

The default benchmark uses four CPU threads and batch size one. It times
the model forward pass and the full per-image path separately. Throughput
includes image loading and preparation. The results are also saved as JSON.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image
import torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def preprocess(path):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
    return tensor.sub_(MEAN).div_(STD).unsqueeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = torch.jit.load(str(args.model), map_location="cpu").eval()
    classes = sorted(p for p in Path("test").iterdir() if p.is_dir())
    paths = [(file, i) for i, folder in enumerate(classes) for file in sorted(folder.glob("*.jpg"))]
    paths = paths[:args.limit]
    if not paths or len(classes) != 10:
        raise SystemExit("Expected the EuroSAT test folder with ten class directories.")
    latencies, inference_times = [], []
    correct = 0
    with torch.inference_mode():
        example = preprocess(paths[0][0])
        for _ in range(30):
            model(example)
        start = time.perf_counter()
        for path, target in paths:
            begin = time.perf_counter()
            image = preprocess(path)
            begin_inference = time.perf_counter()
            logits = model(image)
            inference_times.append((time.perf_counter() - begin_inference) * 1000)
            prediction = int(logits.argmax(dim=1).item())
            latencies.append((time.perf_counter() - begin) * 1000)
            correct += prediction == target
        elapsed = time.perf_counter() - start
    result = {
        "model": args.model.stem,
        "images": len(paths),
        "batch_size": 1,
        "cpu_threads": args.threads,
        "torch_version": str(torch.__version__),
        "top1_accuracy_percent": round(100 * correct / len(paths), 3),
        "median_inference_ms": round(statistics.median(inference_times), 3),
        "median_end_to_end_ms": round(statistics.median(latencies), 3),
        "p95_end_to_end_ms": round(float(np.percentile(latencies, 95)), 3),
        "max_end_to_end_ms": round(max(latencies), 3),
        "throughput_images_per_second": round(len(paths) / elapsed, 3),
    }
    report = json.dumps(result, indent=2)
    print(report)
    Path(args.model.stem + "_pi5_benchmark.json").write_text(report + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
