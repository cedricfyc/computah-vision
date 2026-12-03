# C6 – ResNet-18 FP16

The original EuroSAT ResNet-18 (C0) was converted from FP32 to FP16 and [exported as TorchScript](c6_fp16_torchscript.pt). The conversion required no retraining and preserved the architecture and parameter count.

| Metric | C6 |
| --- | ---: |
| Precision | FP16 |
| Test accuracy (%) | 98.44 |
| Test macro-F1 (%) | 98.40 |
| Test cross-entropy loss | 0.048344 |
| Parameters (M) | 11.182 |
| Model size (MiB) | 21.50 |
| FLOPs (G) | 3.63 |
| CPU latency, batch 1 (ms) | 2,808.435 |
| CPU throughput, batch 1 (images/s) | 0.35 |
| Peak CPU RAM, Linux VmHWM (MiB) | 526.3 |

[Test metrics](c6_gpu_accuracy.csv) were measured on all 4,050 held-out EuroSAT images at 224 × 224 pixels, using batch size 32 on a Tesla T4. The separate [CPU benchmark](c6_cpu_timing.csv) used two threads, 5 warm-up passes, and 15 timed passes. GPU runtime and peak GPU memory were not measured.

C6 reduced model size from 42.84 to 21.50 MiB (49.8%) and matched C0’s reported accuracy and macro-F1 to two decimal places. Single-image inference took 2.81 seconds on the tested CPU, exceeding the 50 ms target.

## Reproduce the evaluation

Use [the evaluation script](evaluate_c6_fp16.py) from this folder. Replace the checkpoint and dataset paths with your own. The dataset path should point to the split folder containing `test/`.

```bash
python evaluate_c6_fp16.py gpu-test c6_fp16_torchscript.pt --checkpoint /path/to/checkpoint.pt --dataset /path/to/EuroSAT_split --output c6_gpu_accuracy_rerun.csv
python evaluate_c6_fp16.py cpu-timing c6_fp16_torchscript.pt --output c6_cpu_timing_rerun.csv
```

Run `gpu-test` on CUDA and `cpu-timing` on Linux. Accuracy and loss are computed over the full test split. CPU timing measures the forward pass of a prepared single-image tensor.
