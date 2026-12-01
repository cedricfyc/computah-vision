| ID | Accuracy (%) | Macro-F1 (%) | Parameters (M) | Model Size (MB) | FLOPs (G) | Latency B=1 (ms) | Throughput B=1 (img/s) | Peak RAM (MB) | Peak Accelerator Memory (MB) | Precision |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_small_distilled | 98.62 | 98.59 | 1.528 | 6.30 | 0.11 | 9.499 | 102.3 | 418 | N/A (CPU) | FP32 |
| shufflenet_v2_x0_5_distilled | 98.15 | 98.11 | 0.352 | 1.84 | 0.08 | 8.425 | 116.9 | 418 | N/A (CPU) | FP32 |
| squeezenet1_1_distilled | 97.78 | 97.72 | 0.728 | 2.92 | 0.53 | 9.040 | 109.4 | 418 | N/A (CPU) | FP32 |


Notes:
- Peak RAM = peak resident memory of the worker process after loading the model and the B=1 benchmark; it includes the Python/PyTorch runtime.
- Peak Accelerator Memory: everything runs on CPU