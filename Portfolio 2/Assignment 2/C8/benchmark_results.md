| ID | Accuracy (%) | Macro-F1 (%) | Parameters (M) | Model Size (MB) | FLOPs (G) | Latency B=1 (ms) | Throughput B=1 (img/s) | Peak RAM (MB) | Peak Accelerator Memory (MB) | Precision |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 98.44 | 98.40 | 11.182 | 42.84 | 3.63 | 41.505 | 23.9 | 550 | N/A (CPU) | FP32 |
| INT8-PTQ | 98.12 | 98.08 | 11.182 | 10.87 | 3.63 | 16.967 | 58.8 | 550 | N/A (CPU) | INT8 (static PTQ, W8A8) |
