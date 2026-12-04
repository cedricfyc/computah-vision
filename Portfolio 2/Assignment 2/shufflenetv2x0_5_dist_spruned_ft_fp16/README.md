# Distilled and pruned ShuffleNetV2 x0.5 in FP16

The existing distilled, structurally pruned, and fine-tuned FP32 models were converted to FP16 at four pruning levels. The conversion preserved each model's architecture and preprocessing metadata.

| Pruning | Precision | Accuracy (%) | Macro-F1 (%) | Test loss | Parameters (M) | Size (MiB) | CPU latency B=1 (ms) | Throughput (img/s) | Peak RAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | FP32 | 96.99 | 96.91 | 0.087613 | 0.327 | 1.48 | 8.455 | 116.75 | 546.5 |
| 20% | FP16 | 96.99 | 96.91 | 0.087855 | 0.327 | 0.84 | 61.179 | 16.25 | 539.3 |
| 40% | FP32 | 96.69 | 96.66 | 0.093808 | 0.302 | 1.38 | 7.956 | 125.57 | 549.1 |
| 40% | FP16 | 96.74 | 96.71 | 0.093009 | 0.302 | 0.79 | 56.715 | 17.17 | 539.3 |
| 50% | FP32 | 96.64 | 96.59 | 0.092432 | 0.289 | 1.32 | 7.730 | 129.40 | 548.1 |
| 50% | FP16 | 96.67 | 96.61 | 0.092855 | 0.289 | 0.76 | 50.737 | 19.62 | 539.0 |
| 60% | FP32 | 94.77 | 94.65 | 0.141359 | 0.276 | 1.28 | 7.709 | 129.75 | 548.3 |
| 60% | FP16 | 94.62 | 94.50 | 0.143064 | 0.276 | 0.74 | 48.077 | 20.77 | 539.2 |

FP16 reduced file size by about 42–43% at every pruning level. At the same pruning level, the largest accuracy difference between FP32 and FP16 was 0.15 percentage points. The 20% FP16 model had the highest FP16 accuracy (96.99%). The 60% FP16 model was the smallest (0.74 MiB) and the only FP16 variant with median CPU latency below the 50 ms target in these runs.

Test metrics used all 4,050 held-out EuroSAT images at 224 × 224, batch 32, on a Tesla T4. CPU timing used two threads, five warm-up passes, and 15 timed passes at batch 1. Peak RAM was measured with Linux `VmHWM`. FP32 and FP16 were timed together within each pruning level. The 20%/50% and 40%/60% groups ran in separate sessions.

Raw results for [20% and 50% GPU tests](shufflenet_gpu_test.csv), [20% and 50% CPU timing](shufflenet_cpu_timing.csv), [40% and 60% GPU tests](shufflenet_gpu_test4060.csv), and [40% and 60% CPU timing](shufflenet_cpu_timing4060.csv).

