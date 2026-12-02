# C2 – Structured channel pruning

clanker output

The pretrained EuroSAT ResNet-18 (C0) was compressed by removing approximately 20% of the internal channels in each residual block, ranked by filter L1 norm. C2 was fine-tuned in FP32 for 10 epochs with SGD (learning rate 0.001, momentum 0.9, weight decay 0.0001), batch size 32, and seed 42. The best validation checkpoint was from epoch 10.

| Metric | C0 (original) | C2 (pruned) |
| --- | ---: | ---: |
| Test accuracy (%) | 98.44 | 98.44 |
| Test macro-F1 (%) | 98.40 | 98.41 |
| Parameters (M) | 11.182 | 8.990 |
| Model size (MiB) | 42.84 | 34.48 |
| FLOPs (G) | 3.63 | 2.95 |
| CPU latency, batch 1 (ms) | 29.583 | 28.747 |
| CPU throughput, batch 1 (images/s) | 33.3 | 34.2 |
| Peak CPU RAM, Linux VmHWM (MiB) | 558.5 | 551.3 |

Both models used the same 4,050 EuroSAT test images at 224 × 224 pixels. The [runtime benchmark](c0_vs_c2_cpu.csv) ran both models in the same Kaggle CPU session with two threads. C2 reduced model size by 19.5% and FLOPs by 18.7%, with unchanged test accuracy to two decimal places. Measured latency fell by 2.8%.

[`c2_best_fp32.pt`](c2_best_fp32.pt) is the training checkpoint for C12. [`c2_fp32_torchscript.pt`](c2_fp32_torchscript.pt) is the inference export. The [training code](train_c2.py) and [C2 test metrics](metrics.json) are included.
