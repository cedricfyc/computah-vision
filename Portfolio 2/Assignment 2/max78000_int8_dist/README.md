# MAX78000FTHR learning experiment

I have trained one EuroSAT classifier with Analog Devices' existing MAX78000 CIFAR-10 architecture (`ai85nascifarnet`). It accepts 32 × 32 RGB inputs and has ten outputs. EuroSAT's original 64 × 64 images are resized to 32 × 32 so the vendor's existing accelerator configuration can be reused. This experiment uses the board's native fixed-point workflow and is separate from the portfolio results.

## Distil and fine-tune one student

[Analog Devices training and synthesis environments](https://github.com/analogdevicesinc/MaximAI_Documentation/blob/main/Guides/MAX78000_Workflow_Guide.md). Extract the existing EuroSAT split. Copy `eurosat_max78000.py` into `ai8x-training/datasets/`, `qat_eurosat.yaml` into `ai8x-training/policies/`, and `distill_eurosat_max78000.py` into the `ai8x-training` root. Run the following in the vendor training environment, from the `ai8x-training` root. Replace the example paths with your own paths.

```bash
export EUROSAT=/absolute/path/to/EuroSAT_split
export TEACHER=/absolute/path/to/eurosat_resnet18_dense_student_checkpoint.pt
python distill_eurosat_max78000.py --dataset "$EUROSAT" --teacher "$TEACHER" --output eurosat32_distilled.pth.tar
python train.py --model ai85nascifarnet --dataset EuroSAT32 --data "$EUROSAT" --device MAX78000 --epochs 20 --optimizer Adam --lr 0.0003 --wd 0 --batch-size 64 --validation-split 0 --deterministic --use-bias --qat-policy policies/qat_eurosat.yaml --exp-load-weights-from eurosat32_distilled.pth.tar --name eurosat32 --confusion
python -m datasets.eurosat_max78000 "$EUROSAT" /absolute/path/to/eurosat_sample.npy
```

The distillation stage trains for 40 epochs and selects by validation accuracy. Both models see the same augmented image at their own resolution. The frozen ResNet-18 teacher sees 224 × 224 inputs, and the student sees 32 × 32 inputs. The loss weights are 0.7 for the teacher and 0.3 for the labels, with temperature 4. The vendor fine-tuning stage starts from the best distilled weights and uses EuroSAT labels. Its 20-epoch schedule starts QAT after the first plain fine-tuning epoch. Use the best QAT checkpoint from the training log. The 4,050 held-out test images are used in explicit evaluation mode.

## Evaluate and build the firmware

In the configured `ai8x-synthesis` environment and repository root, quantize the selected/best checkpoint:

```bash
python quantize.py /absolute/path/to/qat_best.pth.tar /absolute/path/to/eurosat32_q.pth.tar --device MAX78000 -v
```

Return to `ai8x-training` and evaluate the quantized checkpoint on the held-out test split:

```bash
python train.py --model ai85nascifarnet --dataset EuroSAT32 --data "$EUROSAT" --device MAX78000 --evaluate --exp-load-weights-from /absolute/path/to/eurosat32_q.pth.tar -8 --use-bias --qat-policy policies/qat_eurosat.yaml --confusion
```

Return to `ai8x-synthesis` and generate a known-answer test using the EuroSAT sample. `FTHR_RevA` is the board target used in the vendor example. Choose the supported target corresponding to your board revision.

```bash
python ai8xize.py --device MAX78000 --board-name FTHR_RevA --config-file networks/cifar10-nas.yaml --checkpoint-file /absolute/path/to/eurosat32_q.pth.tar --sample-input /absolute/path/to/eurosat_sample.npy --test-dir /absolute/path/to/generated --prefix eurosat32 --fifo --timer 0
```

## Results

The INT8 checkpoint was evaluated in Analog Devices' fixed-point simulation on all 4,050 held-out EuroSAT images, using a Tesla T4 and a batch size of 32. The original test split was preserved, and all student inputs were resized to 32 × 32.

| Test images | Correct predictions | Top-1 accuracy | Macro-F1 | Test loss |
| ---: | ---: | ---: | ---: | ---: |
| 4,050 | 3,883 | 95.88% | 95.84% | 0.134 |

### Batch-1 benchmark in Kaggle

| Workload | Compute per image | Median latency (ms) | Throughput (images/s) |
| --- | ---: | ---: | ---: | ---: |
| MAX78000 INT8 simulation on Kaggle CPU | 36.18 MMAC | 6.247 | 155.89 | 

The benchmark used two CPU threads, five warm-up passes, and 15 timed forward passes on one prepared image. Timing started after loading the checkpoint and preparing the input. The timed forward pass ran through Python and PyTorch, so the results depend on that runtime and the Kaggle CPU. Throughput is the reciprocal of the **mean** latency, while the latency column reports the **median**. Peak process RAM includes Python, PyTorch, and the rest of the benchmark process.

The synthesis report counts 36,180,992 multiply-accumulates and 300,544 comparisons per image. The multiply-accumulates correspond to 0.07236 GOP per image using two operations per MAC.

### MAX78000FTHR firmware memory

The generated C firmware was compiled for `FTHR_RevA` using the Analog Devices MSDK and an Arm cross-compiler in Kaggle. The firmware build and synthesis reports give the following memory figures.

| Memory region | Used | Capacity | Utilisation |
| --- | ---: | ---: | ---: |
| Firmware flash | 346 KiB | 512 KiB | 67.58% |
| Static system SRAM | 4,844 bytes (4.73 KiB) | 130,944 bytes | 3.70% |
| CNN weight memory | 301,760 bytes | 442,368 bytes | 68.2% |
| CNN bias memory | 842 bytes | 2,048 bytes | 41.1% |

The linker symbols also show a **4 KiB stack reservation**. Stack and heap use during inference remain unmeasured. Flash and static system SRAM come from the firmware linker. CNN weight and bias usage come from the synthesis report in the generated `main.c`.

The model passed the synthesis and firmware memory checks. Deployment verification requires flashing the firmware and checking the output for the embedded test image. On-device latency, throughput, and peak runtime RAM remain unmeasured. To check the 20 images/s target for the full application, measure repeated batch-1 inferences with image preparation, input transfer, and output readback included.

### Saved artifacts

- [Firmware source ZIP](eurosat32_firmware.zip) contains the generated C project and the sample used for the known-answer test.
- [Firmware build log](firmware_build.log) records the successful build and linker memory report.
- [Compiled firmware](max78000.elf) is the linked image for the FTHR board.
