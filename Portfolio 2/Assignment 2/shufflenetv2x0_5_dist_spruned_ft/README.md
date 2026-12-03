## Adapted IPYNB

I've adapted pruning_shufflenet_distilled.ipynb for your distilled ShuffleNetV2 x0.5. I couldn't run it, because PyTorch isn't installed here and your model and data are on Kaggle. I only checked that the code parses. The pruning step is written from torchvision's ShuffleNetV2 layer layout and hasn't been tested on real weights, so watch the first run.

Loading from TorchScript

A TorchScript model is compiled, so you can't swap its layers for smaller ones. The notebook loads the file with torch.jit.load and copies its weights into a normal torchvision shufflenet_v2_x0_5 with 10 classes.
It runs both models on the same random input and stops if their outputs differ. That confirms the copy is exact before any pruning happens.
If the weight names don't match torchvision's ShuffleNetV2, it stops with an error listing them. That would happen with a custom head or an already-quantized model.

Pruning, set by PRUNING_FRACTION in the config

ShuffleNet has no BasicBlock, so the ResNet pruning code is gone. Instead, each of the 16 ShuffleNet units has a share of its internal channels removed, the ones with the smallest L1 weight norm. The 3×3 depthwise conv in the middle gets the same channels removed.
Each unit's output width stays the same, so the channel split, concat and shuffle between units still line up.
With 0.2, the internal widths go 24→19, 48→38 and 96→77.

Expect a smaller size cut than the setting suggests: 0.2 only shrinks the whole model by about 7% (roughly 352k → 327k parameters). About 60% of ShuffleNet's parameters are in its last convolution (conv5) and classifier (fc), which aren't pruned. At 0.5 the cut is about 18%.

Other changes

Removed: the ResNet checkpoint lookup, the BasicBlock import, pandas and numpy, kagglehub, the input-folder listing, and a duplicate seed line.
Config: epochs, learning rate, momentum, weight decay and a RUN_ID are now in the config. I set RUN_ID to "C2"; change it if this run needs a different ID. BATCH_SIZE and NUM_WORKERS are now actually used.
Device: your config had the CPU hard-coded with a note about quantized inference. Nothing here is quantized, and fine-tuning on the CPU would be very slow, so it now uses the GPU when there is one.
Dataset folder: setting DATASET_ROOT = None now really auto-discovers it, and a validation/ folder works as well as val/.
Accuracy reporting: it now shows the dense model's validation accuracy, then the pruned model's before fine-tuning, then both on the test set at the end. The test set was loaded but never used before.
TorchScript export: the missing export is added. The pruned model is saved as TorchScript with the class names and preprocessing stored inside the file, and the saved file is checked against the eager model. The benchmark descriptor now points to that real file.
File names: output files include the pruning level (e.g. ..._pruned20_fp32_torchscript.pt), so runs with different settings don't overwrite each other.
Comments and markdown: all rewritten for ShuffleNet, including a diagram of a unit showing exactly which layers are pruned.

The recovery fine-tune uses plain cross-entropy on the labels, not the teacher model. If accuracy doesn't recover well, fine-tuning with the teacher again (distillation) would be the next thing to try.