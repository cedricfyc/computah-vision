# Comparing experiments 5 and 7

`compare_models.py` reconstructs the recorded comparison of the two saved YOLO26m checkpoints. Both models are evaluated on the **same 2,093 original validation images and labels**, with image size 512, batch size 8, confidence 0.001, IoU 0.7, and maximum 300 detections. No training or test-set evaluation is performed.

## Inputs

- Extract `raw_same_split.zip` so that the dataset directory contains `data.yaml` and the `train`, `valid`, and `test` folders.
- Provide the fifth and seventh **best checkpoint files**. The seventh file may have been downloaded as `best.zip`; when it is a PyTorch checkpoint with a `.zip` suffix, the script makes a temporary `.pt` copy without changing the original. A regular ZIP containing a `.pt` file must instead be extracted first.
- The seventh checkpoint and the raw ZIP may not be included in Git. Keep or share them separately if needed.

Install the packages from `requirements.txt`, then run, replacing the example paths:

```bash
python compare_models.py --dataset "/path/to/extracted/raw_same_split" --fifth "/path/to/fifth/best.pt" --seventh "/path/to/seventh/best.zip" --device 0 --output "/path/to/new/comparison_output"
```

For CPU evaluation, use `--device cpu`. The output folder must be a new folder outside the input dataset. The script checks the class order, the 2,093 validation-image count and matching label filenames, and refuses to overwrite an existing output folder. It saves overall metrics in `comparison_summary.json`, class results in `per_class_comparison.csv`, evaluation plots in model-specific folders, and the settings and checkpoint hashes in `comparison_settings.json`.

The count check does not prove the image files are the exact dataset version used in the original run. Use the matching-split ZIP documented above. Check run logs for corrupt or excluded images and class counts.

The saved comparison gave experiment 5 an AP50-95 of **36.9** and experiment 7 **38.5** on this validation set. This is a validation comparison, not a final unbiased test. Differences in training-set size and preprocessing mean it does not isolate the effect of augmentation.

For the selected fifth model's test evaluation and example visualisations, see `waste_detector_evaluation.ipynb`. The reconstructed training and single-model evaluation script is `waste_detection.py`.
