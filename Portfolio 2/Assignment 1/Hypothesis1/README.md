# Exercise 1: Waterbird and Landbird Model Forensics

This folder contains the code and data for investigating how the provided model classifies waterbirds and landbirds.

## Methods and results

### Task 1: Inspect customer images

We compared the model's predictions with the expected classes for five customer images. It classified **3 of 5 correctly**. The Slaty-backed Gull and Sooty Albatross, both shown without water, were predicted as landbirds. This suggested that the model might use habitat context.

### Task 2: Test the hypothesis

- **Grad-CAM (visual method):** Heatmaps for the original images and bird-only cutouts highlighted parts of the birds. In the provided background-swapped examples, heatmaps also responded to water, foliage, and branches around the birds. This partly supports the idea that the model uses scene context, but heatmaps do not prove what caused a prediction.
- **Prediction and score comparison (quantitative method):** The model also classified **3 of 5 bird-only images correctly**; the same two species were misclassified. These are different photographs from the customer examples, so this is not a controlled background-removal test.
- **Background swaps (controlled experiment):** We kept each of five bird cutouts fixed and tested it on four replacement backgrounds. The model classified **18 of 25** resulting images correctly. Compared with each bird's prediction on black, its predicted class changed in **3 of 20 swaps (15%)**:

| Bird | Changed predictions | Flip rate |
|---|---:|---:|
| Cape May Warbler | 0/4 | 0% |
| Common Tern | 0/4 | 0% |
| Slaty-backed Gull | 2/4 | 50% |
| Sooty Albatross | 1/4 | 25% |
| White Pelican | 0/4 | 0% |
| **Total** | **3/20** | **15%** |

Both misclassified waterbird cutouts were predicted as waterbirds on the water background. The results show that background changes can affect predictions, but do not show that background is the only cue.



## Run the analysis

Open a terminal in this folder and run:

```powershell
python Start.py
python GradCAM.py --experiment original_images
python GradCAM.py --experiment birds_only
python BackgroundSwap.py
```

Use a Python environment with PyTorch, torchvision, Pillow, and NumPy installed.

## Scripts

- `Start.py` — predicts classes and scores for the original images and bird-only cutouts.
- `GradCAM.py` — creates heatmaps that visualize image regions related to predictions.
- `BackgroundSwap.py` — tests bird cutouts on different backgrounds and calculates the prediction flip rate.

## Data and outputs

- `waterbirds_erm_resnet18_biased.pt` — provided model checkpoint.
- `Test Images/` — customer images, bird cutouts, and replacement backgrounds.
- `gradcam_results/` — Grad-CAM images and prediction files.
- `quantitative_results/` — prediction scores, background-swap composites, and flip-rate CSVs.

New quantitative results are saved in timestamped folders.

