# Computer Vision — Portfolio 2, Assignment 1: Model Forensics (Waterbirds)

Forensic analysis of a deployed Waterbirds ResNet-18 classifier (`waterbirds_erm_resnet18_biased.pt`) that achieved **99% accuracy on waterbirds** and **98% accuracy on landbirds** during internal evaluation, yet fails with **99.9% confidence** on real-world customer images.

---

## Repository Structure

```text
Exercise_1/
├── waterbirds_model.py                      # Model definition & checkpoint loader (ResNet-18, 2 classes)
├── waterbirds_erm_resnet18_biased.pt        # Trained model checkpoint (42.7 MB, ERM on Waterbirds)
├── start_ev.py                              # CLI tool to evaluate the model on any image folder
├── grad_cam.py                              # Visual 1: standalone Grad-CAM script (11 pt plots)
├── shap_visual.py                           # Visual 2: standalone Logit-SHAP script (11 pt plots)
├── scale_curves.py                          # Quantitative 1: Scale Curves Excel + plot
├── shap_waterfall.py                        # Quantitative 2: Region SHAP Waterfall Excel + plot
├── requirements.txt                         # Python dependencies
├── .gitignore                               # Excludes __pycache__, .npy caches, and local _archive/
├── README.md                                # Project documentation, code guide, and Task 1–3 report
├── data/
│   ├── customer_images/                     # Original 5 customer example images
│   ├── bird_cutouts/                        # Clean black-background cutouts of the 5 birds
│   ├── backgrounds_only/                    # Clean bird-free backgrounds for the 5 birds
│   ├── counterfactual_backgrounds/          # Background-swap counterfactuals (water, grass, ground, sky)
│   ├── external_habitat_test/               # External real photos on land, mix, and water backgrounds
│   └── crops_and_blur/                      # Tight crop, 50% crop, and crop + blurred background controls
└── results/
    ├── exp1_no_background/                  # Scale-only experiment (plain gray canvas, 30%–95%)
    │   ├── images/                          # Scaled bird images per species
    │   └── plots/
    │       ├── gradcam/                     # Separate Grad-CAM plots (created by run_gradcam())
    │       └── shap/                        # Separate Logit-SHAP plots (created by run_shap())
    ├── exp2_with_background/                # Scale + real background experiment (30%–95%)
    │   ├── images/                          # Scaled birds on real backgrounds (+ 0% bg-only)
    │   └── plots/
    │       ├── gradcam/                     # Separate Grad-CAM plots (created by run_gradcam())
    │       └── shap/                        # Separate Logit-SHAP plots (created by run_shap())
    └── quantitative/
        ├── scale_curves.xlsx                # Scale curves table (created by scale_curves.py)
        ├── shap_waterfall.xlsx              # Region SHAP table (created by shap_waterfall.py)
        ├── 01_scale_comparison_curves.png   # Scale comparison curves (11 pt font)
        └── 05_shap_waterfall_all_birds_30_vs_95.png  # Region SHAP Waterfall (11 pt font)
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Evaluate the model on the 5 customer images (or pass any folder in data/)
python start_ev.py
python start_ev.py data/external_habitat_test

# 2. Run visual methods separately (add --recompute to recompute cached .npy maps)
python grad_cam.py
python shap_visual.py

# 3. Run quantitative methods separately
python scale_curves.py
python shap_waterfall.py
```

---

## Code & Functions Reference

### 1. `waterbirds_model.py`
| Symbol | Description |
| :--- | :--- |
| `CLASS_NAMES` | Label mapping: `{0: "landbird", 1: "waterbird"}`. |
| `load_model(checkpoint_path, device)` | Instantiates a 2-class `resnet18`, loads `checkpoint["state_dict"]`, moves it to `device`, and sets `.eval()` mode. |

### 2. `start_ev.py`
Simple top-to-bottom inference script (accepts an optional folder path argument, defaulting to `data/customer_images`). Loads `waterbirds_erm_resnet18_biased.pt` in `eval()` mode, checks that the folder exists, and prints predicted class, softmax confidence, and `logit(waterbird) - logit(landbird)` for each image.

### 3. `grad_cam.py` *(Visual Method 1 — Grad-CAM)*
- `run_gradcam(recompute=False)` — Computes **Grad-CAM** (`layer4[-1]`) across `30%–95%` for both experiments, caches `.npy` maps in `npy/`, and saves separate 2-row (`Image | Grad-CAM`, 11 pt font) plots in `results/exp1_no_background/plots/gradcam/` and `results/exp2_with_background/plots/gradcam/`.

### 4. `shap_visual.py` *(Visual Method 2 — Logit-SHAP)*
- `run_shap(recompute=False)` — Computes signed Partition **Logit-SHAP** (`blur(64,64)`, `max_evals=1500` on `logit(waterbird) - logit(landbird)`), caches `.npy` maps in `npy/`, and saves separate 2-row (`Image | Logit-SHAP`, 11 pt font) plots in `results/exp1_no_background/plots/shap/` and `results/exp2_with_background/plots/shap/`. *(Named `shap_visual.py` rather than `shap.py` so Python's `import shap` loads the installed library instead of itself.)*

### 5. `scale_curves.py` *(Quantitative Method 1 — Scale Comparison Curves)*
- `run_scale_curves()` — Evaluates all `30%–95%` images plus the `0%` blank-gray baseline, saves `results/quantitative/scale_curves.xlsx` (`Scale_Curves_Data`), and saves `results/quantitative/01_scale_comparison_curves.png` (11 pt font).

### 6. `shap_waterfall.py` *(Quantitative Method 2 — Region SHAP Waterfall)*
- `run_shap_waterfall()` — Sums the saved `30%` and `95%` Logit-SHAP maps inside vs. outside the bird mask for `exp2_with_background`, saves `results/quantitative/shap_waterfall.xlsx` (`SHAP_Waterfall_Data`), and plots `results/quantitative/05_shap_waterfall_all_birds_30_vs_95.png` (11 pt font).

---

## Task 1: Initial Inspection and Hypothesis Formation (5 Points)

### 1. Visual Inspection of Customer Examples & Model Predictions (`data/customer_images/`)
| Bird | Visual Scene & Framing | True Class | Prediction | Confidence | Logit Diff (`W - L`) | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Cape May Warbler | Small yellow/black songbird perched on mossy tree branches | landbird | landbird | 100.00% | -10.38 | Correct |
| Common Tern | White waterbird with raised wings perched on a post over rippled water | waterbird | waterbird | 100.00% | +10.18 | Correct |
| White Pelican | Large white waterbird floating prominently on water | waterbird | waterbird | 100.00% | +11.45 | Correct |
| Slaty-Backed Gull | Dark-winged gull mid-flight over blurry brown land & overcast sky (moderate framing) | waterbird | landbird | 99.91% | -6.99 | **WRONG** |
| Sooty Albatross | Dark gray/brown albatross sitting on a rocky dirt nest with grass blades | waterbird | landbird | 99.89% | -6.82 | **WRONG** |

### 2. Behavior Analysis & Pattern Identification (`data/external_habitat_test/`)
- **Pattern in the 5 customer images:** All 3 birds photographed in stereotypical habitats (`Warbler` on branches, `Tern` and `Pelican` on water) are classified correctly with **100.00% confidence**, whereas both waterbirds photographed on non-water backgrounds (`Gull` over brown land, `Albatross` on rocks/dirt) are misclassified as `landbird` with **99.9% confidence**.
- **Follow-up check on online images of the 2 misclassified species:** To test whether background alone explains the failure, we collected real online photos of the **two misclassified waterbirds** across different backgrounds (**Land**, **Mixed**, and **Water**), plus `Cape May Warbler` as a control (`python start_ev.py data/external_habitat_test`):

| Image (Bird & Background) | Background | True Class | Prediction | Confidence | Logit Diff (`W - L`) | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `Slaty_Backed_Gull_land.jpg` | Land | waterbird | waterbird | 98.33% | +4.08 | Correct |
| `Slaty_Backed_Gull_mix.jpg` | Mixed (land + water) | waterbird | waterbird | 99.45% | +5.20 | Correct |
| `Slaty_backed_Gull_water.jpg` | Water | waterbird | waterbird | 100.00% | +11.55 | Correct |
| `Sooty_Albatross_with_land.jpg` | Land | waterbird | waterbird | 99.56% | +5.42 | Correct |
| `Sooty_Albatross_with_mix.jpg` | Mixed (land + water) | waterbird | waterbird | 97.95% | +3.87 | Correct |
| `Sooty_Albatross_with_water.jpg` | Water | waterbird | waterbird | 99.87% | +6.66 | Correct |
| `Cape_May_Warbler_land.jpg` *(control)* | Land | landbird | landbird | 99.94% | -7.46 | Correct |
| `Cape_May_Warbler_water.jpg` *(control)* | Water | landbird | landbird | 91.19% | -2.34 | Correct |

- **Why this observation motivated H2:** **All 8/8 online images were classified correctly**—including both waterbirds on **land** backgrounds (`98.33%` and `99.56%`), though with noticeably smaller logit margins on land (`+4.08`, `+5.42`) than on water (`+11.55`, `+6.66`). Because the birds in those online photos were **larger and more prominently framed** than in the failed customer examples, background alone could not be the entire explanation.

### 3. Formulated Hypothesis (H2)
- **H2 (Bird Size / Framing):** The model relies on bird size and framing in the image—specifically, smaller birds occupying less of the frame are biased toward `landbird`, even without land habitat cues.

---

## Task 2: Design and Perform a Forensic Analysis (6 Points)

To obtain falsifiable evidence for or against **H2** (while separating scale from background), we designed **two parallel controlled input-modification experiments** across four bird scales (`30%, 50%, 75%, 95%` of a `448×448` canvas, 20 images each):
- **Experiment 1 (`results/exp1_no_background/`):** Clean bird cutouts (`data/bird_cutouts/`) pasted onto a **plain neutral-gray canvas** (zero habitat cues) + a `0%` blank-gray baseline.
- **Experiment 2 (`results/exp2_with_background/`):** The exact same bird cutouts pasted onto their **bird-free real backgrounds** (`data/backgrounds_only/`) + a `0%` background-only baseline.

### 2A. Visual Methods (`python visual_analysis.py`)

#### 1. Grad-CAM (`layer4[-1]`)
- **What we intend to visualize:** Coarse spatial activation maps (`7×7` upsampled to `224×224`) showing which image regions in the final convolutional block activate most strongly for the predicted class.
- **How it helps test our hypothesis:** Tests whether the model attends to the bird as scale increases (`H2`) or whether attention shifts onto surrounding background/canvas regions when the bird is small or surrounded by habitat textures.
- **Application:** Applied to all 5 birds across `30%–95%` in both Experiment 1 and Experiment 2 (`results/exp1_no_background/plots/` and `results/exp2_with_background/plots/`).
- **Interpretation:** On plain gray, Grad-CAM locks onto the bird as scale grows—notably shifting from the dark folded wing onto the head/upper body of `Slaty-Backed Gull` at `75%` right where the prediction flips from `landbird` (`-4.71`) to `waterbird` (`+1.87`). With real backgrounds, Grad-CAM spreads onto surrounding rocky nests (`Albatross`) and branches (`Warbler`) at smaller scales until `95%` locks onto `Albatross`'s eye/head (`+0.57`). *(Limitation: coarse resolution and unsigned.)*

#### 2. Logit-SHAP (Partition Explainer on `logit(waterbird) - logit(landbird)`)
- **What we intend to visualize:** Signed, game-theoretic block attributions directly in raw **logit units** (`red` = pushes toward `waterbird`, `blue` = pushes toward `landbird`), avoiding the softmax saturation that collapses standard probability-SHAP near 99.9%.
- **How it helps test our hypothesis:** Separates foreground bird features from background features with exact sign, showing how bird-region contributions strengthen as scale grows (`H2`) and how real backgrounds compete with bird cues.
- **Application:** `shap.Explainer` with `blur(64,64)` masker (`max_evals=1500`) applied to all 40 images across both experiments.
- **Interpretation:** On plain gray, the background stays neutral (`~0`) while `Common Tern` and `White Pelican` show strong **red** (`waterbird`) blocks on body/wings/beak (`50%–95%`) and `Cape May Warbler` shows **blue** (`landbird`) blocks. For `Gull` and `Albatross`, dark wing/body blocks push **blue** (`landbird`) at `30%–50%` and turn **red** on head/upper body at `75%–95%`. With real backgrounds, signed attribution spreads onto water ripples, branches, and rocks.

### 2B. Quantitative Methods (`python quantitative_analysis.py`)

#### 1. Controlled Scale Curves & 0% Baselines (`Scale_Curves_Data` in Excel / `results/quantitative/01_scale_comparison_curves.png`)
- **What we intend to measure:** Raw logit margin `logit(waterbird) - logit(landbird)` across `30% → 95%` for both experiments, anchored against `0%` blank-gray and `0%` background-only baselines.
- **How it helps test H2:** Directly tests whether changing *only* bird scale on plain gray flips predictions (**H2**), and measures how real backgrounds interact with scale.
- **Application:** Computed by `quantitative_analysis.py` across all 40 scaled images and saved to `Scale_Curves_Data` in `results/quantitative/quantitative_results.xlsx` (plottable directly in Excel).
- **Interpretation:**
  - **0% Blank Gray baseline:** `landbird 99.89%` (`-6.80`) — strong default `landbird` prior when no water or large waterbird is present.
  - **0% Background-Only (`data/backgrounds_only/`):** **5/5 backgrounds alone** (zero bird) predict the exact same class as the original customer images (`Warbler -7.53`, `Tern +1.79`, `Pelican +2.38`, `Gull -4.59`, `Albatross -6.87`).
  - **Experiment 1 (Plain Gray, `30% → 95%`):** At `30%`, **3/4 waterbirds fail** (`Tern -0.34`, `Gull -5.60`, `Albatross -9.99`) and `Pelican` barely passes (`+1.36`). Enlarging to `75%–95%` lifts every waterbird sharply and flips **all 4 waterbirds > 0 by `95%`** (`Pelican +9.03`, `Tern +8.83`, `Gull +1.66`, `Albatross +2.17`), while `Warbler` stays `landbird` at all scales (`-11.62` to `-6.01`).
  - **Experiment 2 (With Background, `30% → 95%`):** Water rescues `Tern` (`+9.24`) and `Pelican` (`+8.90`) even at `30%`, `Gull` recovers at `75%–95%` (`+0.11`, `+0.53`), and `Albatross` is suppressed through `75%` (`-2.75`) before finally flipping at `95%` (`+0.57`). Overall accuracy is **70.0%** in both experiments, yet mean confidence on **wrong** predictions remains **91.9% (No BG)** and **89.7% (With BG)**.

#### 2. Region SHAP Waterfall (`SHAP_Waterfall_Data` in Excel / `results/quantitative/05_shap_waterfall_all_birds_30_vs_95.png`)
- **What we intend to measure:** The exact additive logit decomposition `E[f(X)] + Background (BG) + Bird (FG) = f(x)` for all 5 birds with real backgrounds at `30%` (small) vs. `95%` (large).
- **How it helps test H2:** Explains *why* a waterbird can show red (positive) bird SHAP and still be misclassified when small—because every image starts from a deep negative blurred baseline `E[f(X)] ≈ -6.7` to `-9.3`—and quantifies how much larger the **Bird (FG)** contribution must grow from `30%` to `95%` to cross `0`.
- **Application:** Computed by `quantitative_analysis.py` from the `max_evals=1500` Logit-SHAP maps and exact `224×224` bird masks, exported to `SHAP_Waterfall_Data` in `quantitative_results.xlsx`, and plotted as `05_shap_waterfall_all_birds_30_vs_95.png`.
- **Interpretation:**
  - **Water rescues small waterbirds (`30%`):** For `Common Tern` (`BG +13.76`) and `White Pelican` (`BG +11.78`), the water background alone pushes the score well above `0` (`+9.02` and `+8.78`) even when the bird is tiny (`Bird +2.28` and `+3.91`).
  - **Scale flips failed waterbirds (`30% → 95%`):** On land/rock backgrounds, `Slaty-Backed Gull`'s **Bird (FG)** contribution swings from **`-1.16` at `30%`** (`f(x) = -4.97`, WRONG) to **`+5.34` at `95%`** (`f(x) = +0.59`, Correct). Similarly, `Sooty Albatross`'s **Bird (FG)** contribution nearly triples from **`+2.08` at `30%`** (`f(x) = -3.00`, WRONG — not enough to overcome `E[f(X)] = -7.64`) to **`+5.92` at `95%`** (`f(x) = +0.57`, Correct).
  - **Landbird control (`Warbler`):** `Bird (FG)` stays negative at both scales (`-2.14` at `30%`, `-3.79` at `95%`), keeping `f(x)` deeply below `0` (`-10.18` and `-8.56`).

---

## Task 3: Diagnosis and Verification (4 Points)

### 1. Summary of Evidence (Visualizations, Quantitative Analysis, and Controlled Experiments)
- **Scale-only control (`Plain Gray`, `30%–95%`):** Removing all habitat cues exposes a strong `landbird` default prior (`0%` gray = `-6.80`, `99.89% L`). At `30%` scale, **3/4 waterbirds** fail (`Tern -0.34`, `Gull -5.60`, `Albatross -9.99`); enlarging the exact same cutouts to `75%–95%` flips **all 4 waterbirds > 0** (`Pelican +9.03`, `Tern +8.83`, `Gull +1.66`, `Albatross +2.17`), while `Warbler` stays `landbird` at every scale.
- **Background-only (`0%`) & Scale + Background (`30%–95%`):** **5/5 backgrounds alone** predict the exact original class (`85.7%–99.95%` conf). Water rescues `30%` `Tern` (`+9.24`) and `Pelican` (`+8.90`), while `Albatross`'s rocky/dirt nest (`-6.87` alone) suppresses it through `75%` (`-2.75`) before flipping at `95%` (`+0.57`).
- **Visual & quantitative attribution (`Grad-CAM`, `Logit-SHAP`, `Region SHAP Waterfall`):** The waterfall proves why small out-of-context waterbirds fail—starting from `E[f(X)] ≈ -7.6` to `-9.3`, small bird contributions (`Gull -1.16`, `Albatross +2.08`) cannot cross `0`, whereas `95%` scale boosts `Bird (FG)` to `+5.34` and `+5.92` to flip both to `waterbird`. Meanwhile, water backgrounds alone contribute `+10.69` to `+13.76` logit points.
- **Overconfidence on errors:** Accuracy falls to `70%` under scale/context shifts while wrong predictions average `89.7%–91.9%` confidence (and `99.9%` on the two failed customer originals).

### 2. Verdict on Initial Hypothesis (H2)
- **H2 (Bird size / framing — small bird → landbird): SUPPORTED (as an independent contributing / interacting factor, not the sole cause).**
  - *Direct evidence supporting H2:* In Experiment 1 (plain gray, zero habitat cues), `3/4` waterbirds fail at `30%`, whereas enlarging to `75%–95%` flips all four waterbirds to `waterbird` while `Warbler` stays `landbird` at every scale. The Region SHAP Waterfall confirms `Bird (FG)` logit contribution rises sharply from `30% → 95%` (`Gull -1.16 → +5.34`, `Albatross +2.08 → +5.92`).
  - *Evidence bounding/refining H2:* In Experiment 2 (real backgrounds), water backgrounds alone add `+11.78` to `+13.76` logits and rescue even `30%` waterbirds, while rocky nests (`-6.87` alone) suppress `Albatross` through `75%` (`-2.75`) until `95%` (`+0.57`). Thus, **bird framing/scale (H2) and spurious background shortcuts interact**, rather than scale being the sole cause.

### 3. Why Internal Evaluation Produced 99% / 98% Accuracy Despite Customer Failures
Our experimental results and checkpoint metadata demonstrate directly why the internal test set hid the problem:
1. **Spurious correlations learned under ERM:** Checkpoint metadata confirms `'training': 'ERM on Waterbirds training split'`. Standard ERM exploits easy training correlations—habitat background (`0%` background-only alone reproduces 5/5 original predictions at `85.7%–99.95%` confidence) and typical framing/scale—alongside a strong `landbird` default prior (`-6.80` on empty gray).
2. **Internal test set shares the training bias:** An i.i.d. internal test split drawn from the same correlated distribution consists predominantly of habitat-aligned, well-framed images. Across our own tests, whenever habitat matches class (`Warbler` on branches, `Tern`/`Pelican` on water at every scale `30%–95%`, plus 8/8 large well-framed online photos in `data/external_habitat_test/`), the model achieves **100% accuracy (98%–100% confidence)**—matching the reported 99% / 98% internal accuracy.
3. **Aggregate metrics mask worst-group collapse:** Reporting only overall per-class accuracy hides severe failure on minority/out-of-context groups (`waterbird on land`, small/distant waterbirds without water). Real-world customer images break the training correlation—immediately exposing the shortcuts and triggering confident (`90%–99.9%`) misclassifications.
