# Green CNNs for Image Regression

**How small and how green can a cell-counting model be, and still be accurate?**

This project trains a compact CNN from scratch to count cells in fluorescence microscopy images, and compares it with two well-known pretrained models: ResNet-18 and MobileNetV3-Small. Accuracy is only half of the comparison. Every run in the project, including LR searches, ablations, evaluations and failed runs, is measured with [CodeCarbon](https://codecarbon.io/). The final comparison is therefore *error vs. energy and CO₂*, not error alone.

![Error vs CO2 Pareto front](results/figures/figure1_pareto_en.png)

## Highlights

- **Own CNN, 253 k parameters.** Built from scratch. It reaches **test MAE 1.29 cells** at 96 px input, within 8.4 % of the best pretrained model (MobileNetV3-Small, MAE 1.19).
- **Much lighter than the pretrained models.** It is 6× smaller than MobileNetV3-Small and 44× smaller than ResNet-18, with a 1 MB weight file.
- **Lower energy than both pretrained models.** It uses the least energy of the three models in training and in inference per 1,000 predictions. The own CNN family as a whole still costs a little more than each pretrained model, because it also includes the 128 px run, the 96 px ablation and an AMP check.
- **The whole project emitted 3.77 g CO₂eq** (0.0081 kWh over 29 measured runs, 4 of them failed).
- **The test set is used only once.** The final configuration is chosen on validation by a rule fixed in advance, and the code refuses a second test evaluation of the same model.

## Results

| Model | Params | MFLOPs / img | Test MAE | R² | Train kWh | Project kg CO₂eq | ms / img | kWh / 1000 pred | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean baseline | 0 | 0 | 25.833 | 0.000 | – | – | – | – | – |
| **Own CNN 96 px (final)** | **253,425** | **77.0** | **1.292** | **0.9967** | **3.26e-04** | **5.24e-04** | **2.69** | **7.27e-07** | **1.03** |
| Own CNN 128 px (ablation) | 253,425 | 136.9 | 1.034 | 0.9976 | 4.88e-04 | 6.58e-04 | 2.24 | 1.23e-06 | 1.03 |
| MobileNetV3-Small (ImageNet FT) | 1,518,881 | 37.6 | 1.192 | 0.9973 | 1.29e-03 | 1.07e-03 | 15.37 | 2.49e-06 | 6.22 |
| ResNet-18 (ImageNet FT) | 11,177,025 | 1184.4 | 1.568 | 0.9953 | 1.30e-03 | 1.10e-03 | 6.67 | 3.66e-06 | 44.79 |

Full table: [`results/final_table.md`](results/final_table.md).

**Why the 96 px model is the final one.** The 128 px version has a lower test error. The choice is still made on validation, before the test set is touched, with this rule: if `val MAE(96) ≤ 1.05 × val MAE(128)`, pick the cheaper 96 px model. The rule held, so the 96 px model became final. That choice cut training energy by about 33 % and inference energy by about 41 %.

**Target for the own model**

- Within 15 % of the best pretrained model: `MAE_own ≤ 1.15 × MAE_best`.
- Far better than predicting the mean: `MAE_own ≤ 0.6 × MAE_mean`.

The final model meets both.

## The task

The data is **[BBBC005](https://bbbc.broadinstitute.org/BBBC005)**, synthetic fluorescence microscopy images with a known number of cells (1–100). The cell count is read from the file name, so labels are exact.

- **Subset:** stain `w1` (cell body) and 6 focus-blur levels, F ∈ {1, 4, 7, 10, 14, 17}. That is 24 counts × 25 sites × 6 blur levels = 3,600 images.
- **Leakage-free split.** The same `(count, site)` scene appears at every blur level, so the split is grouped by scene. Per count, 17 / 4 / 4 sites go to train / val / test (2,448 / 576 / 576 images, seed 42). `assert`s check that no scene crosses splits.
- **Regression, not classification.** Predicting 48 instead of 50 should cost less than predicting 10 instead of 50.

## Model

```
Input 1×96×96
 └ [Conv3×3 → BN → ReLU → MaxPool2] × 4     channels 16 → 32 → 64 → 128
 └ [Conv3×3 → BN → ReLU]                     128
 └ Global Average Pool → 128
 └ Linear(128→64) → ReLU → Dropout(0.2) → Linear(64→1)   output = count / 100
```

- **Loss:** Huber (β = 0.05).
- **Optimizer:** AdamW (wd 1e-4) with ReduceLROnPlateau and early stopping.
- **Mixed precision:** AMP is on.
- **Augmentation:** D4 symmetries only (90° rotations and flips), which never change the cell count.

All three models use the same split, augmentation, loss, target scaling and stopping rule, so the comparison is fair.

## Energy-saving techniques and what they saved

| Technique | Measured / estimated | Energy saved |
|---|---|---:|
| Input resolution 128 → 96 px (training) | measured | 33 % |
| Input resolution 128 → 96 px (inference) | measured | 41 % |
| Mixed precision (per epoch) | measured | 28 % |
| Early stopping instead of a fixed 40 epochs | estimated | 25 % |
| LR search on a 25 % subset | estimated | 75 % |
| Caching images once instead of decoding TIFFs every epoch | estimated | 99 % |

Details and formulas: [`results/energy_savings.csv`](results/energy_savings.csv) and notebook 04.

## Error analysis

![Own CNN error analysis](results/figures/02_error_analysis.png)

Error grows with cell density, where cells overlap and merge, and with strong blur. Per-blur and per-density tables for all models are in `results/mae_by_blur_all_models.csv` and `results/mae_by_density_all_models.csv`.

## Repository layout

```
green-cnn/
├── data/splits.csv            # fixed grouped train/val/test split (seed 42)
├── notebooks/
│   ├── common.py              # paths, seeding, CodeCarbon tracker, metrics
│   ├── models.py              # OwnCNN, ResNet-18 and MobileNetV3-Small regressors
│   ├── train_utils.py         # training loop, LR search, profiling, one-shot test evaluation
│   ├── viz_utils.py           # worst-error plots
│   ├── 01_data_split_baseline.ipynb
│   ├── 02_own_cnn.ipynb
│   ├── 03_standard_models.ipynb
│   └── 04_footprint_pareto_report.ipynb
├── logs/                      # CodeCarbon output, run registry, training histories
├── results/                   # tables, per-layer profiles, predictions, figures
├── weights/owncnn_res96_v1.pt # final model (1 MB)
├── requirements.txt
├── requirements-lock.txt
└── environment.json
```

The notebooks have Turkish explanations; code, tables and figures are self-explanatory.

## Reproducing

**Hardware used:**

- Intel Core i7-12700H and an RTX 3060 Laptop GPU, on Windows 11.
- Python 3.12, PyTorch 2.5.1 + CUDA 12.1.
- About 8 minutes of measured GPU compute in total.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

1. Download `BBBC005_v1_images.zip` from the [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC005).
2. Put it in `data/` without unzipping. Notebook 01 reads the 3,600 needed files directly from the zip and builds the cache.
3. From the `notebooks/` folder, run notebooks 01 → 04 in order.

Re-running adds new rows to `logs/`, because every run counts toward the footprint. Bump `RUN_VERSION` at the top of notebooks 02–04 before re-running.

**Energy caveats:**

- GPU power is measured through NVML.
- On Windows, CPU power is estimated from TDP and RAM power is a constant.
- Carbon intensity is Türkiye's grid average.

## Credits

- **BBBC005:** Ljosa et al., *Nature Methods*, 2012. CC0 1.0. Images generated with SIMCEP (Lehmussola et al., 2007).
- **Pretrained weights:** torchvision ImageNet weights (BSD-3-Clause).
- **CodeCarbon:** MIT licence.
