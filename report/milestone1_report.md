# CSE480: Machine Vision — Fall 2026
## Milestone 1 Report: Features, mRMR Selection, and Nearest-Neighbour Classification

**Dataset:** Oxford-IIIT Pet (7,349 images, 37 cat & dog breeds)  
**Environment:** Google Colab Pro — Tesla T4 GPU (14.56 GB VRAM), 12.67 GB RAM, Python 3.13.18  
**Seed:** `42` | **Code Repository:** `https://github.com/jessicasamy/CSE480-Machine-Vision-Project`

---

## 1. Summary

This report presents a leakage-free, reproducible comparison of three image representation paradigms on the 37-breed **Oxford-IIIT Pet** dataset using strictly from-scratch preprocessing, handcrafted descriptors, standardisation, and vectorised NumPy `1-NN` / `K-NN` classifiers. All preprocessing, descriptor hyperparameters, Bag-of-Visual-Words vocabulary size, `K`, distance metric, and `mRMR` subset size were chosen exclusively on a stratified **validation split (`VAL`, `n = 736`)**, while the official **`TEST` split (`n = 3,669`)** was reserved for final reporting.

| Representation | Feature Count | 1-NN TEST Acc (%) | Tuned K-NN Setting | Tuned K-NN VAL (%) | Tuned K-NN TEST (%) | TEST Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Handcrafted (`handcrafted_all`) | 444 | 8.78% | `K=15`, cosine | 18.61% | 11.28% | 0.1108 |
| SIFT Bag of Visual Words (`bovw`) | 100 | 6.81% | `K=15`, cosine | 11.55% | 9.38% | 0.0875 |
| Frozen `Swin-Tiny` (`backbone`) | 768 | 87.44% | `K=15`, cosine | **92.80%** | **90.00%** | **0.8975** |
| Concatenated (`ALL`) | 1,312 | 82.47% | `K=15`, cosine | 91.30% | 88.39% | 0.8814 |
| `mRMR k=100` on `ALL` | 100 | — | `K=15`, cosine | 90.76% | 88.09% | 0.8772 |

**Main finding:** Pretrained Vision Transformer embeddings (`swin_tiny_patch4_window7_224`, zero fine-tuning) outperformed the combined handcrafted pipeline by **`+78.72` percentage points** (`90.00%` vs. `11.28%` `TEST` accuracy) while running **`5.0×` faster** during extraction (`4.06` vs. `20.36 ms/img` on T4 GPU). Concatenating classical and BoVW features into `ALL` slightly diluted cosine similarity (`88.39%`, `-1.61%`), whereas `mRMR` (`mrmr-selection 0.2.8`, FCQ ratio) recovered `88.09%` using **100% frozen `Swin-Tiny` columns** — slashing memory by **`13.1×`** (`2.80` vs. `36.78 MB`) and prediction latency by **`4.0×`**. *(Random guessing across 37 breeds equals `2.70%`.)*

---

## 2. Data and Splits

- **Dataset:** Oxford-IIIT Pet contains **7,349 RGB photographs** across **37 breeds** (25 dog breeds, 12 cat breeds, ~200 images per breed) at varying aspect ratios and resolutions. Every image ships with a breed label (`0..36`) and a pixel-level trimap mask (`1: pet`, `2: background`, `3: border`).
- **Official-to-project split mapping (`SEED = 42`):**
  - Official `trainval` (`3,680` images) was partitioned **80 / 20 stratified by breed** into **`TRAIN` (`2,944` images)** and **`VAL` (`736` images)**.
  - Official `test` (`3,669` images) was kept completely untouched as **`TEST`**.
- **Index files and integrity:** Frozen index arrays were saved once in `splits/`:
  - `splits/train_idx.npy` and `splits/val_idx.npy` store positions inside `OxfordIIITPet(split="trainval")`.
  - `splits/test_idx.npy` stores positions inside `OxfordIIITPet(split="test")`.
  - `splits/split_manifest.json` records class names, counts, seed, split ratio, and SHA-256 checksums checked automatically on load; unit tests enforce zero overlap and complete breed coverage.
- **Square resize policy:** **Direct resize** using `cv2.INTER_AREA` when shrinking (anti-aliased area averaging) and `cv2.INTER_LINEAR` when enlarging (`cv2.INTER_NEAREST` for trimap masks). This avoids artificial padding borders (which inject fake flat regions into LBP/GLCM and strong artificial edges into HOG) and prevents center-cropping from removing ears, snouts, or tails near image edges.
- **Supporting artifacts:** `results/tables/dataset_split_summary.csv`, `results/figures/fig_01_breed_split_distribution.png`, `results/figures/fig_02_samples_trimaps_and_resize_modes.png`.

---

## 3. Methods

### 3.1 From-Scratch Preprocessing (`src/preprocessing.py`)
Every operation was implemented from scratch using NumPy and separable 1D reflective convolution (`scipy.ndimage.convolve1d`), reserving OpenCV strictly for I/O, resizing, and RGB/HSV/greyscale conversion:
- **Filtering:** Separable box mean (`3×3`, `5×5`), separable Gaussian (`5×5`, `σ ∈ {1.0, 2.0}`), and sliding-window median (`3×3`, `5×5`).
- **Contrast (brightness-preserving):** Custom `compute_histogram_u8` via integer bin mapping and `np.bincount`; CDF-derived `2%–98%` contrast stretching and CDF histogram equalisation applied **strictly to the HSV Value (`V`) channel** so coat hue never shifts.
- **Normalisation:** Per-image global z-score standardisation clipped to `[-3σ, +3σ]` and rescaled linearly to `uint8 [0, 255]`.
- **Resizing:** Direct resize comparison across `128×128`, `96×96`, and `64×64`.
- **Selected configuration (strictly by `VAL` accuracy in Table 1.1):** **`gaussian_5x5_sigma1`** at **`128×128`** (no contrast change, no intensity normalisation).

### 3.2 Method 1 — Handcrafted Descriptors (`src/descriptors.py`)
All three descriptor families were implemented from scratch with zero `skimage.feature` calls (cross-checked against `skimage` *inside `tests/` only*) and tuned on `VAL` using `1-NN` Euclidean (`results/tables/handcrafted_hyperparam_tuning.csv`):

| Family | Final `VAL`-Chosen Settings | Dim | Notes |
| :--- | :--- | :---: | :--- |
| **Colour** | `rgb_bins=16`, `hue_bins=18`, `sat_threshold=30` | 90 | Mean/std/skew/excess-kurtosis across R,G,B,H,S,V (24) + normalised RGB histograms (48) + saturation-gated Hue histogram (18) |
| **Uniform LBP** | `P=8`, `R=1.0`, `grid=4×4` (plus full image) | 170 | Precomputed 256-entry circular-transition LUT + bilinear NumPy sampling; `17 × 10 = 170` |
| **GLCM** | `levels=16`, `distances=[1, 2]`, `angles=[0°, 45°, 90°, 135°]` | 40 | Symmetric normalised co-occurrence matrix; Contrast, Homogeneity, Energy, Correlation, Entropy (`2×4×5`) |
| **HOG (standalone)** | `cell=16×16`, `block=2×2`, `bins=9`, `clip=0.2` (L2-Hys) | 1,764 | Dalal-Triggs center-aligned linear orientation voting; `7×7` blocks × `36 = 1,764` |
| **Pooled HOG** | `cell=16×16`, `bins=9`, `pool_grid=4×4` (L2-normalised) | 144 | Used inside `handcrafted_all` and `ALL` so unpooled HOG does not dominate z-score distances |
| **`handcrafted_all`** | `[colour, lbp, glcm, pooled_hog]` | **444** | Balanced multi-family vector |

### 3.3 Method 2 — Frozen Pretrained Vision Transformer (`src/backbone.py`)
- **Model:** `swin_tiny_patch4_window7_224` (`timm 1.0.32`, pretrained tag `ms_in1k`).
- **Preprocessing:** Direct resize `224×224`, scaled to `[0, 1]`, ImageNet channel normalisation (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- **Extraction:** Classification head stripped (`num_classes=0`), `model.eval()`, all parameters frozen (`requires_grad=False`), extracting a single `768`-dim globally average-pooled vector per image under `torch.inference_mode()`.

### 3.4 Method 3 — Bag of Visual Words (`src/bovw.py`)
- **Local descriptors:** OpenCV `cv2.SIFT_create(contrastThreshold=0.03, edgeThreshold=10.0)` on greyscale `224×224` images. Zero images produced 0 keypoints (`TRAIN` mean `388.2`, min `39`, max `1,701`; `VAL` mean `393.6`; `TEST` mean `397.8`).
- **Visual vocabulary:** Subsampled at most `200` descriptors per `TRAIN` image (`568,174` total `TRAIN` descriptors). Fitted `MiniBatchKMeans(batch_size=4096, n_init=5, random_state=42)` strictly on `TRAIN` for `k ∈ {100, 200, 500}`.
- **Selection on `VAL`:** Under the `1-NN` Euclidean probe, **`k = 100`** achieved the highest `VAL` accuracy (`6.79%` vs. `5.98%` at `k=200` and `5.84%` at `k=500`), while requiring the least fitting/encoding time (`9.34 s` fit, `0.50 ms/img` encode). *(Note: under `1-NN` cosine, `k=500` reached `11.01%` vs. `10.05%` at `k=100` — an important metric-sensitivity finding.)*
- **Encoding:** Nearest-word assignment via vectorised Euclidean distance + L1 normalisation (zero-keypoint images safely map to all-zero vectors).

### 3.5 Feature Dictionary JSON Schema (`features/feature_dictionary.json`)
Generated automatically by `src/feature_store.py` and verified by unit/runtime checks (`len(columns) == ALL.shape[1] == 1,312`). Composition: `ALL = [colour (0:90), lbp (90:260), glcm (260:300), pooled_hog (300:444), backbone (444:1212), bovw (1212:1312)]`.

| Field | Type | Meaning |
| :--- | :---: | :--- |
| `index` | `int` | 0-based column index inside the `ALL` matrix (`0..1311`) |
| `name` | `str` | Unique identifier (e.g., `backbone_swin_tiny_d125`) |
| `method` | `str` | High-level method: `handcrafted`, `backbone`, or `bovw` |
| `subfamily` | `str` | Specific family: `colour`, `lbp`, `glcm`, `pooled_hog`, `backbone`, or `bovw` |
| `local_index` | `int` | 0-based column index inside its subfamily matrix |
| `computation` | `str` | Formula and hyperparameter description |
| `preprocessing` | `str` | Exact preprocessing applied before extraction |
| `resolution` | `str` | Input resolution (`128x128` or `224x224`) |
| `dtype` | `str` | Stored numeric type (`float32`) |

### 3.6 Feature Selection with mRMR (`src/feature_selection.py`)
- **Package & version:** **`mrmr-selection 0.2.8`** (`mrmr.mrmr_classif`).
- **Verified default measures & combination rule:** Relevance = **ANOVA F-statistic** (`relevance='f'`); Redundancy = **mean absolute Pearson correlation** (`redundancy='c'`, `denominator='mean'`); Combination = **ratio (`relevance / mean_redundancy`, FCQ)**.
- **Leakage-free application:** Fitted strictly on `TRAIN` `ALL` (`1,312` original columns; zero-variance columns dropped on `TRAIN` only) for `k ∈ {20, 50, 100}`. Original feature values of the selected columns were passed to our `TRAIN`-fitted `FeatureStandardizer` and evaluated with `ALL`'s locked K-NN setting (`K=15`, cosine).

### 3.7 From-Scratch Nearest-Neighbour Classifiers (`src/knn_classifier.py`)
- Pure NumPy implementation (no `sklearn.neighbors` or `sklearn.preprocessing` outside `tests/`).
- **`FeatureStandardizer`:** Z-score fitted on `TRAIN` only (columns with `std < 1e-8` guarded with `scale = 1.0`).
- **Vectorised distances:** Chunked query blocks (`batch_size=256`, no loops over image pairs) using BLAS GEMM for Euclidean (`||q||² - 2 q·rᵀ + ||r||²`) and Cosine (`1 - q̂·r̂ᵀ`).
- **Tie-breaking:** Majority vote over top-`K` nearest neighbours; ties are broken by the class of the **nearest** tied neighbour.

---

## 4. Network Architectures

### Frozen Feature Extractor: `swin_tiny_patch4_window7_224` (`timm`, tag `ms_in1k`)

```text
Input Image            [3 × 224 × 224]  (ImageNet normalised RGB)
   │
   ▼  Patch Partition & Linear Embedding (4×4 Conv, stride 4)   [PRETRAINED / FROZEN]
Stage 1 (×2 Swin Blocks, window 7×7, 3 heads)  ──► [96 × 56 × 56]
   │
   ▼  Patch Merging (2×2 downsample)                              [PRETRAINED / FROZEN]
Stage 2 (×2 Swin Blocks, window 7×7, 6 heads)  ──► [192 × 28 × 28]
   │
   ▼  Patch Merging (2×2 downsample)                              [PRETRAINED / FROZEN]
Stage 3 (×6 Swin Blocks, window 7×7, 12 heads) ──► [384 × 14 × 14]
   │
   ▼  Patch Merging (2×2 downsample)                              [PRETRAINED / FROZEN]
Stage 4 (×2 Swin Blocks, window 7×7, 24 heads) ──► [768 × 7 × 7]
   │
   ▼  LayerNorm + Global Average Pool                             [PRETRAINED / FROZEN]
Output Embedding       [768]            (Classification head stripped: num_classes=0)
```

- **Total parameters:** `27,519,354` (**`27.52 M`**) | **Trainable parameters:** `0` (`100%` pretrained & frozen) | **New layers:** None (head removed).

---

## 5. Experimental Protocol

| Component | Fitted / Computed On | Decided / Tuned On | Evaluated Once On |
| :--- | :---: | :---: | :---: |
| Preprocessing choice (Table 1.1) | Per-image (no fit) | `VAL` (`n=736`) | — |
| Handcrafted hyperparameters | Per-image (no fit) | `VAL` (`n=736`) | — |
| Frozen `Swin-Tiny` weights | ImageNet-1k (external) | Fixed (`num_classes=0`) | — |
| BoVW `MiniBatchKMeans` & `k` | `TRAIN` (`≤200` desc/img) | `VAL` (`n=736`) | — |
| `FeatureStandardizer` (mean/std) | `TRAIN` (`n=2,944`) | — | Applied unchanged to `VAL`/`TEST` |
| `mRMR` selector & `k` | `TRAIN` (`n=2,944`) | `VAL` (`n=736`) | `TEST` (`n=3,669`) |
| `1-NN` Euclidean | `TRAIN` (`n=2,944`) | No hyperparameters | `TEST` (`n=3,669`) |
| `K-NN` (`K ∈ {3,5,9,15} × {Euc, Cos}`) | `TRAIN` (`n=2,944`) | `VAL` (`n=736`) | `TEST` (`n=3,669`) |

- **Hardware & software:** Google Colab Pro, `Tesla T4` (`14.56 GB` VRAM), `12.67 GB` RAM, `Linux-6.6.159+-x86_64`, Python `3.13.18`, `numpy 2.4.6`, `scipy 1.16.3`, `scikit-learn 1.6.1`, `opencv-python 5.1.0.95`, `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `timm 1.0.32`, `mrmr-selection 0.2.8`.
- **Verification:** All **`38 / 38` unit tests** passed (`23.18s`).

---

## 6. Results

### Table 1.1 — Preprocessing Ablation (Fixed 444-dim Probe, `1-NN` Euclidean on `VAL`)

| Configuration | Factor | Size | Feature Count | VAL Acc (%) | Δ vs. Baseline | VAL Macro-F1 | Time/img (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_128` | baseline | 128 | 444 | 16.71% | 0.00 | 0.1539 | 18.40 |
| `mean_3x3` | filtering | 128 | 444 | 17.53% | +0.82 | 0.1673 | 18.61 |
| `mean_5x5` | filtering | 128 | 444 | 15.90% | -0.81 | 0.1524 | 18.16 |
| **`gaussian_5x5_sigma1`** ✅ | filtering | 128 | 444 | **18.07%** | **+1.36** | **0.1700** | 18.44 |
| `gaussian_5x5_sigma2` | filtering | 128 | 444 | 15.90% | -0.81 | 0.1512 | 18.67 |
| `median_3x3` | filtering | 128 | 444 | 16.71% | 0.00 | 0.1550 | 23.24 |
| `median_5x5` | filtering | 128 | 444 | 17.39% | +0.68 | 0.1654 | 31.03 |
| `contrast_stretch_2_98` | contrast | 128 | 444 | 17.53% | +0.82 | 0.1614 | 17.93 |
| `histogram_equalisation` | contrast | 128 | 444 | 16.44% | -0.27 | 0.1555 | 18.38 |
| `intensity_normalisation` | normalisation | 128 | 444 | 17.12% | +0.41 | 0.1597 | 18.37 |
| `resize_96x96` | resizing | 96 | 444 | 16.98% | +0.27 | 0.1584 | 11.58 |
| `resize_64x64` | resizing | 64 | 444 | 16.85% | +0.14 | 0.1556 | 7.30 |
| `combined_winners` | combined | 96 | 444 | 14.95% | -1.76 | 0.1402 | 12.54 |

*Interpretation:* With the 444-feature handcrafted probe and 1-NN Euclidean classifier held fixed, `gaussian_5x5_sigma1` achieved the highest validation accuracy at `18.07%` (`+1.36%` over `16.71%` baseline, macro-F1 `0.1700`) at virtually identical runtime (`18.44` vs. `18.40 ms/img`). Gentle Gaussian smoothing (`σ=1.0`) suppresses high-frequency JPEG and background noise while preserving macro-scale contours, whereas heavier smoothing (`mean_5x5` and `gaussian_5x5_sigma2`, both `15.90%`) washes out fine fur texture needed by LBP and GLCM. Combining all individually positive transforms (`combined_winners`: `96×96` + Gaussian + contrast stretch + intensity norm) degraded validation accuracy sharply to `14.95%` (`-1.76%`), demonstrating destructive interaction across chained transforms. Because `1.0%` corresponds to only ~7.4 images on the 736-image validation set, only the `gaussian_5x5_sigma1` gain and `combined_winners` drop exceed the `±1%` noise band.

*Figures:* `results/figures/fig_m1_preprocessing_before_after_histograms.png` and `results/figures/fig_m1_table_1_1_val_accuracy.png`.

---

### Table 1.2 — Feature Sets Comparison (`1-NN` Euclidean & Tuned `K-NN`)

| Feature Set | Dim | 1-NN VAL (%) | 1-NN TEST (%) | 1-NN TEST F1 | Best `(K, metric)` | Tuned VAL (%) | Tuned TEST (%) | Tuned TEST F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `colour` | 90 | 12.36% | 5.40% | 0.0549 | `(3, euclidean)` | 12.09% | 5.42% | 0.0553 |
| `lbp` | 170 | 11.28% | 7.55% | 0.0767 | `(15, euclidean)` | 12.91% | 8.75% | 0.0865 |
| `glcm` | 40 | 6.79% | 4.82% | 0.0490 | `(9, cosine)` | 7.47% | 4.99% | 0.0487 |
| `hog` | 1,764 | 7.88% | 6.65% | 0.0654 | `(5, cosine)` | 12.23% | 9.16% | 0.0891 |
| `pooled_hog` | 144 | 7.88% | 4.88% | 0.0493 | `(9, cosine)` | 9.51% | 6.68% | 0.0649 |
| `handcrafted_all` | 444 | 18.07% | 8.78% | 0.0895 | `(15, cosine)` | 18.61% | 11.28% | 0.1108 |
| **`backbone` (Swin-T)** | 768 | **89.67%** | **87.44%** | **0.8728** | `(15, cosine)` | **92.80%** | **90.00%** | **0.8975** |
| `bovw` (SIFT, k=100) | 100 | 6.79% | 6.81% | 0.0649 | `(15, cosine)` | 11.55% | 9.38% | 0.0875 |
| `ALL` | 1,312 | 85.19% | 82.47% | 0.8238 | `(15, cosine)` | 91.30% | 88.39% | 0.8814 |

*Interpretation:* Frozen `Swin-Tiny` embeddings dominated all alternatives, reaching `90.00%` `TEST` accuracy (macro-F1 `0.8975`) compared to `11.28%` for `handcrafted_all` and `9.38%` for `bovw` — a gap of **`+78.72` percentage points** over handcrafted features. Pretrained hierarchical window attention encodes semantic breed traits (ears, muzzle geometry, coat markings) that are robust to pose and background, whereas global colour, LBP, GLCM, and HOG statistics collapse foreground pets and cluttered backgrounds together. Notably, `colour` exhibited the largest `VAL`-to-`TEST` drop (`12.09%` → `5.42%`), while `backbone` generalised closely (`92.80%` → `90.00%`) and `handcrafted_all` (`11.28%`) outperformed every individual handcrafted family. Concatenating all features into `ALL` lowered `TEST` accuracy to `88.39%` (`-1.61%` vs. `backbone`) because z-score standardisation gave equal distance weight to the 544 noisier classical and BoVW columns.

---

### Table 1.3 — K-NN Grid Search Summary (Full 72-Row Grid in `results/tables/table_1_3_knn_grid.csv`)

| Feature Set | Best Euc `VAL` (`K`) | Best Cos `VAL` (`K`) | Chosen Setting | Chosen `VAL` (%) | Single-Shot `TEST` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `colour` | **12.09%** (`3`) | 11.96% (`3/5`) | `(3, euclidean)` | 12.09% | 5.42% |
| `lbp` | **12.91%** (`15`) | 11.82% (`3`) | `(15, euclidean)` | 12.91% | 8.75% |
| `glcm` | 7.07% (`5`) | **7.47%** (`9`) | `(9, cosine)` | 7.47% | 4.99% |
| `hog` | 8.15% (`3`) | **12.23%** (`5`) | `(5, cosine)` | 12.23% | 9.16% |
| `pooled_hog` | 7.61% (`3`) | **9.51%** (`9`) | `(9, cosine)` | 9.51% | 6.68% |
| `handcrafted_all` | 17.53% (`3`) | **18.61%** (`15`) | `(15, cosine)` | 18.61% | 11.28% |
| `backbone` | 90.62% (`3/5`) | **92.80%** (`15`) | `(15, cosine)` | 92.80% | 90.00% |
| `bovw` | 8.83% (`9`) | **11.55%** (`15`) | `(15, cosine)` | 11.55% | 9.38% |
| `ALL` | 88.18% (`15`) | **91.30%** (`15`) | `(15, cosine)` | 91.30% | 88.39% |

*Interpretation:* Cosine distance outperformed Euclidean distance on **7 of 9 feature sets**, with its largest margins on high-dimensional directional representations: `hog` (`+4.08%` on `VAL`), `ALL` (`+3.12%`), `bovw` (`+2.72%`), and `backbone` (`+2.18%`). Angular similarity naturally discounts vector-norm variations caused by lighting, contrast, or keypoint count in deep embeddings, gradient descriptors, and sparse visual-word histograms. Euclidean distance edged out cosine only on compact lower-dimensional `colour` (`+0.13%`) and `lbp` (`+1.09%`), where absolute standardised deviation differences carried useful signal. Increasing `K` to `9` or `15` improved variance stability across nearly every representation (6 of 9 sets peaked at `K=15` or `K=9`), though on `736` validation images small gaps like `0.13%` (`colour`) are well within sampling noise.

*Figure:* `results/figures/fig_m1_val_acc_vs_k_all_sets.png`.

---

### Table 1.4 — mRMR Feature Selection on `ALL` (`K=15`, Cosine; `mrmr-selection 0.2.8` FCQ Ratio)

| Setting | Selected `k` | VAL Acc (%) | VAL Macro-F1 | TEST Acc (%) | TEST Macro-F1 | Selection Time (s) | Handcrafted | Backbone | BoVW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ALL` (no selection) | 1,312 | **91.30%** | 0.9126 | **88.39%** | 0.8814 | 0.00 | 444 | 768 | 100 |
| `mRMR k=20` | 20 | 80.16% | 0.7965 | 78.74% | 0.7795 | 16.70 | 0 | **20** | 0 |
| `mRMR k=50` | 50 | 89.13% | 0.8868 | 87.00% | 0.8667 | 29.25 | 0 | **50** | 0 |
| **`mRMR k=100`** ✅ | 100 | **90.76%** | **0.9055** | **88.09%** | **0.8772** | 50.45 | 0 | **100** | 0 |

*Interpretation:* Using `mrmr-selection 0.2.8` (ANOVA F-statistic / mean Pearson correlation, FCQ ratio) on `TRAIN` `ALL`, every single selected feature across `k ∈ {20, 50, 100}` belonged to the frozen **`Swin-Tiny` backbone** (`0` handcrafted, `0` BoVW). Individual deep embedding dimensions exhibit vastly higher F-statistic class relevance than raw texture, colour, or visual-word counts, causing greedy mRMR to exclude classical columns completely. With just `k=100` features (`92.4%` dimensionality reduction), validation accuracy reached `90.76%` and `TEST` accuracy reached `88.09%` — matching the full `1,312`-dim `ALL` matrix (`88.39%`) within `0.30%`. The trade-off is a one-time `50.45 s` `TRAIN` selection cost, while `k=20` (`78.74%`) discards too many class-distinguishing axes for 37-way recognition.

*Figure:* `results/figures/fig_m1_mrmr_val_acc_and_composition.png`.

---

### Confusion Matrix Analysis (`results/figures/fig_m1_confusion_matrices.png`)

*Interpretation:* Row-normalised `37×37` `TEST` confusion matrices reveal a qualitative shift in error modes between classical and deep features. On `handcrafted_all` (`11.28%`), frequent misclassifications cross unrelated species or body types sharing coat colour (e.g., *Saint Bernard → German Shorthaired* `16.0%`, *Pug → Saint Bernard* `14.0%`, *Samoyed → Ragdoll* `14.0%`). By contrast, `backbone` (`90.00%`) concentrates nearly all remaining errors among genuinely similar fine-grained breeds within the same species (*Ragdoll → Birman* `26.0%`, *Abyssinian → Bengal* `25.5%`, *Bengal → Egyptian Mau* `24.0%`, *American Pit Bull Terrier → Staffordshire Bull Terrier* `23.0%`). Compressing to `mRMR k=100` amplified ambiguity on the hardest spotted-cat pair (*Bengal → Egyptian Mau* rose from `24.0%` to `42.0%`), highlighting the value of retaining more than `100` dimensions when separating near-identical coats.

---

### Table 1.5 — Cost & Latency Benchmarks (`Tesla T4`, `12.67 GB` RAM, Median of 3 Repeats)

| Config | Dim | Extraction (ms/img) | Total Matrix (MB) | mRMR Time (s) | Pred `K=1` (ms/img) | Pred `K=5` (ms/img) | Pred `K=15` (ms/img) | TEST Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `colour` | 90 | 16.66 | 2.52 | 0.00 | 0.0165 | 0.0735 | 0.0760 | 5.42% |
| `lbp` | 170 | **0.92** | 4.77 | 0.00 | 0.0423 | 0.1007 | 0.0494 | 8.75% |
| `glcm` | 40 | 1.38 | 1.12 | 0.00 | 0.0083 | 0.0352 | 0.0337 | 4.99% |
| `hog` | 1,764 | 1.42 | 49.45 | 0.00 | 0.1677 | 0.1988 | 0.3735 | 9.16% |
| `pooled_hog` | 144 | 1.40 | 4.04 | 0.00 | 0.0333 | 0.0441 | 0.0434 | 6.68% |
| `handcrafted_all` | 444 | 20.36 | 12.45 | 0.00 | 0.0481 | 0.0738 | 0.0726 | 11.28% |
| **`backbone` (Swin-T)** | 768 | **4.06** | 21.53 | 0.00 | 0.0726 | 0.1002 | 0.1869 | **90.00%** |
| `bovw` (SIFT) | 100 | 28.08 | 2.80 | 0.00 | 0.0241 | 0.0939 | 0.0807 | 9.38% |
| `ALL` | 1,312 | 52.49 | 36.78 | 0.00 | 0.1206 | 0.1629 | 0.1578 | 88.39% |
| `mRMR k=20` | 20 | 52.49* | **0.56** | 16.70 | 0.0108 | 0.0328 | 0.0519 | 78.74% |
| `mRMR k=50` | 50 | 52.49* | 1.40 | 29.25 | 0.0183 | 0.0874 | 0.0884 | 87.00% |
| `mRMR k=100` | 100 | 52.49* | 2.80 | 50.45 | 0.0340 | 0.0756 | 0.0390 | 88.09% |

*\*Full `ALL` extraction time shown as upper bound; at inference only the 100% `backbone`-selected dimensions (`4.06 ms/img`) are needed.*

*Interpretation:* Across all Milestone 1 configurations, the frozen `Swin-Tiny` backbone occupied the **Pareto-optimal frontier** — delivering **`90.00%` accuracy** at **`4.06 ms/img` GPU extraction** (`5.0×` faster than `handcrafted_all` and `6.9×` faster than `bovw` on CPU). Vectorised query latencies stayed sub-millisecond across every representation (`0.008–0.37 ms/img`), scaling monotonically with matrix width (`hog` at `1,764` dims required `49.45 MB` and `0.37 ms/img` at `K=15`). Because `mRMR k=100` kept only `Swin-Tiny` features, deploying it needs just `2.80 MB` and `0.039 ms/img` prediction latency (`4.0×` faster than `ALL`, `4.8×` faster than full `backbone`) for only `-1.91%` accuracy vs. `backbone`. Hardware differences (batched T4 GPU for `backbone` vs. single-threaded CPU for `colour`/`bovw`) should be noted when comparing extraction speed directly.

*Figure:* `results/figures/fig_m1_accuracy_vs_cost.png`.

---

## 7. Discussion

- **What worked best:** Pretrained hierarchical self-attention (`Swin-Tiny`) provided strongly clustered, breed-separable representations out of the box (`90.00%` `TEST` with simple cosine `15-NN`). From-scratch validation caught destructive preprocessing interactions (`combined_winners` dropping `-1.76%`), and `mRMR` proved that `< 8%` of `ALL` retains nearly all of its predictive power.
- **What did not work:** Low-level handcrafted descriptors (`4.99%–11.28%`) and `k=100` SIFT BoVW (`9.38%`) cannot isolate pets from arbitrary backgrounds or capture holistic face/body geometry. Moreover, naive feature concatenation (`ALL`) hurt `backbone` accuracy (`-1.61%`) under equal-variance standardisation.
- **Key limitations:**
  1. Single random seed (`42`) and a modest validation set (`736` images → `~1%` noise floor).
  2. Whole-image descriptors absorb cluttered backgrounds (motivating the **segmentation models** in Milestone 2).
  3. `bovw` vocabulary size was selected via `1-NN` Euclidean (`k=100`), though cosine later proved stronger (`k=500` reached `11.01%` `VAL` `1-NN`).
  4. `swin_tiny_patch4_window7_224` was frozen without domain adaptation — **Milestone 2** will quantify how much fine-tuning improves over `90.00%`, especially on look-alike cat/terrier breeds.

---

## 8. Individual Contributions

*(Update member names to match Git commit history before exporting final PDF.)*

| Member | Modules / Notebooks Owned | Experiments & Figures | Report Sections & Tests |
| :--- | :--- | :--- | :--- |
| Member 1 | *Fill in* | *Fill in* | *Fill in* |
| Member 2 | *Fill in* | *Fill in* | *Fill in* |
| Member 3 | *Fill in* | *Fill in* | *Fill in* |
| Member 4 | *Fill in* | *Fill in* | *Fill in* |
| Member 5 | *Fill in* | *Fill in* | *Fill in* |
