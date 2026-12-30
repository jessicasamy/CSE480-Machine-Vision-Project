# CSE480: Machine Vision — Fall 2026
## Oxford-IIIT Pet Recognition & Segmentation (Google Colab)

This repository implements the two-milestone **Oxford-IIIT Pet** computer vision project (37 cat and dog breeds, 7,349 images, pixel-level trimap masks). All notebooks are designed to run on **Google Colab** with **Google Drive** persistence—no local Python installation or GPU execution is required.

---

## Repository Structure

```text
.
├── configs/                 # Central experiment configuration (m1.yaml)
├── features/                # Cached feature matrices (.npy) & feature_dictionary.json
├── notebooks/               # Google Colab notebooks (execution entry points)
├── report/                  # Milestone 1 & Milestone 2 PDF reports
├── results/
│   ├── figures/             # Generated PNG figures for reports
│   └── tables/              # Generated CSV result tables (1.1–1.5, 2.1–2.4)
├── splits/                  # Frozen stratified index files (train_idx, val_idx, test_idx)
├── src/                     # Reusable, tested Python modules imported by notebooks
├── tests/                   # Unit tests run inside Colab via pytest
├── pyproject.toml           # Project metadata & pytest configuration
└── requirements.txt         # Colab-optimized dependencies
```

---

## Google Colab Workflow

1. Repository: `https://github.com/jessicasamy/CSE480-Machine-Vision-Project` (**Private**).
2. Open any notebook in `notebooks/` directly in **Google Colab** (`File -> Open notebook -> GitHub`, tick **Include private repos** once to authorize Colab).
3. Select a GPU runtime when needed: **`Runtime -> Change runtime type -> T4 GPU`**.
4. Run the bootstrap cell at the top of the notebook to:
   - Clone/locate the repository and install extra dependencies (`pip install -q -r requirements.txt`).
   - Mount **Google Drive** so raw/cached datasets (`data/`), model checkpoints, splits, features, and results persist across Colab disconnects.
   - Fix all random seeds (`SEED = 42`).

### Cloning the Private Repository Inside Colab
- Add a fine-grained GitHub Personal Access Token (with read-only **Contents** access to `CSE480-Machine-Vision-Project`) in Colab's **Secrets (`🔑`)** sidebar as `GITHUB_TOKEN` and toggle notebook access **on**.
- Never paste or commit GitHub tokens directly inside notebook cells.
- Alternatively, upload a copy of the repo folder to Google Drive at `/content/drive/MyDrive/CSE480_Pet_Project`.

### Completed & Active Notebook Roadmap

| Notebook | Milestone | Purpose |
| :--- | :--- | :--- |
| `00_colab_environment_check.ipynb` | Setup (Step 1) | Verify Colab runtime, GPU, library versions, `mrmr_selection` defaults, and run `pytest` |
| `01_data_splits_and_caches.ipynb` | M1 (Steps 2–3) | Download Oxford-IIIT Pet, create frozen stratified `80/20` splits, build `64/96/128/224` `.npy` caches |
| `02_m1_preprocessing_ablation.ipynb` | M1 (Step 4) | One-change-at-a-time from-scratch preprocessing ablation (Table 1.1 & histogram figures) |
| `03_m1_feature_extraction.ipynb` | M1 (Steps 5–8) | Handcrafted tuning/vis, frozen Swin-Tiny backbone, SIFT BoVW, `.npy` matrices & `feature_dictionary.json` |
| `04_m1_knn_mrmr_and_costs.ipynb` | M1 (Steps 9–12) | NumPy 1-NN/K-NN grid search, `mrmr_selection`, 37×37 confusion matrices, and Tables 1.2–1.5 |
| `05_m1_demo_reproduce.ipynb` | M1 (Step 13) | Fast demo notebook reproducing Tables 1.2 & 1.3 in seconds + live oral-exam playground |
| `06_m2_mask_rcnn_instance_segmentation.ipynb` | M2 (Table 2.3) | Fine-tune COCO Mask R-CNN (`ResNet50-FPN v2`, `2` classes) for instance segmentation |
| `07_m2_classifiers_and_tuning.ipynb` | M2 (Tables 2.1 & 2.4) | Fine-tune 3 pretrained classifiers (≤ 8 trials each) + 20-trial random search on winner |
| `08_m2_semantic_segmentation.ipynb` | M2 (Table 2.2) | Train ResNet-18 U-Net for 3-class trimap segmentation (`256×256`, nearest-neighbour masks) |
| `09_m2_segmentation_comparison_and_sync.ipynb` | M2 Comparison & Sync | Side-by-side dual-resolution Pet-IoU comparison (Mask R-CNN vs. U-Net) + Drive-to-Git artifact sync |

---

## Experimental Integrity & Zero-Leakage Protocol

- **Fixed seed**: `SEED = 42` across `random`, `numpy`, and `torch`.
- **Fixed stratified splits** (saved once in `splits/`):
  - `train_idx.npy` (~2,944 images) and `val_idx.npy` (~736 images) index into the official `trainval` split (3,680 images), stratified 80/20 by breed.
  - `test_idx.npy` (3,669 images) indexes into the official `test` split.
- **Fit on `TRAIN` only**: Scalers, visual vocabularies (`k-means`), `mRMR` selectors, and neural network weights are fitted strictly on `TRAIN`.
- **Decide on `VAL` only**: All preprocessing, hyperparameter, vocabulary size, `K`, distance metric, and `k` (mRMR) choices use `VAL` metrics only.
- **Touch `TEST` once**: Final `TEST` evaluation is run once per chosen model/configuration for final reporting.
- **From-scratch rule (M1)**: Preprocessing filters/contrast/normalisation, Colour/LBP/GLCM/HOG descriptors, `Standardizer`, and vectorised `1-NN`/`K-NN` are implemented from scratch (`skimage.feature.*` and `sklearn.neighbors.*` are allowed only inside `tests/` for cross-checking).
