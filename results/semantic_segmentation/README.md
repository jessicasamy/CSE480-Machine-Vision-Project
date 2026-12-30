# Milestone 2 — Semantic segmentation

**David Ehab Fawzy**

Notebook: [08_m2_semantic_segmentation.ipynb](../../notebooks/08_m2_semantic_segmentation.ipynb).

ResNet-18 U-Net; 256×256 images and nearest-neighbor masks; pixel cross-entropy; AdamW, batch 16; fixed team split of 2,944 TRAIN / 736 VAL / 3,669 TEST (seed 42). Two learning rates tested for five epochs each. Selected LR: 0.0003, epoch 5, by validation mean IoU.

| Metric | VAL | TEST |
|---|---:|---:|
| Mean IoU | 77.73% | 77.64% |
| Pet IoU | 86.52% | 85.97% |
| Background IoU | 93.15% | 92.21% |
| Border IoU | 53.52% | 54.72% |
| Pixel accuracy | 92.55% | 92.09% |

Selected trial training time: 139.2 s. Test inference time: 2.32 ms/image (batched GPU forward and argmax, excluding I/O).

- [Table 2.2](table_2_2_semantic_segmentation.csv)
- [Validation trials](validation_trials.csv)
- [PDF report](semantic_segmentation_report.pdf)
- [Per-image test pet IoU](test_pet_iou_per_image.csv)
- [Best model checkpoint (49.9 MB, Google Drive)](https://drive.google.com/file/d/1m-U_nI0gOHqPUN9dLWM4-4yIbCv_BKuL/view)
- [Full Drive artifacts and checkpoints](https://drive.google.com/drive/folders/1cxAwdjCUrHDhs9ijMmj-b8q0BiC1qgna)

To run in Colab, add a shortcut to the shared project folder in My Drive named CSE480_Pet_Project, select a T4 GPU, and execute cells in order. Use the saved final metrics for reporting; do not repeat held-out testing. The instance comparison requires the teammate’s corresponding predictions.
