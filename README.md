# Breast Ultrasound Lesion Classification

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-breast-ultrasound/blob/main/notebooks/train_colab.ipynb)

**Modality:** Ultrasound
**Dataset:** [aryashah2k/breast-ultrasound-images-dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset)
**Task:** classification

Benign / malignant / normal on BUSI (780 images, small and noisy).

## What this project tries to beat
Small data, so the win is strong regularisation, 5-fold ensembling and honest CV rather than bigger networks.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. The split is **stratified by label** and made at image level (these datasets have no patient ids, so slices or images from one patient can fall on both sides). Training uses 5-fold cross-validation on the remaining 85%; the 5 fold models are averaged for the test prediction. In the published run this gave 663 training/validation images and 117 test images.

- **Methodology.** `convnext_small.fb_in22k_ft_in1k` (timm, pretrained), input 320 px. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, brightness_contrast, rotation up to 15 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | convnext_small.fb_in22k_ft_in1k | resnet50.a1_in1k |
| image size | 320 | 320 |
| max epochs (early-stop patience) | 40 (12) | 10 (12) |
| batch size | 16 | 16 |
| learning rate / weight decay | 0.0002 / 0.05 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | cross-entropy, label smoothing 0.1, class-weighted | cross-entropy |
| folds | 5 | 1 |
| mixup / EMA / TTA | 0.2 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Accuracy, balanced accuracy, macro-F1, Cohen's kappa, ROC AUC, plus sensitivity and specificity for binary tasks. The confusion matrix is saved in `metrics.json` and plotted. Per-class precision and recall are not reported separately; macro-F1 and the confusion matrix cover them.

- **Baseline comparison.** Same split, plain ResNet recipe: accuracy 77.8%; this recipe: 90.6%, which is **higher** (117 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** Grad-CAM heat maps on test images (`results/06_breast_ultrasound/gradcam.png`) show which regions drive each prediction; they are a sanity check, not proof of correct reasoning.

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** 5-fold ensemble; Mask-guided cropping using the provided GT masks; Uncertainty estimation.
<!-- /METHOD -->

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=0.9279, accuracy=0.7778, macro_f1=0.7376, balanced_accuracy=0.7071 |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=0.9895, accuracy=0.9060, macro_f1=0.8923, balanced_accuracy=0.9157 |

![confusion.png](results/06_breast_ultrasound/confusion.png)
![roc.png](results/06_breast_ultrasound/roc.png)
![curves.png](results/06_breast_ultrasound/curves.png)
![gradcam.png](results/06_breast_ultrasound/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: only 117 images (one image is about 0.85 percentage points). **The comparison is not like-for-like:** the baseline is one ResNet50 trained for 10 epochs on one fold, while ours is a 5-fold ConvNeXt ensemble trained for up to 40 epochs with early stopping. The gain (77.8% to 90.6%) therefore mixes model, schedule and ensembling effects.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- 5-fold ensemble
- Mask-guided cropping using the provided GT masks
- Uncertainty estimation

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
