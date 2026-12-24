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
