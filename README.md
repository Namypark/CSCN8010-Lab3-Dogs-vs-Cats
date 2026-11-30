# Lab 3 — Dogs vs Cats: a Custom CNN vs a Fine-Tuned VGG16

**CSCN8010 — Foundations of Machine Learning Frameworks** · Conestoga College

**Author:** Nnamdi Ikengah · Student ID 9085175

The notebook [`Lab3_DogsVsCats_CNN_vs_VGG16.ipynb`](Lab3_DogsVsCats_CNN_vs_VGG16.ipynb) contains all the code, outputs and write-up: EDA, both models, the evaluation, error analysis, talking points for each section, and conclusions.

## Results (2,000 held-out test images)

| Model | Parameters | Accuracy | Precision (dog) | Recall (dog) | F1 (dog) | Average precision |
|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | 0.98 M | 0.854 | 0.848 | 0.862 | 0.855 | 0.932 |
| **VGG16 fine-tuned (ImageNet)** | 18.0 M | **0.979** | **0.983** | **0.975** | **0.979** | **0.985** |

Both rows come from the **best** checkpoint of each model (`ModelCheckpoint`, monitor `val_loss`), reloaded from disk before testing.

## Data

This project uses the Kaggle [Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats) data, limited to the 5,000-image subset defined in the class notebook `05A`:

| Split | File indices | Images |
|---|---|---|
| train | 0 – 999 per class | 2,000 |
| validation | 1,000 – 1,499 per class | 1,000 |
| test | 1,500 – 2,499 per class | 2,000 |

The notebook downloads the archive if `data/kaggle_dogs_vs_cats/train` is missing, then builds `data/kaggle_dogs_vs_cats_small/`. The images and the trained `.keras` checkpoints are git-ignored because of their size. The training histories are committed in [`models/`](models/).

## Reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab Lab3_DogsVsCats_CNN_vs_VGG16.ipynb   # run all cells
```

We trained the models with TensorFlow 2.18 / Keras 3 on an Apple M2 Pro GPU (`tensorflow-metal`). The custom CNN took about 17 minutes and the two VGG16 stages about 8 minutes.

## Notebook structure

1. Obtain the data (the 5,000-image subset)
2. Exploratory data analysis: class balance, image sizes and aspect ratios, colour statistics, duplicate check, sample, edge-case and mean images
3. Input pipeline and data augmentation
4. Model 1: a custom CNN (augmentation, BatchNorm, global average pooling, dropout)
5. Model 2: VGG16, stage 1 (frozen base) and stage 2 (fine-tuning `block5`), with an overfitting analysis
6. Comparison: accuracy, confusion matrices, precision, recall and F1, precision-recall curves
7. Error analysis of the misclassified test images
8. Conclusions
