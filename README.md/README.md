# Plant Leaf Disease Detection Using Deep Learning

My graduation project at Lamar University (team of 3). **My part: the baseline CNN, built and trained from scratch** — my teammates worked with pre-trained models on the same datasets. This repo holds the CNN pipeline I built for the project plus the verified results from my presentation.

## What I built

- A baseline convolutional neural network from scratch — random initialization, **no pretrained weights**
- 4 blocks (32 / 64 / 128 / 256 filters); each block: 2 convolutions, batch normalization, ReLU, max pooling, dropout
- ~1.24 million parameters
- Platform: **Google Colab** (T4 GPU) · Framework: **TensorFlow / Keras** · Seed 42

## Data and setup

- Datasets: **PlantVillage** and **PlantWild** (89 classes)
- 15% held out as an untouched test set; 5-fold cross-validation on the remaining 85%
- Max 6 epochs per fold (GPU time was limited)

## Results

**PlantVillage:** 67.1% accuracy (± 8.5), macro F1 64.5%. Best class: tomato yellow leaf curl virus (F1 0.824). One longer single-fold run (up to 40 epochs) reached 88.7% accuracy — the design works when it gets training time. Confusion matrix computed on the untouched test set.

**PlantWild:** 5.5% test accuracy (± 1.3), macro F1 3.2% — with 89 classes and only ~140 training images per class, this dataset was too thin to learn from (random guessing is 1.1%). Reported honestly: it shows the limit, not a win.

## Files

- `cnn_pipeline_starter.py` — the full pipeline I built for this project: load, preprocess, augment, build, train, evaluate, save. It runs end to end on Colab.
- `CNN_Pipeline_Walkthrough.md` — step-by-step walkthrough of the pipeline.
