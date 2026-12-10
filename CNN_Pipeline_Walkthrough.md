# CNN Pipeline — Plain-English Walkthrough
*For Imran's graduation project. Read this once and you'll be able to explain the whole thing to your professor.*

## The big picture in one paragraph

A CNN pipeline is just a production line for teaching a computer to recognize images. Raw images go in one end, and a trained model that can label new images comes out the other end. Your job is the middle of that line: you take the dataset your teammate preprocesses, run it through the CNN, train it, and show that it actually works.

## The 7 stages (this is what "the pipeline" means)

1. **Load the data** — Read the images and their labels from disk into the program. (Right now the starter script uses CIFAR-10, which downloads itself. When your team picks the real dataset, only this part changes.)
2. **Preprocess** — Clean and standardize the images so the model can learn from them:
   - *Rescale*: pixels are 0–255; divide by 255 so they're 0–1. Models learn much better with small numbers.
   - *Resize*: make every image the same size (e.g. 32×32 or 224×224) so they fit the model.
   - *Split*: divide into train (learns), validation (checks progress during training), and test (final exam, never shown during training).
   - Other common steps: convert to grayscale if color doesn't matter, normalize with mean/std, remove corrupted files.
3. **Augment** — Artificially multiply the training data: randomly flip, rotate, or zoom images. The model sees a "new" version every round, so it memorizes less and generalizes more.
4. **Build the CNN** — Stack the layers. Each block does the same job: `Conv2D` finds features (edges → textures → shapes), `BatchNorm` keeps training stable, `MaxPooling` shrinks the image keeping only the strongest signals, `Dropout` randomly switches off neurons so the model can't just memorize. At the end, dense layers vote on the final class.
5. **Train** — Show the model the training images in batches, let it guess, measure how wrong it was (the *loss*), and nudge its internal numbers (weights) to be less wrong next time. Repeat for several *epochs* (full passes through the data). Three helpers run alongside:
   - *Early stopping*: quit when validation stops improving (saves time, prevents overfitting).
   - *Checkpoint*: auto-save the best version.
   - *Learning-rate reduction*: take smaller steps when progress stalls.
6. **Evaluate** — Test on the test set it has never seen. Report accuracy plus a per-class report and confusion matrix (which classes get mixed up with which).
7. **Save** — Store the trained model file so anyone can load it and classify new images without retraining.

## Key terms (say these confidently)

- **Epoch** — one full pass through all training images.
- **Batch** — the chunk of images processed at once (e.g. 64).
- **Loss** — a number measuring how wrong the model is; training drives it down.
- **Accuracy** — fraction of correct predictions.
- **Overfitting** — the model memorizes training images but fails on new ones (validation accuracy stalls while training accuracy keeps rising).
- **Validation set** — data used to check progress *during* training.
- **Test set** — data used once, at the very end, for the honest final score.
- **Softmax** — the final layer that turns raw scores into probabilities (e.g. "87% cat").

## How to run the starter script (Google Colab)

1. Go to colab.research.google.com → New notebook.
2. Runtime → Change runtime type → GPU (T4) → Save.
3. Upload `cnn_pipeline_starter.py` (Files panel → Upload), or paste it into cells.
4. Run it: `!python cnn_pipeline_starter.py` (or split into cells).
5. First run downloads CIFAR-10 automatically (~170 MB). Training 15 epochs on a free GPU takes roughly 10–20 minutes. Early stopping may finish it sooner.
6. Outputs: test accuracy printed, `cnn_model.keras` saved, `training_curves.png` saved.

## What to tell your professor this week (2-minute version)

> "This week I set up the full CNN pipeline skeleton. Data loading and preprocessing are in place — rescaling, resizing, and a train/validation/test split. I added augmentation — flips, rotations, zooms — to reduce overfitting. The model is a three-block CNN with batch normalization and dropout, trained with Adam, early stopping, and checkpointing. I ran a baseline on CIFAR-10 to verify the whole pipeline works end to end before we plug in our final dataset, and the evaluation gives us accuracy, a per-class report, and a confusion matrix. Next week, once the dataset is finalized, I'll swap in our data and tune from there."

## Your checklist before the next meeting

- [ ] Run the starter script once on Colab — confirm it trains and prints a test accuracy.
- [ ] Open `training_curves.png` — check that validation accuracy rises (not flat, not dropping).
- [ ] Note the baseline test accuracy number — that's your "before" to beat with the real dataset.
- [ ] Decide with your teammate: final dataset, image size, and number of classes — those are the only three things that change in the script.
