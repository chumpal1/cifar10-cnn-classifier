# CIFAR-10 CNN Classifier

A compact convolutional network for the 10-class CIFAR-10 image benchmark (32×32 color images), regularized and scheduled to reach **76.6% test accuracy** with about 320k parameters.

<img src="images/sample_images.png" width="420">

## Architecture

```
Input 32×32×3
→ Conv2D 32 (same) → BatchNorm → MaxPool → Dropout 0.25
→ Conv2D 64 (same) → BatchNorm → MaxPool → Dropout 0.25
→ Conv2D 64 (same) → BatchNorm
→ Flatten → Dense 64 (ReLU) → Dropout 0.5 → Dense 10 (logits)
```

## Training

- Adam at learning rate 0.002, sparse categorical cross-entropy (from logits)
- `ReduceLROnPlateau` (halve the learning rate after 2 flat epochs, floor 1e-5) and `EarlyStopping` (patience 5, best weights restored)
- Batch size 64, 10% validation split, fixed random seed
- Training stopped after 24 of 30 epochs, as the learning rate stepped down from 2e-3 to 6.25e-5

## Results

| | Accuracy |
|---|---|
| Training (final epoch) | 80.6% |
| Validation (best) | ~78% |
| **Test (10,000 images)** | **76.6%** |

<img src="images/accuracy_curve.png" width="420">

The small train/validation gap shows the batch normalization and dropout layers keeping overfitting in check. An earlier version, with no dropout before the output layer and an early-stopping patience of 3, stopped at epoch 9 with 71.5% test accuracy.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook cifar10_cnn.ipynb
```

Built for Google Colab with a GPU runtime. It is adapted from the [TensorFlow CNN tutorial](https://www.tensorflow.org/tutorials/images/cnn) (Apache 2.0), as edited by Prof. Eric Braude.

## Tech

Python · TensorFlow / Keras · Matplotlib
