<!-- cspell:words grayscale MNIST convolutional conv overfitting overfits -->

# Handwriting Detection

## Goal

Build a classifier using data from lecture notes, etc. that detects the creators handwriting

### Learning objectives

* Building a neural network and configuring it (size, layers, etc.)
* Knowing, wether the available data is enough

## Todos

1) Collect/Extract data
2) Label the data
3) Transform data so the model can work with it more easily
4) Build and train different neural networks
5) Compare results

## Neural Networks

All models classify 28×28 grayscale crops (MNIST-style, white on black) into 36 classes (`A`–`Z`, `0`–`9`).
The dataset contains 135,554 characters and is split 80/10/10 into training, validation and test set (fixed seed).
Training uses Adam, cross-entropy loss and a batch size of 256. The accuracies below are measured on the validation set.
The training curves are stored in [models/model-results/](models/model-results/).

| # | Model | Parameters | Epochs | Learning rate | Train acc. | Val acc. (final) | Val acc. (best) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | MLP | 2.2 M | 10 | 1e-3 | 98.4 % | 96.9 % | 97.1 % |
| 2 | Small CNN | 85 k | 10 | 1e-3 | 97.8 % | 95.7 % | 95.7 % |
| 3 | Extended CNN | 277.7 M | 17 | 1e-3 | 99.7 % | 97.6 % | 97.9 % |
| 4 | **Better CNN** | 3.5 M | 20 | 1e-3 | 99.6 % | **98.5 %** | **98.6 %** |
| 5 | Better CNN (smaller LR) | 3.5 M | 50 | 1e-6 | 94.5 % | 94.3 % | 94.3 % |

1) **MLP** ([mlp.py](models/mlp.py)): 4 linear layers (784 → 1568 → 512 → 256 → 36, 2 hidden layers) with ReLU.
   The image is flattened, so the network does not use the spatial structure of the image.
   It learns fast (93.6 % after the first epoch) and reaches 96.9 % validation accuracy.
   The gap to the training accuracy (98.4 %) shows slight overfitting.
   Result: [mlp.png](models/model-results/mlp.png)

2) **Small CNN** ([smallCnn.py](models/smallCnn.py)): 1 convolutional layer (3 filters, 3×3) with batch norm and one linear layer.
   With only 85 k parameters it is by far the smallest model.
   It reaches 95.7 % validation accuracy, which is the lowest value of all models trained with a learning rate of 1e-3.
   A single conv layer with 3 filters is not enough to learn meaningful features.
   Result: [smallCNN.png](models/model-results/smallCNN.png)

3) **Extended CNN** ([extendedCnn.py](models/extendedCnn.py)): 2 convolutional layers (16 and 32 filters) with batch norm, followed by 5 linear layers (25088 → 10192 → 2048 → 512 → 128 → 36).
   There is no pooling, so the first linear layer alone has about 256 M parameters.
   It reaches 97.6 % validation accuracy (best: 97.9 % in epoch 11) but overfits clearly: the training accuracy rises to 99.7 % while the validation accuracy stays around 97.7 % from epoch 4 on.
   Training was stopped after 17 of the planned 20 epochs.
   Result: [extendedCNN.png](models/model-results/extendedCNN.png)

4) **Better CNN** ([betterCnn.py](models/betterCnn.py)): 3 convolutional layers (16, 32, 64 filters) with batch norm, max pooling after the 2nd and 3rd conv layer (28×28 → 7×7) and 3 linear layers (3136 → 1024 → 256 → 36) with dropout (0.3).
   Pooling keeps the model small (3.5 M parameters) and dropout reduces overfitting.
   It reaches 98.5 % validation accuracy (best: 98.6 %) and is the best model so far.
   Result: [betterCNN.png](models/model-results/betterCNN.png)

5) **Better CNN with a smaller learning rate**: same architecture as model 4, trained for 50 epochs with a learning rate of 1e-6 instead of 1e-3.
   Training and validation accuracy are almost identical (no overfitting), but the model learns very slowly: it starts at 23.8 % and only reaches 94.3 % after 50 epochs.
   The learning rate is too small, and the model has not converged yet.
   Result: [betterCNNsmallerLR.png](models/model-results/betterCNNsmallerLR.png)

## Best Model: Better CNN

The **Better CNN** ([betterCnn.py](models/betterCnn.py)) with a learning rate of 1e-3 performs best, with **98.5 % validation accuracy** after 20 epochs (best: 98.6 % in epochs 14, 17 and 19).

### Architecture

| Layer | Output shape |
| --- | --- |
| Conv 3×3, 16 filters + BatchNorm + ReLU | 16 × 28 × 28 |
| Conv 3×3, 32 filters + BatchNorm + ReLU + MaxPool 2×2 | 32 × 14 × 14 |
| Conv 3×3, 64 filters + BatchNorm + ReLU + MaxPool 2×2 | 64 × 7 × 7 |
| Linear 3136 → 1024 + ReLU + Dropout 0.3 | 1024 |
| Linear 1024 → 256 + ReLU + Dropout 0.3 | 256 |
| Linear 256 → 36 | 36 |

### Why it works better than the other models

* **More convolutional layers**: three conv layers learn more complex features (strokes, curves, corners) than the one or two layers of the other CNNs.
* **Max pooling**: reduces the feature maps from 28×28 to 7×7. The model is 80× smaller than the Extended CNN (3.5 M vs. 277.7 M parameters) and still more accurate.
  Pooling also makes the model less sensitive to small shifts of the character.
* **Dropout**: the gap between training and validation accuracy (99.6 % vs. 98.5 %) is smaller than for the Extended CNN (99.7 % vs. 97.6 %).
* **Learning rate 1e-3**: the model reaches 96.7 % after the first epoch. With 1e-6 (model 5) it needs 50 epochs to reach only 94.3 %.

## Website

A small website ([website/](website/)) to try out the Better CNN: draw a single letter or digit on the canvas with the mouse and click **Predict** to see the recognized character and the model's confidence. **Clear** resets the canvas.

The page ([index.html](website/index.html)) sends the drawing as a PNG to a FastAPI server ([server.py](website/server.py)).
The server applies the same preprocessing as for the training data (crop, scale to 28×28, white on black) and classifies the image with the weights from `model.pt`.
The model does not distinguish between upper and lower case, so a drawn `a` is shown as `A`.

To start it, `model.pt` has to be in the project root (it is not part of the repository):

```bash
pip install fastapi uvicorn torch numpy opencv-python-headless
python website/server.py
```

Then open <http://127.0.0.1:8001>.
