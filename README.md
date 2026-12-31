# CIFAR-10 Image Classification with a CNN

A practice project: a small convolutional neural network, built with TensorFlow/Keras, that classifies 32×32 color images into 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

## Model

- Augmentation: random horizontal flip and random translation (10%)
- 3 blocks of Conv2D (32, 64, 128 filters) + max pooling
- Dense layer (128, ReLU), dropout (0.2), softmax output
- 356,810 parameters

## Training

- Optimizer: Adam
- Loss: sparse categorical cross-entropy
- Batch size: 64, up to 25 epochs, 10% validation split
- Early stopping on validation loss (patience 3, best weights restored)

## Results

| Metric | Value |
|---|---|
| Test accuracy | 78.5% |
| Test loss | 0.636 |

Best classes by F1: automobile (0.91) and ship (0.88). Weakest: cat (0.61).

## How to run

```bash
pip install tensorflow numpy matplotlib scikit-learn jupyter
jupyter notebook cnn_cifar10.ipynb
```

The CIFAR-10 dataset downloads automatically on the first run. The notebook hides the GPU and runs on the CPU; remove the `tf.config.set_visible_devices([], "GPU")` line to use a GPU. Results may vary slightly between runs.

The trained model is saved as `cifar10_augmented.keras`.