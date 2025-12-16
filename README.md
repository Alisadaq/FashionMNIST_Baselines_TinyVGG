# FashionMNIST baselines: MLP vs TinyVGG

This is a mini research-style project comparing simple MLP baselines (linear and ReLU) against a small CNN (TinyVGG) on the FashionMNIST dataset. The goal is to document reproducible experiments, report accuracy/loss/timing, and reflect on results and limitations.

## Dataset and task
- **Dataset:** FashionMNIST (grayscale 28×28 images)
- **Splits:** 60k train, 10k test
- **Classes:** 10 (T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot)
- **Task:** Multi-class image classification

## Methods
- **Model 0 — Deep linear MLP:** Stacked `nn.Linear` layers (no activations); mathematically collapses to a single linear map.
- **Model 1 — ReLU MLP:** `nn.Linear` + `nn.ReLU` stacks (10 hidden layers as implemented).
- **Model 2 — TinyVGG:** Two convolutional blocks (Conv→ReLU→Conv→ReLU→MaxPool) and a small classifier.
- **Loss:** CrossEntropyLoss on logits
- **Optimizer:** SGD, learning rate 0.01
- **Batch size:** 32
- **Epochs:** 3
- **Devices:** Model 0 on CPU; Models 1 and 2 on GPU

## How to run (notebook)
1. **Install dependencies:**
   ```bash
   pip install torch torchvision matplotlib numpy scikit-learn tqdm
