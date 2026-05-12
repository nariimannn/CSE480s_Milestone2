# Milestone 2: End-to-End Supervised Machine Vision Pipeline

**CSE480: Machine Vision — Ain Shams University, Spring 2026**

## Project Structure

```
milestone2/
├── minicv/                  # Milestone 1 library (recreated)
│   ├── __init__.py
│   ├── utils.py
│   ├── io.py
│   ├── core.py
│   ├── filters.py
│   ├── transforms.py
│   ├── features.py
│   └── drawing.py
├── milestone2/              # Milestone 2 modules
│   ├── dataset.py           # CIFAR-10 download, split, distribution
│   ├── preprocessing.py     # Resize + normalize
│   ├── augmentation.py      # 7 augmentation transforms
│   ├── feature_extraction.py # Feature extraction + MRMR
│   ├── models.py            # KNN, Softmax, CNN (from scratch)
│   ├── optimizers.py        # SGD, Adam, LR schedules
│   ├── training.py          # Training loops + checkpointing
│   ├── evaluation.py        # Metrics from scratch
│   └── paper_model.py       # ResNet-18 (PyTorch)
├── notebooks/
│   └── milestone2_demo.ipynb # Master notebook (run this)
├── data/                    # Downloaded dataset
├── outputs/
│   ├── checkpoints/         # Model checkpoints
│   ├── logs/                # Training logs (CSV)
│   └── figures/             # Plots and visualizations
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

Open `notebooks/milestone2_demo.ipynb` in Jupyter and run all cells.

## Models Implemented

| Model | From Scratch | Framework |
|-------|-------------|-----------|
| KNN | Yes | NumPy |
| Softmax Regression | Yes | NumPy |
| CNN (Conv2D, ReLU, MaxPool, FC) | Yes | NumPy |
| ResNet-18 | No | PyTorch |

## Key Features

- **Image processing**: Entirely via custom `minicv` (no OpenCV)
- **Augmentation**: 7 transforms applied only to training set
- **Features**: Color histogram, Hu moments, HOG, LBP (4 families)
- **MRMR**: Feature selection with fallback greedy implementation
- **Optimizers**: SGD with momentum, Adam, step/cosine/plateau LR schedules
- **Safety**: Early stopping, gradient clipping, L2 regularization, mini-batch shuffling
- **Logging**: Full reproducible logs + resumable checkpoints
- **Evaluation**: Accuracy, confusion matrix, precision/recall/F1, macro/weighted F1
