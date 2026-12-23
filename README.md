# Machine Learning (from scratch)

A collection of custom machine learning implementations from scratch, including a modular neural network library built with NumPy and unsupervised clustering examples.

## Project Structure

```text
.
├── supervised-learning/
│   └── neural_networks_with_numpy/
│       ├── nn_numpy/        # Modular implementation (activations, losses, network, optimizers, utils, visualizers)
│       ├── examples.py      # Demos on classification & regression (e.g., make_circles, load_digits, fetch_california_housing)
│       └── outputs/         # Saved plots (decision boundaries, confusion matrices, regression fits)
└── unsupervised-learning/
    └── k_means/
        ├── k_means.py       # K-Means implementation
        ├── k_means_demo.py  # Clustering and image segmentation demos
        └── outputs/         # Saved visualizations

```

## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip numpy matplotlib scikit-learn scikit-image
```
## Usage

```bash
# Neural network demos (NumPy)
python supervised-learning/neural_networks_with_numpy/examples.py

# K-Means demos
python unsupervised-learning/k_means/k_means_demo.py
```