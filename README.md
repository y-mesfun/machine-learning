# Machine Learning (from scratch)

A collection of custom machine learning implementations from scratch, based on Numpy,
including a modular neural network library and Gaussian mixture models with applications on market regime detection.

## Project Structure

```text
.
├── supervised-learning/
│   └── neural_networks_with_numpy/
│       ├── nn_numpy/        # Modular implementation (activations, losses, network, optimizers, utils, visualizers)
│       ├── outputs/         # Saved plots (decision boundaries, confusion matrices, regression fits)
│       └── examples.py      # Demos on classification & regression (e.g., make_circles, load_digits, fetch_california_housing)
├── unsupervised-learning/
│   ├── gmm/   
│   │   ├── plots/                          # Plots on model prediction and investment strategies
│   │   ├── gmm.py                          # Implementation of GaussianMixtureModel class
│   │   └── market_regime_detection.ipynb   # Application of Gaussian mixture models to market regime detection
│   └── k_means/
│       ├── outputs/                        # saved visualizations (clustering, image segmentation) 
│       ├── k_means.py                      # Implementation of K-means algorithm
│       └── k_means_demo.py                 # Demos on clustering & image segmentation
├── .gitignore
├── README.md
└── requirements.txt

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