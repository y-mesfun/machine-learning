# Machine Learning (from scratch)

A collection of custom machine learning implementations from scratch, based on NumPy,
including a modular neural network library, K-Means and Gaussian mixture models with applications on financial market regime detection.

## Project Structure

```text
.
├── supervised-learning/
│   └── neural_networks_with_numpy/
│       ├── nn_numpy/        # Modular implementation (activations, losses, network, optimizers, etc.)
│       ├── outputs/         # Saved plots (decision boundaries, confusion matrices, regression fits)
│       └── examples.py      # Demos on classification & regression
├── unsupervised-learning/
│   ├── gmm/   
│   │   ├── plots/                          # Plots on model prediction and investment strategies
│   │   ├── gmm.py                          # Implementation of GaussianMixtureModel class (GMM)
│   │   └── market_regime_detection.ipynb   # Application of GMM to market regime detection
│   └── k_means/
│       ├── outputs/                        # Saved visualizations (clustering, image segmentation) 
│       ├── k_means.py                      # Implementation of K-means algorithm
│       └── k_means_demo.py                 # Demos on clustering & image segmentation
├── .gitignore
├── README.md
└── requirements.txt

```

## Key Highlights & Empirical Results

### 1. Gaussian Mixture Models & Market Regime Detection (`gmm`)
* **Mathematical Core:** Custom Expectation-Maximization (EM) solver.
* **Financial Application:** Market regime detection (bull/bear market, crisis) based on the market prices of `SPY` and `TLT` of the past 20 years fetched from `yfinance` package. (training up to 2019, validation from 2019 onward). A simple regime-based allocation is contrasted with Buy & Hold (see notebook for methodology, assumptions, and limitations).
<table>
    <tr>
        <td><img src="./unsupervised-learning/gmm/plots/relative_returns.png" width="100%" /></td>
        <td><img src="./unsupervised-learning/gmm/plots/investment_strategies.png" width="100%" /></td>
    </tr>
</table> 

### 2. K-Means algorithm for Clustering and Image Segmentation (`k_means`)
* **Mathematical Core:** Vectorized implementation of the K-Means algorithm (see `k_means.py`).
* **Applications:**
  * **1. Clustering:** Given a partition $C=\lbrace C_1,\dots, C_k \rbrace$ with centroids $c_1,\dots, c_k$, model selection uses a custom separation-compactness objective:

    $$\mathcal{L}(X,C) := \min_{1\leq i < j \leq k} \|c_i - c_j\|^2 + \sum_{j=1}^k \frac{1}{|C_j|}\sum_{x\in C_j}\|x-c_j\|^2$$

    Illustrated on `make_blobs` ($k_{\mathrm{true}}=4$) across different random seeds.

    <img src="./unsupervised-learning/k_means/outputs/k_means_blobs.png" width="100%" />

  * **2. Image Segmentation:** (`astronaut` dataset from `scikit-image`) Pixels in $\lbrace 0,\dots, 255\rbrace^3$ are clustered for increasing values of $k$ using the $k$-means algorithm:

    <img src="./unsupervised-learning/k_means/outputs/img_segment_astronaut.png" width="100%" />

### 3. Modular Neural Network Engine (`nn_numpy`)
* **Mathematical Core:** Vectorized forward and backward propagation derived via matrix calculus, supporting custom activations, loss objectives, and gradient-based optimizers.
* **Engineering Design:** Decoupled architecture separating layers, losses, optimizers, and diagnostics for clean extensibility.
* **Benchmarks:**
  * **Binary classification:** `make_circles`, `factor`=0.8: **97.2%** test accuracy (pre-training accuracy: 47.6%); `make_moons`: test accuracy **97.3%**.
    <table>
        <tr>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/bcl_circles.png" width="100%" /></td>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/bcl_moons.png" width="100%" /></td>
        </tr>
    </table>    

  * **Multi-class classification:** (`load_digits`) **96.2%** test accuracy across 10 digit classes (pre-training accuracy: 8.22%).
    <table>
        <tr>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/cmatrix_digits_pretrain.png" width="100%" /></td>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/cmatrix_digits_posttrain.png" width="100%" /></td>
        </tr>
        <tr>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/mcl_pretrain.png" width="100%" /></td>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/mcl_posttrain.png" width="100%" /></td>
        </tr>
    </table>  

  * **Regression:** 1D nonlinear curve fitting and `fetch_california_housing` (8 features): Test MAE improved from 0.8751 to 0.3334 (Train MAE: 0.2793) in unnormalized target units (~$33.3$k per $100k unit; training loss curve below is logged on normalized data).
    <table>
        <tr>
            <th align="center">1D Curve Fitting</th>
            <th align="center">California Housing Loss</th>
        </tr>
        <tr>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/reg_fit_curve.png" width="100%" /></td>
            <td><img src="./supervised-learning/neural_networks_with_numpy/outputs/loss_california_fetch.png" width="100%" /></td>
        </tr>
    </table>


## Setup & Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip numpy matplotlib scikit-learn scikit-image yfinance
```
## Usage

```bash
# Neural network demos (NumPy)
python supervised-learning/neural_networks_with_numpy/examples.py

# K-Means demos
python unsupervised-learning/k_means/k_means_demo.py
```