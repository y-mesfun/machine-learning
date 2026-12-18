"""Implementation of useful loss functions L(Y_true, Y_pred) and their gradients w.r.t. Y_pred for regression and classification problems. Here, Y_true, Y_pred are (N,m)-arrays, N denoting the batch size, m the dimension of the target variable.
"""

import numpy as np

def bce_loss(Y_true: np.ndarray, Y_pred: np.ndarray, eps: float = 1e-15) -> np.float64:
    """Binary cross-entropy loss for Y_true taking values in [0,1]; eps introduced for numerical stability."""
    return -np.mean(Y_true * np.log(Y_pred + eps) + (1 - Y_true) * np.log(1 - Y_pred + eps))

def grad_bce_loss(Y_true: np.ndarray, Y_pred: np.ndarray, eps: float = 1e-15)-> np.ndarray:
    """Gradient of binary cross-entropy loss, shape: (N,m)."""
    Y_pred_clipped = np.clip(Y_pred, eps, 1-eps)
    return 1/len(Y_true)*(Y_pred_clipped-Y_true)/(Y_pred_clipped*(1.0-Y_pred_clipped))

def mce_loss(Y_true: np.ndarray, Y_pred: np.ndarray, eps: float = 1e-15) -> np.float64:
    """Multiclass cross-entropy loss for Y_true taking values in [0,1]^m; eps introduced for numerical stability."""
    Y_pred_clipped = np.clip(Y_pred, eps, 1-eps)
    return -np.mean(np.sum(Y_true * np.log(Y_pred_clipped), axis =1))

def grad_mce_loss(Y_true: np.ndarray, Y_pred: np.ndarray, eps: float = 1e-15)-> np.ndarray:
    """Gradient of multiclass cross-entropy loss, shape: (N,m)."""        
    Y_pred_clipped = np.clip(Y_pred, eps, 1-eps)
    return - 1/len(Y_true)*(Y_true/Y_pred_clipped)

def mse_loss(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.float64:
    """Mean squared error (MSE)."""
    return 0.5*np.mean((Y_true-Y_pred)**2)

def grad_mse_loss(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    """Gradient of mean squared error, shape: (N,m)."""
    return (1/len(Y_true))*(Y_pred-Y_true)


def mae_loss(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.float64:
    """Mean absolute error (MAE)."""
    return np.mean(np.abs(Y_true-Y_pred))

def grad_mae_loss(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    """Gradient of mean absolute error, shape: (N,m)."""
    return (1/len(Y_true))*np.sign(Y_pred-Y_true)
