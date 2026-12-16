"""Activation functions and their derivatives for layer pre-activations X of shape (N, d), where N is the batch size and d the dimension of the output features."""

import numpy as np

def sigmoid(X: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid function (shape preserved)."""
    return 1 / (1 + np.exp(-np.clip(X, -500, 500)))

def grad_sigmoid(X: np.ndarray) -> np.ndarray:
    """Derivative of sigmoid function (shape preserved)."""
    s = sigmoid(X)
    return s*(1.0 - s)

def relu(X: np.ndarray) -> np.ndarray:
    """ReLU function."""
    return np.maximum(0.0,X)

def grad_relu(X: np.ndarray) -> np.ndarray:
    """Derivative of the ReLU function (shape preserved)."""
    return (X > 0).astype(float) 
    
def clipped_relu(X: np.ndarray) -> np.ndarray:
    """ReLU function clipped at 1."""
    return np.minimum(np.maximum(0.0,X),1.0)

def grad_clipped_relu(X: np.ndarray) -> np.ndarray:
    """Derivative of the clipped ReLu function (shape preserved)."""
    return ((X > 0) & (X < 1)).astype(float) 
    
    
def tanh(X: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent function (shape preserved)."""
    return np.tanh(X)


def grad_tanh(X: np.ndarray) -> np.ndarray:
    """Derivative of the hyperbolic tangent function (shape preserved)."""
    return 1.0 - np.tanh(X) ** 2

def softmax(X: np.ndarray) -> np.ndarray:
    """ Implementation of the softmax function using the log-sum-exp trick (shape preserved)."""
    X_max = np.max(X, axis = -1)[:, None]
    X_shifted = X-X_max
    denom = np.sum(np.exp(X_shifted), axis =-1, keepdims = True)
    logits = X_shifted-np.log(denom)

    return np.exp(logits)

def grad_softmax(X: np.ndarray) -> np.ndarray:
    """Jacobian of the softmax function, shape: (N,d,d).""" 
    S=softmax(X)
    outer_prod = np.einsum('ki, kj-> kij', S, S)
    diag_S = np.einsum('ki,ij->kij', S, np.eye(X.shape[-1]))
    return diag_S-outer_prod