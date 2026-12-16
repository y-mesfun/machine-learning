"""Implementation of optimizers for neural network training."""

import numpy as np
from abc import ABC, abstractmethod

class Optimizer(ABC):
    """Abstract base class for optimizers."""
    def __init__(self, lr = 0.1):
        if lr <= 0.0:
            raise ValueError("Learning rate must be positive.")
        self.lr = lr

    @abstractmethod
    def step(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        grad_W: list[np.ndarray],
        grad_b: list[np.ndarray]) -> None:
        """Updates weights and biases in place."""
        pass
    
class SGD(Optimizer):
    """(Stochastic) gradient descent, which updates parameters by the rule parameter -> parameter -learning_rate*gradient."""
    def step(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        grad_W: list[np.ndarray],
        grad_b: list[np.ndarray]) -> None:
        lr = self.lr

        for j in range(0, len(weights)):
            weights[j] -= lr*grad_W[j] 
            biases[j] -= lr*grad_b[j] 


class SGDM(Optimizer):
    """Stochastic gradient descent with momentum.""" 
    def __init__(self, lr = 0.1, beta = 0.1):
        if not (0<=beta<1):
            raise ValueError("Momentum parameter must be a number in [0,1).")
        super().__init__(lr)
        self.beta = beta
        self.v_W: list[np.ndarray] | None = None
        self.v_b: list[np.ndarray] | None = None

    def step(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        grad_W: list[np.ndarray],
        grad_b: list[np.ndarray]) -> None:
        
        lr = self.lr
        beta = self.beta
  # compute momenta      
        if self.v_W is None:
            self.v_W = [grad_W[j] for j in range(0, len(weights))]
            self.v_b = [grad_b[j] for j in range(0, len(biases))]
            
        else:
            self.v_W =  [beta*self.v_W[j]+grad_W[j] for j in range(0, len(weights))]
            self.v_b =  [beta*self.v_b[j]+grad_b[j] for j in range(0, len(biases))]
            
        for j in range(0, len(weights)):
            weights[j] -= lr*self.v_W[j] 
        for j in range(0, len(biases)):
            biases[j] -= lr*self.v_b[j] 