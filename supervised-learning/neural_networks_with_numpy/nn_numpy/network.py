from collections.abc import Sequence, Callable
import numpy as np
from .optimizers import Optimizer, SGD, SGDM
from .activations import sigmoid, grad_sigmoid, softmax, grad_softmax
from .utils import print_acc
class NeuralNetwork:

    def __init__(
        self, weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        act_fn: Callable[[np.ndarray], np.ndarray],
        grad_act_fn: Callable[[np.ndarray], np.ndarray], 
        loss_fn: Callable[[np.ndarray, np.ndarray], float],
        grad_loss_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        task = 'regression') -> None:
        """
        :param weights: a list/tuple of weight matrices [W_0,W_1,..., W_{n-1}]; shape of W_j: (m_j, n_j). 
        :param biases: a list/tuple of bias vectors [b_0,b_1,...,b_{n-1}]; shape of b_j: (m_j,).
        :param act_fn: activation function on the real line, e.g., the sigmoid function.
        :param grad_act_fn:the derivative of the activation function.
        :param loss_fn: the loss function L(Y_true, Y_pred).
        :param grad_loss_fn: the gradient of L(Y_true, Y_pred) with respect to Y_pred.
        :param task: a string, either 'binary classification', 'multiclass classification' or 'regression' (default).
        """

        tasks =['binary classification', 'multiclass classification', 'regression']
        if task not in tasks:
            raise ValueError("Task must be 'binary classification', 'multiclass classification' or 'regression'.")
        # check first if weights and biases are admissible.
        self.validate_params(weights, biases)
        # set attributes after validation.
        self.weights = weights
        self.biases = biases
        
        self.act_fn = act_fn
        self.grad_act_fn = grad_act_fn
        self.loss_fn = loss_fn
        self.grad_loss_fn = grad_loss_fn
        self.task = task

    @staticmethod
    def validate_params(weights: Sequence[np.ndarray], biases: Sequence[np.ndarray])-> bool:
        """
        :return: True iff weights and biases are admissible to define a neural network; otherwise False.
        """
        for container in (weights, biases):
            if not isinstance(container, (list, tuple)):
                raise TypeError("'Weights' and 'biases' must be lists or tuples.")
            elif not container:
                raise ValueError("'Weights' and 'biases' must be nonempty.")
            elif not all(isinstance(x, np.ndarray) for x in container):
                raise TypeError("Elements of 'weights' and 'biases' are expected to be np.ndarrays.")
        if len(weights) != len(biases):
            raise ValueError("Lengths of 'weights' and 'biases' must match.")
        elif not all(weight.ndim == 2 for weight in weights):
                raise ValueError("Each weight matrix must be two-dimensional.")
        elif not all(bias.ndim == 1 for bias in biases):
                raise ValueError("Biases must be one-dimensional.")
        elif not all(weights[j].shape[0]==biases[j].shape[0] for j in range(0, len(weights))):
            raise ValueError("Row count of weight matrix and length of bias must be identical.")
        elif len(weights)>1 and not all(weights[j].shape[0]==weights[j+1].shape[1] for j in range(0,len(weights)-1)):
            raise ValueError("Mismatch: Adjacent matrices must align.") 
        return True    

    def validate_input(self, X: np.ndarray) -> None:        
        """..."""
        if not isinstance(X, np.ndarray) or X.ndim !=2:
            raise TypeError("Input X is expected to be a 2D np.ndarray.")
        if X.shape[1] !=self.weights[0].shape[1]:
            raise ValueError("Feature dimension of X does not match network input dimension.")

    @property
    def parameter(self) -> tuple[Sequence[np.ndarray], Sequence[np.ndarray]]:
        return self.weights, self.biases

    @parameter.setter
    def parameter(self, params: tuple[Sequence[np.ndarray], Sequence[np.ndarray]]) -> None:
        weights, biases = params
        self.validate_params(weights, biases)
        
        self.weights = weights
        self.biases = biases

#   
    def forward(self, X: np.ndarray)-> np.ndarray:
        """
        :param X: a (N,d)-array; N is the batch size, d the dimension of the feature space.
        :return: a (N, m)-array Y, which is the result from propagating X through the neural network. Here, m is the row count of
        the last weight matrix (i.e., the size of the last layer).
        """
        self.validate_input(X)
        activations = X
        weights, biases = self.parameter
        n = len(weights)
        
        for j in range(0, n-1):
            z = activations @ weights[j].T  + biases[j]
            activations = self.act_fn(z)

        z_out = activations @ weights[n-1].T  + biases[n-1]
        if self.task == 'binary classification':
            return sigmoid(z_out)
        elif self.task == 'multiclass classification':
            return softmax(z_out)
        return z_out

    def backward(self, X: np.ndarray, Y_true: np.ndarray)-> tuple[list[np.ndarray],list[np.ndarray]]:
        """
        :param X: (N,d) feature matrix.
        :param Y: (N,1) target vector.
        :return: the gradient of the loss function w.r.t. the weights and biases using backpropagation. More precisely, a tuple
        (grad_W, grad_b), where grad_W = [grad_[W_0], ..., grad_[W_{n-1}]] and grad_[W_j] is the gradient of
        self.loss(Y_true, Y_pred) w.r.t. W_j (and therefore has the same shape as W_j). Similarly,
        grad_b = [grad_[b_0], ..., grad_[b_{n-1}]] are the gradients w.r.t. the biases.
        """
        # check first if X is a valid input for the neural network
        self.validate_input(X)
        weights, biases = self.parameter
        # We first propagate X forward through the neural network to determine the 
        # outputs Z = [Z_0,Z_1,..., Z_{n}], activations A = [Z_0,A_1,..., A_{n}]   
        Z, A, A_j = [X], [X], X
        n = len(weights)
        
        for j in range(0, n-1):
            Z_j = (A_j @ weights[j].T  + biases[j])
            Z.append(Z_j)
            A_j = self.act_fn(Z_j)
            A.append(A_j)
            
        Z_j = (A_j @ weights[n-1].T  + biases[n-1])
        Z.append(Z_j)
        if self.task == 'binary classification':
            A_j = sigmoid(Z_j)
            A.append(A_j)
        elif self.task == 'multiclass classification':
            A_j = softmax(Z_j)
            A.append(A_j)
        else:
            A.append(Z_j)
        # prediction made by neural network is A_{n}       
        Y_pred = A[-1]
        # gradient of loss function w.r.t. Y_pred, derivative of activation function.
        grad_loss_fn = self.grad_loss_fn(Y_true,Y_pred)
        grad_act_fn = self.grad_act_fn
        # use backpropagation to determine the gradients w.r.t. the weights and biases.
        if self.task == 'binary classification':
            delta = grad_loss_fn * grad_sigmoid(Z[-1])
        elif self.task == 'multiclass classification':
            delta = np.einsum('ki, kji -> kj', grad_loss_fn, grad_softmax(Z[-1]))
        else:
        # we don't have an activation in the output layer in regression problems
            delta = grad_loss_fn        
        deltas = [delta]
        for j in range(1, n):
            delta = (deltas[-1] @ weights[-j])* grad_act_fn(Z[-j-1])
            deltas.append(delta)
       
        grad_W = [np.sum(deltas[-(j + 1)][:, :, None] * A[j][:, None, :], axis = 0) for j in range(len(weights))]
                  
        grad_b = [np.sum(deltas[-(j + 1)], axis = 0) for j in range(len(weights))]

        return grad_W, grad_b

    
    def train(self, 
              X: np.ndarray,
              Y: np.ndarray,
              epochs: int = 2000,
              lr: float = 0.1,
              batch_size: int | None = None, 
              optimizer: Optimizer | None = None,
              log_every: int = 100, seed: int | None = None) -> tuple[list[int], list[np.float64]]:
        """
        :param X: (N,d) feature matrix.
        :param Y: (N,1) target vector.
        :param epochs: number of iterations of the parameter model optimization.
        :param optimizer: the chosen optimizer for model optimization.
        :param log_every: number of epochs between log entries.
        :param seed: random seed for reproducibility.
        :return: list of epochs and losses after every log_every epoch.
        """
        self.validate_input(X)

        rng = np.random.default_rng(seed)
        
        if optimizer is None:
            optimizer = SGD(lr)
        else:
            optimizer.lr = lr
            
        n_samples = X.shape[0]
        eff_batch_size = n_samples if batch_size is None else batch_size
        epochs_log = []
        losses_log = []
        for epoch in range(epochs): 
            shuffled_indices = rng.permutation(n_samples)
            X_shuffled = X[shuffled_indices]
            Y_shuffled = Y[shuffled_indices]
            for batch_start in range(0, n_samples, eff_batch_size):
                X_batch = X_shuffled[batch_start: batch_start + eff_batch_size]
                Y_batch = Y_shuffled[batch_start: batch_start + eff_batch_size]
                weights, biases = self.parameter
                grad_W, grad_b = self.backward(X_batch,Y_batch)
                optimizer.step(weights, biases, grad_W, grad_b)
            
            if log_every > 0 and (epoch % log_every == 0 or epoch == epochs-1):
                epochs_log.append(epoch)
                Y_pred = self.forward(X)
                loss = self.loss_fn(Y,Y_pred)
                losses_log.append(loss)
                
                print(f"Epoch {epoch}: Loss = {loss:.4f}")
        
        print("Training completed!")
        return epochs_log, losses_log
 
    
    def evaluate(self, X: np.ndarray,Y: np.ndarray)-> np.float64:
        """
        :param X: (N,d)-array of N d-dimensional feature vectors.
        :param Y: (N,m)-array of N m-dimensional target vectors.
        :return: the loss L(Y,Y_pred).
        """
        Y_pred = self.forward(X)
        loss = self.loss_fn(Y,Y_pred)
        print(f"Loss: {loss:.4f}")
        
        if self.task == 'binary classification':
            labels_pred = np.zeros_like(Y)
            labels_pred[Y_pred[:,0] > 0.5] = 1
            print_acc(Y, labels_pred)      		
        return loss

    def copy(self) -> "NeuralNetwork":
        """
        Returns a copy of the neural network.
        """
        weights_copied = [np.copy(weight) for weight in self.weights]
        biases_copied = [np.copy(bias) for bias in self.biases]

        return NeuralNetwork(weights_copied,
                             biases_copied,
                             self.act_fn,
                             self.grad_act_fn,
                             self.loss_fn,
                             self.grad_loss_fn,
                             self.task)    



def generate_params(layer_dims: list[int], seed: int | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    :param layer_dims: the list of layer dimensions, including input and output dimensions.
    :param seed: random seed for reproducibility.
    :return: a tuple (weights, biases), where weights and biases are lists of weight matrices and bias vectors, respectively.
    These are sampled from a uniform distribution using He-Initialization.
    """
    if len(layer_dims) < 2:
        raise ValueError("Length of layer dimensions have to be at least two.")
    if not all(layer_dim > 0 for layer_dim in layer_dims):
        raise ValueError("Layer dimensions must be positive.")
    n = len(layer_dims)
    weights = []
    biases = []
    rng = np.random.default_rng(seed)
    for j in range(0, n-1):
        in_features = layer_dims[j]
        out_features = layer_dims[j+1]
        bandwidth = np.sqrt(2.0 / in_features)
        weight = rng.uniform(-bandwidth, bandwidth, size = (out_features, in_features))
        bias = rng.uniform(-bandwidth, bandwidth, size = out_features)
        weights.append(weight)
        biases.append(bias)
    
    return weights, biases 
