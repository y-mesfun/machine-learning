import numpy as np

def train_test_split(X: np.ndarray,
                     Y: np.ndarray,
                     split_factor: 
                     float = 0.75, 
                     shuffle = True,
                     seed: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    :param X: features, shape: (N,d) 
    :param Y: targets, shape: (N,m)
    :param split_factor: a real number in (0,1) (default value is 0.75). Sample size N is split in N_train, N_test,
     where N_train = split_factor*N and N_test = N-N_train.
    :param shuffle: shuffles the data (X,Y) if set shuffle = True.
    :param seed: random seed for reproducibility.
    :returns: training and test set X_train, Y_train, X_test, Y_test according to the splitting defined by
    splitting factor.
    """
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same number of data.")
    if split_factor <= 0 or split_factor >=1:
        raise ValueError("Split factor must be in (0,1).")
    N = len(X)
    n = int(split_factor*N)
    if shuffle:
        rng = np.random.default_rng(seed)
        shuffled_indices = rng.permutation(N)
        X_shuffled = X[shuffled_indices]
        Y_shuffled = Y[shuffled_indices]
    else: 
        X_shuffled = np.copy(X)
        Y_shuffled = np.copy(Y)
    
    X_train, Y_train = X_shuffled[:n], Y_shuffled[:n]
    X_test, Y_test = X_shuffled[n:], Y_shuffled[n:]
    
    return X_train, Y_train, X_test, Y_test

class Normalizer:
    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean = mean
        self.std = std
        
    def fit(self, data: np.ndarray) -> "Normalizer":
        """
        Computes mean and standard deviation of features along axis = 0 and saves them in the corresponding attributes.
        :param self: the Normalizer.
        :param data: batch (of size N) of features of dimension d, shape: (N,d).
        :returns self.
        """
        self.mean = np.mean(data, axis=0, keepdims = True)
        self.std = np.sqrt(np.mean((data - self.mean) ** 2, axis =0, keepdims = True))+1e-12
        return self
        
    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer must be fitted via fit() before calling transform().")
        return (1/self.std)*(data - self.mean)

    def inverse_transform(self, norm_data: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer must be fitted via fit() before calling inverse_transform().")
        return self.std*norm_data + self.mean


def one_hot_encoding(num_classes: int, Y: np.ndarray) -> np.ndarray:
    """
    :param num_classes: number of class labels.
    :param Y: target vector of shape (N,) taking values in {0,1,..., num_classes-1}.
    :returns: one-hot-encoding of Y, shape: (N, numm_classes).
    """
    batch_size = Y.shape[0]
    Z = np.zeros((batch_size, num_classes), dtype = np.float64)
    I = np.arange(batch_size)
    Z[I, Y] = 1
    return Z


def generate_confusion_matrix(classes: np.ndarray, labels_true: np.ndarray, labels_pred: np.ndarray) -> np.ndarray:
    """
    :param classes: list of class labels (with values in C={0,1,2,..., K-1}); shape: (K,).
    :param labels_true: array of true class labels, shape: (N,).
    :param labels_pred: array of predicted class lavels, shape: (N,).
    :returns: confusion matrix M with labels_true and labels_pred denoting rows and columns, respectively; shape: (K,K). 
    """
    N = len(labels_true)
    
    M_true = (labels_true[:, None, None] == classes[None, :, None])
    M_pred = (labels_pred[:, None, None] == classes[None, None, :])
    M = np.sum(M_true & M_pred, axis =0, dtype = int)
    return M

def print_acc(labels_true: np.ndarray, labels_pred: np.ndarray):
    """Calculates and prints the accuracy of the prediction."""
    N = len(labels_true)
    if len(labels_pred) != N:
        raise ValueError("Number of true and predicted labels have to match.")
    
    accuracy = (np.sum((labels_pred == labels_true).astype(float))/N)*100
    print(f"accuracy: {accuracy: 0.3f} %.")
