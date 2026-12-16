import numpy as np

def train_test_split(X: np.ndarray,
                     Y: np.ndarray,
                     split_factor: 
                     float = 0.75, 
                     shuffle = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    :param X: features, shape: (N,d) 
    :param Y: targets, shape: (N,m)
    :param split_factor: a real number in (0,1) (default value is 0.75). Sample size N is split in N_train, N_test,
     where N_train = split_factor*N and N_test = N-N_train.
    :param shuffle: shuffles the data (X,Y) if set shuffle = True.
    :returns: training and test set X_train, Y_train, X_test, Y_train according to the splitting defined by
    splitting factor.
    """
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same number of data.")
    if split_factor <= 0 or split_factor >=1:
        raise ValueError("Split factor must be in (0,1).")
    N = len(X)
    n = int(split_factor*N)
    if shuffle == True:
        shuffled_indices = np.random.permutation(N)
        X_shuffled = X[shuffled_indices]
        Y_shuffled = Y[shuffled_indices]
    else: 
        X_shuffled = np.copy(X)
        Y_shuffled = np.copy(Y)
    
    X_train, Y_train = X_shuffled[:n], Y_shuffled[:n]
    X_test, Y_test = X_shuffled[n:], Y_shuffled[n:]
    
    return X_train, Y_train, X_test, Y_test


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
