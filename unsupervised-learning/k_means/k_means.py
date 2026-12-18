import numpy as np
from collections.abc import Callable

def nearest_cluster_idx(X: np.ndarray, cluster_means: np.ndarray) -> np.ndarray:
    """
    :param X: collection of N points x_0,..., x_{N-1} of dimension d, shape: (N,d).
    :param cluster_means: collection of k cluster points c_0,...,c_{k-1} of dimension d, shape: (k,d).
    :returns: a 1D array Y of shape (N,) with values in {0,1,...,k-1}; Y[i]=j means that among all cluster points
    the cluster point c_j is closest to  x_i with respect to the Euclidean metric.
    """
    X = X[:,:, None]
    C = cluster_means.T[None, :,:]
    squared_distances =np.sum((X-C)**2, axis = 1)
    return np.argmin(squared_distances, axis =1)


def k_means(X: np.ndarray, 
            k: int, 
            eps: float = 1e-2, 
            max_iter: int = 100,
            random_state: int =42) -> tuple[list[np.ndarray], np.ndarray]:
    """
    :param X: collection of N points x_0,..., x_{N-1} of dimension d, shape: (N,d).
    :param k: number of clusters.
    :param eps: the algorithm stops if if the mean distance between current and previous centroids is less or eqal to eps.
    :param max_iter: the algorithm does at most max_iter iterations.
    :param random_state: determines the random seed.
    :returns: a tuple (indices, centroids); X[indices[j]] are the points in the jth cluster and centroids[j] is 
    : the centroid of the jth cluster.
    """
    np.random.seed(random_state)
    if len(X) < k:
        raise ValueError("Sample size must be larger or equal to the number of clusters.")

    # initialization
    N = len(X)
    shuffled_indices = np.random.permutation(N)
    centroids = X[shuffled_indices[:k]]
    n_iter = 0
    diff = 1+eps
    while diff > eps and n_iter < max_iter:
        labels = nearest_cluster_idx(X,centroids)
        counts = np.bincount(labels, minlength = k)
        d = X.shape[1]
        feature_sums = np.bincount(labels, weights = X[:, 0], minlength = k)[:, None]
        for j in range(1,d):
            feature_sum_j =  np.bincount(labels, weights = X[:, j], minlength = k)
            feature_sums = np.column_stack((feature_sums, feature_sum_j))
        active_mask = counts > 0    
        next_centroids = (1/counts[active_mask, None])*feature_sums[active_mask]
        prev_centroids = centroids[active_mask]
        diff = np.mean(np.sqrt(np.sum((next_centroids - prev_centroids)**2, axis = 1)))
        centroids[active_mask] = next_centroids
        n_iter += 1
    #cluster_map = {f"Cluster {j}": (labels == j, centroids[j]) for j in range(0,k)}        
    #return cluster_map
    indices = [labels == j for j in range(0,k)]    
    return indices, centroids


def loss_fn(X, lst_of_indices, centroids) -> float:
    """
    Defines a loss for given clustering.
    """
    k = len(centroids)
    C_1 = centroids[:,:, None]
    C_2 = centroids.T[None, :,:]
    sq_distances =np.sum((C_1-C_2)**2, axis = 1)
    pos_sq = sq_distances > 0
    if pos_sq.size == 0:
        return np.inf
        
    loss_centroids = 1.0/np.min(sq_distances[pos_sq])
    loss_points = 0
    for indices, centroid in zip(lst_of_indices, centroids):
        loss_points += np.mean(np.sum((X[indices] - centroid)**2, axis = 1), axis = 0)
    
    return loss_centroids + loss_points

