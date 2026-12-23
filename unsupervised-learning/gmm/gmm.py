import numpy as np


def gmm(X: np.ndarray, 
        k: int, 
        max_iter: int = 100, 
        eps: float = 1e-2, 
        reg_covar: float = 1e-6,
        random_state: int = 42) -> tuple[np.ndarray,np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Fit a Gaussian Mixture Model using the EM algorithm.
    :param X: batch of d-dimensional feature vectors; shape: (N,d).
    :param k: number of modes/clusters.
    :param max_iter: Maximum number of EM iterations.
    :param eps: Convergence threshold for the log-likelihood change.
    :param reg_covar: Non-negative regularization added to the diagonal of covariance matrices.
    :param random_state: Seed for the random number generator.
    :returns: Tuple containing mixture weights coeffs (k,), means (k, d), covariance_matrices (k, d, d), Cholesky factors
    L_cholesky (k, d, d), log_dets (k,), and the final log_likelihood (float).
    """
    # 1. Define constants and initialize coefficients, means, covariance matrices. 
    N, d = X.shape
    log_2pi_d = d * np.log(2.0 * np.pi)
    prev_log_likelihood = -np.inf
    itr = 0

    coeffs = (1.0/k)* np.ones(k)
    rng = np.random.default_rng(random_state)
    means = rng.choice(X, size=k, replace=False, axis=0)
    cov_matrices = np.broadcast_to(np.eye(d), (k, d, d))
    L_cholesky = cov_matrices
    
    idx = np.arange(d)
    log_dets = np.zeros(k)

    # 2. compute log probability densities and log likelihood using the log-sum-exp trick.
    diffs = X[:, None, :] - means[None, :,:]     
    while itr < max_iter:
        # circumvent calculating the inverse of the covariance matrices using the Cholesky decomposition.
        Y = np.linalg.solve(L_cholesky, diffs.transpose(1, 2, 0))
        logits = np.sum(Y ** 2, axis=1).T

        log_densities = - 0.5 * (log_2pi_d + log_dets + logits)
        log_weighted_densities = np.log(coeffs) + log_densities

        m = np.max(log_weighted_densities, axis=1, keepdims=True)
        log_mixed_densities = m + np.log(np.sum(np.exp(log_weighted_densities-m), axis=1, keepdims=True))
        log_likelihood = np.sum(log_mixed_densities)
        if np.abs(log_likelihood - prev_log_likelihood) <= eps:
            break
            
        # 3. Update the means covariance matrices and coefficients.
        log_resp = log_weighted_densities - log_mixed_densities
        prev_log_likelihood = log_likelihood

        # calculate responsibilities.
        resp = np.exp(log_resp)
        sum_resp = np.sum(resp, axis=0)
    
        means = resp.T @ X / sum_resp[:,None]
      
        diffs = X[:, None, :] - means[None, :,:]
        cov_matrices = 1/(sum_resp[:, None, None]) * np.einsum('ln ,lni, lnj -> nij', resp, diffs, diffs)
        # regularize to exclude singular matrices.
        cov_matrices[:, idx, idx] += reg_covar
        
        coeffs = sum_resp / N

        #update Cholesky matrices and log determinants.
        L_cholesky = np.linalg.cholesky(cov_matrices)
        log_dets = 2.0 * np.sum(np.log(np.diagonal(L_cholesky, axis1=1, axis2=2)), axis=-1)
        itr += 1 

    return coeffs, means, cov_matrices, L_cholesky, log_dets, log_likelihood