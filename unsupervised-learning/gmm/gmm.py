import numpy as np


class GaussianMixtureModel:
    def __init__(self, 
                 k_components: int = 1, tol: float = 1e-3, max_iter: int = 100, reg_covar: float = 1e-6, 
                 weights: np.ndarray | None = None, means: np.ndarray | None = None, cov_matrices: np.ndarray | None = None,
                 random_state: int | None = None):
        """
        Instantiates a GaussianMixtureModel.
        :param k_components: number of modes.
        :param tol: Convergence threshold for the log-likelihood change in the EM-algorithm.
        :param max_iter: Maximum number of EM iterations.
        :param reg_covar: Non-negative regularization added to the diagonal of covariance matrices.
        :param weights: the weights, shape: (k_compnents,).
        :param means: the means vectors, shape: (k_components, feature_dim).
        :param cov_matrices: the covariance matrices, shape: (k_components, feature_dim, feature_dim).
        :param random_state: Seed for the random number generator.
        :returns: None
        """
        self.k_components = k_components
        self.tol = tol
        self.max_iter = max_iter
        self.reg_covar = reg_covar
        self.weights = weights
        self.means = means
        self.cov_matrices = cov_matrices
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> "GaussianMixtureModel":
        """
        Fit a Gaussian Mixture Model using the EM algorithm.
        :param X: batch of d-dimensional feature vectors; shape: (N,d).
        :returns: self, after performing the EM-algorithm. 
        """
        # 1. Define constants and initialize coefficients, means, covariance matrices. 
        N, d = X.shape
        k = self.k_components
        max_iter = self.max_iter
        tol = self.tol
        reg_covar = self.reg_covar
        random_state = self.random_state

        log_2pi_d = d * np.log(2.0 * np.pi)
        prev_log_likelihood = -np.inf
        itr = 0
    
        rng = np.random.default_rng(random_state)

        if self.weights is None: 
            self.weights = np.ones(k, dtype=float) / k
        if self.means is None:
            self.means = rng.choice(X, size=k, replace=False, axis=0)
        if self.cov_matrices is None:
            self.cov_matrices = np.broadcast_to(np.eye(d), shape=(k, d, d))
        
        L_cholesky = np.linalg.cholesky(self.cov_matrices)
        log_dets = 2.0 * np.sum(np.log(np.diagonal(L_cholesky, axis1=1, axis2=2)), axis=-1)
        idx = np.arange(d)
       
    
        # 2. compute log probability densities and log likelihood using the log-sum-exp trick.
        diffs = X[:, None, :] - self.means[None, :,:]     
        while itr < max_iter:
            # circumvent calculating the inverse of the covariance matrices using the Cholesky decomposition.
            Y = np.linalg.solve(L_cholesky, diffs.transpose(1, 2, 0))
            logits = np.sum(Y ** 2, axis=1).T
    
            log_densities = - 0.5 * (log_2pi_d + log_dets + logits)
            log_weighted_densities = np.log(self.weights) + log_densities
    
            m = np.max(log_weighted_densities, axis=1, keepdims=True)
            log_mixed_densities = m + np.log(np.sum(np.exp(log_weighted_densities-m), axis=1, keepdims=True))
            log_likelihood = np.sum(log_mixed_densities)
            if np.abs(log_likelihood - prev_log_likelihood) <= tol:
                break
                
            # 3. Update the means covariance matrices and coefficients.
            log_resp = log_weighted_densities - log_mixed_densities
            prev_log_likelihood = log_likelihood
    
            # calculate responsibilities.
            resp = np.exp(log_resp)
            sum_resp = np.sum(resp, axis=0)
        
            self.means = resp.T @ X / sum_resp[:,None]
          
            diffs = X[:, None, :] - self.means[None, :,:]
            self.cov_matrices = 1/(sum_resp[:, None, None]) * np.einsum('ln ,lni, lnj -> nij', resp, diffs, diffs)
            # regularize to exclude singular matrices.
            self.cov_matrices[:, idx, idx] += reg_covar
            
            self.weights = sum_resp / N
    
            #update Cholesky matrices and log determinants.
            L_cholesky = np.linalg.cholesky(self.cov_matrices)
            log_dets = 2.0 * np.sum(np.log(np.diagonal(L_cholesky, axis1=1, axis2=2)), axis=-1)
            itr += 1 
    
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        param X: N features of dimension d, shape: (N,d).
        returns: for each sample the probability distribution over the components of the model: (N, k_components).
        """
        if any(x is None or x.size == 0 for x in (self.weights, self.means, self.cov_matrices)):
            raise RuntimeError("The model has to be fitted first.")
        d = X.shape[1]
        if d != self.means.shape[1]:
            raise ValueError("Dimension of features and model do not match.")
            
        log_2pi_d = d * np.log(2.0 * np.pi)
        L_cholesky = np.linalg.cholesky(self.cov_matrices)
        log_dets = 2.0 * np.sum(np.log(np.diagonal(L_cholesky, axis1=1, axis2=2)), axis=-1)
        
        diffs = X[:, None, :] - self.means[None, :,:]     
        Y = np.linalg.solve(L_cholesky, diffs.transpose(1, 2, 0))
        logits = np.sum(Y ** 2, axis=1).T
    
        log_densities = - 0.5 * (log_2pi_d + log_dets + logits)
        log_weighted_densities = np.log(self.weights) + log_densities

        m = np.max(log_weighted_densities, axis=1, keepdims=True)
        log_mixed_densities = m + np.log(np.sum(np.exp(log_weighted_densities - m), axis=1, keepdims=True))
        log_resp = log_weighted_densities - log_mixed_densities
        resp = np.exp(log_resp)
        return resp

        
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        param X: N features of dimension d; shape: (N,d).
        returns: the prediction to which component each sample belongs; shape: (N,)
        """
        resp = self.predict_proba(X)
        pred_components = np.argmax(resp, axis=1)
        return pred_components

    def log_likelihood(self, X:np.ndarray) -> float:
        """
        Computes the model's log_likelihood of the data X.
        """
        # 1. Define constants and initialize coefficients, means, covariance matrices. 
        d = X.shape[1]
        weights = self.weights
        means = self.means
        cov_matrices = self.cov_matrices

        log_2pi_d = d * np.log(2.0 * np.pi)
        
        L_cholesky = np.linalg.cholesky(cov_matrices)
        log_dets = 2.0 * np.sum(np.log(np.diagonal(L_cholesky, axis1=1, axis2=2)), axis=-1)
        idx = np.arange(d)
       
        diffs = X[:, None, :] - means[None, :,:]     
        Y = np.linalg.solve(L_cholesky, diffs.transpose(1, 2, 0))
        logits = np.sum(Y ** 2, axis=1).T
    
        log_densities = - 0.5 * (log_2pi_d + log_dets + logits)
        log_weighted_densities = np.log(weights) + log_densities
    
        m = np.max(log_weighted_densities, axis=1, keepdims=True)
        log_mixed_densities = m + np.log(np.sum(np.exp(log_weighted_densities-m), axis=1, keepdims=True))
        log_likelihood = np.sum(log_mixed_densities)
        return log_likelihood