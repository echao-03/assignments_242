import numpy as np
from sklearn.cluster import KMeans
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

class GaussianMixtureEM:
    def __init__(self, n_components, max_iter=100, tol=1e-5, random_state=None):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.is_fitted_ = False

    def _initialize(self, X):
        
        # Initialize KMeans within Gaussian Mixture
        labels = KMeans(n_clusters = self.n_components, random_state = self.random_state, n_init = "auto").fit_predict(X)
        
        weights = np.bincount(labels, minlength = self.n_components) / len(X)
        # Obtain different mean values from X
        means = [] 
        covariances = []
        
        # If covariance contains less than 2 observations, use a global matrix as fallback
        global_covariance = np.cov(X, rowvar = False)
        # Using one main loop to obtain means and covariances
        for k in range(self.n_components):
            cluster_points = X[labels == k]
            # Only averaging feature column across the selected row
            current_mean = cluster_points.mean(axis = 0)
            means.append(current_mean)
            
            if len(cluster_points) > 1:
                cov = np.cov(cluster_points, rowvar = False)
            else:
                cov = global_covariance
                
            covariances.append(cov + 1e-1 * np.eye(X.shape[1]))
        
        # Change array into numpy array to be used
        means = np.array(means)
        covariances = np.array(covariances)
        
        return weights, means, covariances
    
    def _log_joint(self, X):
        log_joint = np.empty((X.shape[0], self.n_components))

        for k in range(self.n_components):
            log_joint[:, k] = (
                np.log(self.weights[k])
                + multivariate_normal.logpdf(
                    X,
                    mean=self.means[k],
                    cov=self.covariances[k],
                )
            )

        return log_joint
        

    def e_step(self, X):
        """Return posterior responsibilities for every example/component."""
        log_joint = self._log_joint(X)

        log_normalizer = logsumexp(log_joint, axis = 1, keepdims = True)
        responsibilities = np.exp(log_joint - log_normalizer)
        
        return responsibilities
        
        

    def m_step(self, X, responsibilities):
        n_samples, n_features = X.shape
        
        # Sum all values within each input
        counts = responsibilities.sum(axis = 0)
        
        # check if any component has a very low probability
        if np.any(counts <= 1e-12):
            raise ValueError("A mixture component has zero responsibility")
        
        weights = counts / n_samples
        means = (responsibilities.T @ X) / counts[:, np.newaxis]
        covariances = []
        
        for i in range(self.n_components):
            centered = X - means[i]
            weighted_centered = centered * responsibilities[:, i:i + 1]
            covariance = (weighted_centered.T @ centered) / counts[i]
            covariance += 1e-1 * np.eye(n_features)
            covariances.append(covariance)
            
        return weights, means, np.array(covariances)

    def fit(self, X):
        self.is_fitted_ = False
        self.weights, self.means, self.covariances = self._initialize(X)
        prev_log_likelihood = None
        
        for _ in range(self.max_iter):
            responsibilities = self.e_step(X)
            self.weights, self.means, self.covariances = self.m_step(X, responsibilities)
            
            avg_likelihood = (logsumexp(self._log_joint(X), axis = 1).mean())
            
            # Check if likelihood is smaller than given tolernace
            if prev_log_likelihood is not None:
                diff = abs(avg_likelihood - prev_log_likelihood)
                if diff <= self.tol:
                    break
            
            prev_log_likelihood = avg_likelihood
            
        self.is_fitted_ = True
        return self
        
        

    def score_samples(self, X):
        """Return each sample's log-likelihood under the fitted mixture."""
        if not self.is_fitted_:
            raise RuntimeError("Call fit before score_samples.")

        return logsumexp(self._log_joint(X), axis=1)

    def bic(self, X):
        """Return the Bayesian information criterion; lower values are better."""
        n_samples, n_features = X.shape
        if n_samples == 0:
            raise ValueError("X must contain at least one sample.")

        n_covariance_parameters = n_features * (n_features + 1) // 2
        n_parameters = (
            self.n_components - 1
            + self.n_components * n_features
            + self.n_components * n_covariance_parameters
        )
        log_likelihood = self.score_samples(X).sum()

        return n_parameters * np.log(n_samples) - 2 * log_likelihood

    # Can be used for predicting probability for the training and test set
    def predict_proba(self, X):
        return self.e_step(X)