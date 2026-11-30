

class GaussianMixtureEM:
    def __init__(self, n_components, max_iter=100, tol=1e-5, random_state=None):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _initialize(self, X):
        raise NotImplementedError

    def e_step(self, X):
        """Return posterior responsibilities for every example/component."""
        raise NotImplementedError

    def m_step(self, X, responsibilities):
        raise NotImplementedError

    def fit(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError