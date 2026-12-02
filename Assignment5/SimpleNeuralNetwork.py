import numpy as np

class SimpleNeuralNetwork:
    def __init__(self, input_dim, hidden_dim, output_dim, random_state=None):
        np.random.seed(random_state)
        parameters = {
            "W1": np.random.randn(hidden_dim, input_dim) * 0.01,
            "b1": np.zeros((hidden_dim, 1)),
            "W2": np.random.randn(output_dim, hidden_dim) * 0.01,
            "b2": np.zeros((output_dim, 1))
            
        }
        
        return parameters
    
    # Look into Geek4Geeks website on neural network

    def forward(self, X):
        """Compute intermediate activations and predictions."""
        raise NotImplementedError

    def loss(self, y_pred, y_true):
        raise NotImplementedError

    def backward(self, X, y_true, cache):
        """Compute gradients by backpropagation."""
        raise NotImplementedError

    def step(self, gradients, learning_rate):
        raise NotImplementedError

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=100, learning_rate=0.01):
        raise NotImplementedError