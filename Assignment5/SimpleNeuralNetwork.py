import numpy as np

class SimpleNeuralNetwork:
    def __init__(self, input_dim, hidden_dim, output_dim, random_state=None):
        rng = np.random.default_rng(random_state)
        self.parameters = {
            "W1": rng.standard_normal((hidden_dim, input_dim)) * np.sqrt(2.0 / input_dim),
            "b1": np.zeros((hidden_dim, 1)),
            "W2": rng.standard_normal((output_dim, hidden_dim)) * np.sqrt(1.0 / hidden_dim),
            "b2": np.zeros((output_dim, 1))
            
        }
        
    
    # Look into Geek4Geeks website on neural network

    def forward(self, X):
        """Compute intermediate activations and predictions."""
        Z1 = np.dot(self.parameters["W1"], X) + self.parameters["b1"]
        A1 = self.relu(Z1)
        Z2 = np.dot(self.parameters["W2"], A1) + self.parameters["b2"]
        A2 = self.softmax(Z2)

        cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}

        return A2, cache

    def loss(self, y_pred, y_true):
        y_true = np.asarray(y_true).reshape(-1)

        if y_pred.ndim != 2 or y_pred.shape[1] != y_true.size:
            raise ValueError("Expected predictions shaped (classes, examples) "
                            "and one true label per example.")

        if not np.issubdtype(y_true.dtype, np.integer):
            raise ValueError("True labels must be integer class IDs.")

        if np.any(y_true < 0) or np.any(y_true >= y_pred.shape[0]):
            raise ValueError("True label is outside the valid class range.")

        example_indices = np.arange(y_true.size)
        true_class_probs = y_pred[y_true, example_indices]

        return -np.mean(np.log(np.clip(true_class_probs, 1e-12, 1.0)))        

    def backward(self, X, y_true, cache):
        """Compute gradients by backpropagation."""
        m = X.shape[1]
        W2 = self.parameters["W2"]

        dZ2 = cache["A2"] - y_true
        dW2 = np.dot(dZ2, cache["A1"].T) / m
        db2 = np.sum(dZ2, axis = 1, keepdims = True) / m

        dZ1 = np.dot(W2.T, dZ2) * self.relu_derivative(cache["Z1"])
        dW1 = np.dot(dZ1, X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        grads = {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}
        return grads

    def step(self, gradients, learning_rate):
        for key in self.parameters.keys():
            self.parameters[key] -= learning_rate * gradients["d" + key]

        return self.parameters

    def fit(self, X_train, y_train, X_val=None, y_val=None, epochs=100, learning_rate=0.01):
        # Reshape y_train into one list ie. [0, 1, 2] than [[0], [1], [2]]
        y_train = np.asarray(y_train, dtype = int).reshape(-1)

        num_classes = self.parameters["W2"].shape[0]
        y_train_one = np.eye(num_classes)[y_train].T
        history = {"train_loss": []}

        has_validate = False

        if X_val is not None and y_val is not None:
            has_validate = True

        # Edge case to check if X or y values are inputted
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val contains input None")

        if has_validate == True:
            y_val = np.asarray(y_val, dtype = int).reshape(-1)
            history["val_loss"] = []

        
        for k in range(epochs):
            prediction, cache = self.forward(X_train)
            train_loss = self.loss(prediction, y_train)

            gradients = self.backward(X_train, y_train_one, cache)
            self.step(gradients, learning_rate)

            history["train_loss"].append(train_loss)

            if has_validate == True:
                val_predictions, _ = self.forward(X_val)
                history["val_loss"].append(self.loss(val_predictions, y_val))

        return history

    # Using softmax method for output activation function
    @staticmethod
    def softmax(Z):
        shifted_Z = Z - np.max(Z, axis=0, keepdims=True)
        exp_Z = np.exp(shifted_Z)
        return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)    

    # Using relu for hidden activation function
    def relu(self, Z):
        return np.maximum(0, Z)


    def relu_derivative(self, Z):
        return (Z > 0).astype(int)