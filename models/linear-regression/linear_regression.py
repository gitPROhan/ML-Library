import numpy as np

class Regression:
    def __init__(self, degree=1, learning_rate=0.01, n_iterations=1000, regularization=None, reg_lambda=0.01):
        self.degree = degree
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.reg_lambda = reg_lambda
        self.coefficients = None
        self.history = {"mse": [], "std_dev": [], "variance": []}

    def fit(self, X, y):
        X_poly = self._polynomial_features(X)
        n_samples, n_features = X_poly.shape
        self.coefficients = np.random.randn(n_features)

        for i in range(self.n_iterations):
            y_pred = X_poly.dot(self.coefficients)
            error = y_pred - y

            mse = np.mean(error**2)
            variance = np.var(error)
            std_dev = np.std(error)

            self.history["mse"].append(mse)
            self.history["variance"].append(variance)
            self.history["std_dev"].append(std_dev)
            gradients = (2/n_samples) * X_poly.T.dot(error)
            if self.regularization == 'L1':
                gradients += self.reg_lambda * np.sign(self.coefficients)
            elif self.regularization == 'L2':
                gradients += 2 * self.reg_lambda * self.coefficients

            self.coefficients -= self.learning_rate * gradients

    def predict(self, X):
        X_poly = self._polynomial_features(X)
        return X_poly.dot(self.coefficients)

    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def _polynomial_features(self, X):
        X = np.array(X)
        n_samples = X.shape[0]
        X_poly = np.ones((n_samples, 1)) 
        for d in range(1, self.degree + 1):
            X_poly = np.column_stack((X_poly, X**d))
        return X_poly

    def save_model(self, filename):
        np.save(filename, self.coefficients)

    def load_model(self, filename):
        self.coefficients = np.load(filename)
