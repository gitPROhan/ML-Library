import numpy as np

class Regression:
    def __init__(self, degree=1, learning_rate=0.01, epochs=1000, reg_type=None, lambda_val=0.01):
        self.degree = degree
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization = reg_type
        self.lambda_val = lambda_val
        self.coefficients = None
        self.measures = {"mse": [], "std_dev": [], "variance": []}

    def fit(self, x, y):
        x_new = self.features(x)
        n, m = x_new.shape
        self.coefficients = np.random.randn(m)
        for _ in range(self.epochs):
            y_pred = x_new.dot(self.coefficients)
            error = y_pred - y
            mse = np.mean(error**2)
            variance = np.var(error)
            std_dev = np.std(error)
            self.measures["mse"].append(mse)
            self.measures["variance"].append(variance)
            self.measures["std_dev"].append(std_dev)
            gradients = (2/n) * x_new.T.dot(error)
            if self.regularization == 'L1':
                gradients += self.lambda_val * np.sign(self.coefficients)
            elif self.regularization == 'L2':
                gradients += 2 * self.lambda_val * self.coefficients
            self.coefficients -= self.learning_rate * gradients

    def predict(self, x):
        x_new = self.features(x)
        return x_new.dot(self.coefficients)

    def mse(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def features(self, x):
        x = np.array(x)
        x_new = np.ones((x.shape[0], 1)) 
        for d in range(1, self.degree + 1):
            x_new = np.column_stack((x_new, x**d))
        return x_new