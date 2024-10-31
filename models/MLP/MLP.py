import numpy as np
import wandb
import os
import sys
from sklearn.preprocessing import OneHotEncoder

Metrics_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../performance-measures")
)
sys.path.append(Metrics_dir)

class MLP:
    def __init__(
        self,
        n_input,
        n_neurons_per_layer,
        n_output,
        task="classification",
        learning_rate=0.01,
        activation_functions=None,
        optimizer="sgd",
        batch_size=32,
        epochs=100,
        use_batch_norm=False,
        regression_loss="mse",
        mse_bce=False,
        track_wandb=False,
    ):
        self.n_input = n_input
        self.n_hidden_layers = len(n_neurons_per_layer)
        self.n_neurons_per_layer = n_neurons_per_layer
        self.n_output = n_output
        self.task = task
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer = optimizer
        self.use_batch_norm = use_batch_norm
        self.history = {"loss": [], "val_loss": []}
        self.regression_loss = regression_loss
        self.track_wandb = track_wandb

        if activation_functions is None:
            self.activation_functions = ["relu"] * self.n_hidden_layers
        else:
            self.activation_functions = activation_functions

        if self.task == "classification":
            self.activation_functions.append("softmax")
        elif self.task == "regression":
            if mse_bce == True:
                self.activation_functions.append("sigmoid")
            else:
                self.activation_functions.append("linear")

        self.weights = []
        self.biases = []

        self.weights.append(
            np.random.randn(self.n_input, self.n_neurons_per_layer[0])
            * np.sqrt(2.0 / self.n_input)
        )
        self.biases.append(np.zeros((1, self.n_neurons_per_layer[0])))

        for i in range(1, self.n_hidden_layers):
            self.weights.append(
                np.random.randn(
                    self.n_neurons_per_layer[i - 1], self.n_neurons_per_layer[i]
                )
                * np.sqrt(2.0 / self.n_neurons_per_layer[i - 1])
            )
            self.biases.append(np.zeros((1, self.n_neurons_per_layer[i])))

        self.weights.append(
            np.random.randn(self.n_neurons_per_layer[-1], self.n_output)
            * np.sqrt(1.0 / self.n_neurons_per_layer[-1])
        )
        self.biases.append(np.zeros((1, self.n_output)))

    def activation_function(self, z, activation):
        if activation == "sigmoid":
            return 1 / (1 + np.exp(-z))
        elif activation == "tanh":
            return np.tanh(z)
        elif activation == "relu":
            return np.maximum(0, z)
        elif activation == "linear":
            return z
        elif activation == "softmax":
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    def activation_derivative(self, a, activation):
        if activation == "sigmoid":
            return a * (1 - a)
        elif activation == "tanh":
            return 1 - np.square(a)
        elif activation == "relu":
            return np.where(a > 0, 1, 0)
        elif activation == "linear":
            return np.ones_like(a)
        elif activation == "softmax":
            return a
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    def forward_propagation(self, X):
        self.a = [X]
        self.z = []

        for i in range(self.n_hidden_layers):
            z_i = np.dot(self.a[-1], self.weights[i]) + self.biases[i]
            self.z.append(z_i)
            if self.use_batch_norm:
                z_i = self.batch_normalization(z_i)
            a_i = self.activation_function(z_i, self.activation_functions[i])
            self.a.append(a_i)

        z_output = np.dot(self.a[-1], self.weights[-1]) + self.biases[-1]
        self.z.append(z_output)
        a_output = self.activation_function(z_output, self.activation_functions[-1])
        self.a.append(a_output)
        return self.a[-1]

    def batch_normalization(self, z):
        mu = np.mean(z, axis=0)
        var = np.var(z, axis=0)
        z_norm = (z - mu) / np.sqrt(var + 1e-8)
        return z_norm

    def back_propagation(self, X, y):
        m = X.shape[0]
        dz = self.a[-1] - y
        if self.activation_functions[-1] == "sigmoid":
            dz *= self.activation_derivative(self.a[-1], "sigmoid")
        grads = []
        dw = np.dot(self.a[-2].T, dz) / m
        db = np.sum(dz, axis=0, keepdims=True) / m
        grads.append((dw, db))
        for i in reversed(range(self.n_hidden_layers)):
            dz = np.dot(dz, self.weights[i + 1].T) * self.activation_derivative(
                self.a[i + 1], self.activation_functions[i]
            )
            dw = np.dot(self.a[i].T, dz) / m
            db = np.sum(dz, axis=0, keepdims=True) / m
            grads.append((dw, db))
        return list(reversed(grads))

    def update_weights(self, grads):
        for i in range(len(self.weights)):
            dw, db = grads[i]
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db

    def fit(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        early_stopping=False,
        patience=10,
    ):
        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.epochs):
            step_size = 1
            if self.optimizer == "batch":
                step_size = X_train.shape[0]
            elif self.optimizer == "mini-batch":
                step_size = self.batch_size
            for i in range(0, X_train.shape[0], step_size):
                X_batch = X_train[i : i + step_size]
                y_batch = y_train[i : i + step_size]
                self.forward_propagation(X_batch)
                grads = self.back_propagation(X_batch, y_batch)
                self.update_weights(grads)

            if self.task == "classification":
                train_loss = self.categorical_cross_entropy(
                    y_train, self.forward_propagation(X_train)
                )
                train_pred = self.predict(X_train)
                y_train_original = np.argmax(y_train, axis=1)
                train_acc = np.mean(train_pred == y_train_original) * 100
            elif self.task == "regression":
                if self.regression_loss == "mse":
                    train_loss = self.mean_squared_error(
                        y_train, self.forward_propagation(X_train)
                    )
                elif self.regression_loss == "bce":
                    train_loss = self.binary_cross_entropy(
                        y_train, self.forward_propagation(X_train)
                    )

            self.history["loss"].append(train_loss)

            if X_val is not None:
                if self.task == "classification":
                    val_loss = self.categorical_cross_entropy(
                        y_val, self.forward_propagation(X_val)
                    )
                    val_pred = self.predict(X_val)
                    y_val_original = np.argmax(y_val, axis=1)
                    val_acc = np.mean(val_pred == y_val_original) * 100
                elif self.task == "regression":
                    if self.regression_loss == "mse":
                        val_loss = self.mean_squared_error(
                            y_val, self.forward_propagation(X_val)
                        )
                    elif self.regression_loss == "bce":
                        val_loss = self.binary_cross_entropy(
                            y_val, self.forward_propagation(X_val)
                        )
                if self.track_wandb:
                    wandb.log(
                        {
                            "val_loss": val_loss,
                        }
                    )
                if self.task == "classification":
                    wandb.log(
                        {
                            "val_acc": val_acc,
                        }
                    )
                self.history["val_loss"].append(val_loss)
                print(
                    f"Epoch {epoch+1}/{self.epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
                )
                if early_stopping:
                    if val_loss < best_loss:
                        best_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            else:
                print(f"Epoch {epoch+1}/{self.epochs}, Train Loss: {train_loss:.4f}")

            if self.track_wandb:
                wandb.log(
                    {
                        "train_loss": train_loss,
                    }
                )
            if self.task == "classification":
                wandb.log(
                    {
                        "train_acc": train_acc,
                    }
                )

    def predict(self, X):
        output = self.forward_propagation(X)
        if self.task == "classification":
            return np.argmax(output, axis=1)
        elif self.task == "regression":
            return output.flatten()

    def categorical_cross_entropy(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

    def mean_squared_error(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def binary_cross_entropy(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(
            np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred), axis=1)
        )

    def gradient_check(self, inputs, targets, delta=1e-7):
        self.forward_propagation(inputs)
        calculated_gradients = self.back_propagation(inputs, targets)
        numerical_grads_W = [np.zeros_like(w) for w in self.weights]
        numerical_grads_b = [np.zeros_like(b) for b in self.biases]

        def loss_function(inputs, targets):
            predictions = self.forward_propagation(inputs)
            if self.task == "classification":
                return self.categorical_cross_entropy(targets, predictions)
            elif self.task == "regression":
                if self.regression_loss == "mse":
                    return self.mean_squared_error(targets, predictions)
                elif self.regression_loss == "bce":
                    return self.binary_cross_entropy(targets, predictions)

        for layer in range(len(self.weights)):
            for row in range(self.weights[layer].shape[0]):
                for col in range(self.weights[layer].shape[1]):
                    self.weights[layer][row, col] += delta
                    loss_positive = loss_function(inputs, targets)
                    self.weights[layer][row, col] -= 2 * delta
                    loss_negative = loss_function(inputs, targets)
                    numerical_grads_W[layer][row, col] = (
                        loss_positive - loss_negative
                    ) / (2 * delta)
                    if self.task == "regression":
                        numerical_grads_W[layer][row, col] *= 0.5
                    self.weights[layer][row, col] += delta

        for layer in range(len(self.biases)):
            for index in range(self.biases[layer].shape[1]):
                self.biases[layer][0, index] += delta
                loss_positive = loss_function(inputs, targets)
                self.biases[layer][0, index] -= 2 * delta
                loss_negative = loss_function(inputs, targets)
                numerical_grads_b[layer][0, index] = (loss_positive - loss_negative) / (
                    2 * delta
                )
                if self.task == "regression":
                    numerical_grads_b[layer][0, index] *= 0.5
                self.biases[layer][0, index] += delta

        for layer in range(len(self.weights)):
            grad_weights, grad_biases = calculated_gradients[layer]
            weight_diff = np.linalg.norm(grad_weights - numerical_grads_W[layer]) / (
                np.linalg.norm(grad_weights)
                + np.linalg.norm(numerical_grads_W[layer])
                + 1e-8
            )
            print(
                f"Layer {layer + 1} - Weight Gradients Check: Relative Difference = {weight_diff}"
            )
            bias_diff = np.linalg.norm(grad_biases - numerical_grads_b[layer]) / (
                np.linalg.norm(grad_biases)
                + np.linalg.norm(numerical_grads_b[layer])
                + 1e-8
            )
            print(
                f"Layer {layer + 1} - Bias Gradients Check: Relative Difference = {bias_diff}"
            )

class MLPClassifierMultiLabel:
    def __init__(
        self,
        n_input,
        n_neurons_per_layer,
        n_output,
        learning_rate=0.01,
        activation_functions=None,
        optimizer="sgd",
        batch_size=32,
        epochs=100,
    ):
        self.n_input = n_input
        self.n_hidden_layers = len(n_neurons_per_layer)
        self.n_neurons_per_layer = n_neurons_per_layer
        self.n_output = n_output
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer = optimizer
        self.history = {"loss": [], "val_loss": []}
        if activation_functions is None:
            self.activation_functions = ["relu"] * self.n_hidden_layers + ["sigmoid"]
        else:
            self.activation_functions = activation_functions + ["sigmoid"]
        self.weights = []
        self.biases = []
        self.weights.append(
            np.random.randn(self.n_input, self.n_neurons_per_layer[0]) * 0.01
        )
        self.biases.append(np.zeros((1, self.n_neurons_per_layer[0])))
        for i in range(1, self.n_hidden_layers):
            self.weights.append(
                np.random.randn(
                    self.n_neurons_per_layer[i - 1], self.n_neurons_per_layer[i]
                )
                * 0.01
            )
            self.biases.append(np.zeros((1, self.n_neurons_per_layer[i])))
        self.weights.append(
            np.random.randn(self.n_neurons_per_layer[-1], self.n_output) * 0.01
        )
        self.biases.append(np.zeros((1, self.n_output)))

    def activation_function(self, z, activation):
        if activation == "sigmoid":
            return 1 / (1 + np.exp(-z))
        elif activation == "tanh":
            return np.tanh(z)
        elif activation == "relu":
            return np.maximum(0, z)
        elif activation == "softmax":
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    def activation_derivative(self, a, activation):
        if activation == "sigmoid":
            return a * (1 - a)
        elif activation == "tanh":
            return 1 - np.square(a)
        elif activation == "relu":
            return np.where(a > 0, 1, 0)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")

    def forward_propagation(self, X, predcting=False):
        self.a = [X]
        z = []
        for i in range(self.n_hidden_layers):
            z_i = np.dot(self.a[-1], self.weights[i]) + self.biases[i]
            z.append(z_i)
            a_i = self.activation_function(z_i, self.activation_functions[i])
            self.a.append(a_i)
        z_output = np.dot(self.a[-1], self.weights[-1]) + self.biases[-1]
        z.append(z_output)
        a_output = self.activation_function(z_output, self.activation_functions[-1])
        self.a.append(a_output)
        return self.a[-1]

    def back_propagation(self, X, y):
        m = y.shape[0]
        dz = self.a[-1] - y
        grads = []
        for i in reversed(range(self.n_hidden_layers + 1)):
            dw = np.dot(self.a[i].T, dz) / m
            db = np.sum(dz, axis=0, keepdims=True) / m
            grads.append((dw, db))
            if i > 0:
                dz = np.dot(dz, self.weights[i].T) * self.activation_derivative(
                    self.a[i], self.activation_functions[i - 1]
                )
        return list(reversed(grads))

    def update_weights(self, grads):
        for i in range(len(self.weights)):
            dw, db = grads[i]
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db

    def fit(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        early_stopping=False,
        patience=10,
    ):
        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.epochs):
            step_size = 1
            if self.optimizer == "batch":
                step_size = X_train.shape[0]
            elif self.optimizer == "mini-batch":
                step_size = self.batch_size
            for i in range(0, X_train.shape[0], step_size):
                X_batch = X_train[i : i + step_size]
                y_batch = y_train[i : i + step_size]
                self.forward_propagation(X_batch)
                grads = self.back_propagation(X_batch, y_batch)
                self.update_weights(grads)

            y_pred_train = self.predict(X_train)
            correct_predictions_train = np.sum(np.all(y_pred_train == y_train, axis=1))
            train_acc = (correct_predictions_train / y_train.shape[0]) * 100

            train_loss = self.binary_cross_entropy(
                y_train, self.forward_propagation(X_train)
            )
            self.history["loss"].append(train_loss)

            wandb.log(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                }
            )

            if X_val is not None:
                val_loss = self.binary_cross_entropy(
                    y_val, self.forward_propagation(X_val)
                )

                y_pred_val = self.predict(X_val)
                correct_predictions_val = np.sum(np.all(y_pred_val == y_val, axis=1))
                val_acc = (correct_predictions_val / y_val.shape[0]) * 100

                self.history["val_loss"].append(val_loss)
                wandb.log(
                    {
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                    }
                )
                print(
                    f"Epoch {epoch+1}/{self.epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
                )
                if early_stopping:
                    if val_loss < best_loss:
                        best_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch+1}")
                        break
            else:
                print(f"Epoch {epoch+1}/{self.epochs}, Train Loss: {train_loss:.4f}")

    def predict(self, X, threshold=0.5):
        output = self.forward_propagation(X, predcting=True)
        return (output > threshold).astype(int)

    def binary_cross_entropy(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(
            np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred), axis=1)
        )
