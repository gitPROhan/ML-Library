import numpy as np
import os
import sys
import pandas as pd

MLP_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../MLP"))
sys.path.append(MLP_dir)
from MLP import MLP


class AutoEncoder:
    def __init__(
        self,
        input_size,
        latent_size,
        hidden_layers,
        learning_rate=0.01,
        epochs=100,
        batch_size=32,
    ):
        self.autoencoder = MLP(
            n_input=input_size,
            n_neurons_per_layer=hidden_layers
            + [latent_size]
            + list(reversed(hidden_layers)),
            n_output=input_size,
            optimizer="mini-batch",
            task="regression",
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            activation_functions=None,
            regression_loss="mse",
        )

    def fit(self, X_train, X_val=None, y_val=None, early_stopping=False, patience=10):
        X_train = X_train.to_numpy() if isinstance(X_train, pd.DataFrame) else X_train
        if X_val is not None:
            X_val = X_val.to_numpy() if isinstance(X_val, pd.DataFrame) else X_val
        self.autoencoder.fit(X_train, X_train, X_val, X_val, early_stopping, patience)
        return self.autoencoder.history["loss"], self.autoencoder.history["val_loss"]

    def get_latent(self, X):
        for i in range(self.autoencoder.n_hidden_layers // 2 + 1):
            X = self.autoencoder.activation_function(
                np.dot(X, self.autoencoder.weights[i]) + self.autoencoder.biases[i],
                self.autoencoder.activation_functions[i],
            )
        return X
