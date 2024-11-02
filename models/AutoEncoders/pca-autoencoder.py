import os
import sys

PCA_dir = os.path.abspath("../pca")
sys.path.append(PCA_dir)

from pca import PCA

class PcaAutoencoder:
    def __init__(self, n_components):
        self.pca = PCA(n_components)

    def fit(self, X):
        self.pca.fit(X)

    def encode(self, X):
        return self.pca.transform(X)

    def forward(self, X):
        X_encoded = self.encode(X)
        X_reconstructed = self.pca.inverse_transform(X_encoded)
        return X_reconstructed
