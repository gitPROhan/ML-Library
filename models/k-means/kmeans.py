import numpy as np


class KMeans:
    def __init__(self, k, max_iterations=300):
        self.k = k
        self.max_iterations = max_iterations
        self.means = None

    def fit(self, X):
        np.random.seed(302)
        self.means = X[np.random.choice(X.shape[0], self.k, replace=False)]
        previous_labels = None
        iterations = 0
        while iterations < self.max_iterations:
            labels = self.cluster_points(X)
            if iterations > 0 and np.all(labels == previous_labels):
                break
            previous_labels = labels
            self.means = np.array([X[labels == i].mean(axis=0) for i in range(self.k)])
            iterations += 1

    def predict(self, X):
        return self.cluster_points(X)

    def getCost(self, X):
        labels = self.cluster_points(X)
        wcss = 0
        for i in range(self.k):
            clusters = X[labels == i]
            wcss += np.sum((clusters - self.means[i]) ** 2)
        return wcss

    def cluster_points(self, X):
        distances = np.linalg.norm(X[:, np.newaxis] - self.means, axis=2)
        return np.argmin(distances, axis=1)
