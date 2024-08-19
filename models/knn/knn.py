import numpy as np

class KNN:
    def __init__(self, k, distance_metric):
        self.k = k
        self.distance_metric = distance_metric

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            distances = self._compute_distances(x)
            k_nearest_neighbors = self._get_k_nearest(distances)
            prediction = self._majority_vote(k_nearest_neighbors)
            predictions.append(prediction)
        return np.array(predictions)

    def _compute_distances(self, x):
        if self.distance_metric == "euclidean":
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.distance_metric == "manhattan":
            distances = np.sum(abs(self.X_train - x), axis=1)
        elif self.distance_metric == "cosine":
            dot_product = np.dot(self.X_train, x)
            norm_X = np.linalg.norm(self.X_train, axis=1)
            norm_x = np.linalg.norm(x)
            cosine_similarity = dot_product / (norm_X * norm_x)
            cosine_distance = 1 - cosine_similarity
            distances = cosine_distance
        return distances

    def _get_k_nearest(self, distances):
        k_nearest_indices = np.argsort(distances)[: self.k]
        return self.y_train[k_nearest_indices]

    def _majority_vote(self, k_nearest_neighbors):
        values, counts = np.unique(k_nearest_neighbors, return_counts=True)
        majority_vote = values[np.argmax(counts)]
        return majority_vote

    def evaluate(self, X_test, y_test, metrics_class):
        y_pred = self.predict(X_test)
        metrics = metrics_class.calculate_metrics(y_test, y_pred)
        return metrics


class Metrics:
    def calculate_metrics(self, y_true, y_pred):
        accuracy = self._accuracy(y_true, y_pred)
        return {"accuracy": accuracy}

    def _accuracy(self, y_true, y_pred):
        return (np.sum(y_true == y_pred) / len(y_true)) * 100
