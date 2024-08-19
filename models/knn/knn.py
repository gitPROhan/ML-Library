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
            distances = self.compute_distances(x)
            k_nearest_neighbors = self.k_nearest(distances)
            prediction = self.majority_vote(k_nearest_neighbors)
            predictions.append(prediction)
        return np.array(predictions)

    def compute_distances(self, x):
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

    def k_nearest(self, distances):
        k_nearest_indices = np.argsort(distances)[: self.k]
        return self.y_train[k_nearest_indices]

    def majority_vote(self, k_nearest_neighbors):
        values, counts = np.unique(k_nearest_neighbors, return_counts=True)
        majority_vote = values[np.argmax(counts)]
        return majority_vote

    def evaluate(self, X_test, y_test, metrics_class):
        y_pred = self.predict(X_test)
        metrics = metrics_class.calculate_metrics(y_test, y_pred)
        return metrics


class Metrics:
    def calculate_metrics(self, y_true, y_pred):
        accuracy = self.accuracy(y_true, y_pred)
        precision_macro = self.precision(y_true, y_pred, "macro")
        recall_macro = self.recall(y_true, y_pred, "macro")
        f1_macro = self.f1_score(precision_macro, recall_macro)

        precision_micro = self.precision(y_true, y_pred, "micro")
        recall_micro = self.recall(y_true, y_pred, "micro")
        f1_micro = self.f1_score(precision_micro, recall_micro)
        return {
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "precision_micro": precision_micro,
            "recall_micro": recall_micro,
            "f1_micro": f1_micro,
        }

    def accuracy(self, y_true, y_pred):
        correct = np.sum(y_true == y_pred)
        total = len(y_true)
        return (correct / total) * 100

    def precision(self, y_true, y_pred, type):
        classes = np.unique(y_true)
        precision_values = []

        for c in classes:
            true_positive = np.sum((y_pred == c) & (y_true == c))
            predicted_positive = np.sum(y_pred == c)

            if predicted_positive == 0:
                precision_c = 0
            else:
                precision_c = true_positive / predicted_positive

            precision_values.append(precision_c)

        if type == "macro":
            return (np.mean(precision_values)) * 100
        elif type == "micro":
            total_true_positive = np.sum(y_pred == y_true)
            total_predicted_positive = len(y_pred)
            return (
                (total_true_positive / total_predicted_positive) * 100
                if total_predicted_positive != 0
                else 0
            )

    def recall(self, y_true, y_pred, type):
        classes = np.unique(y_true)
        recall_values = []

        for c in classes:
            true_positive = np.sum((y_pred == c) & (y_true == c))
            actual_positive = np.sum(y_true == c)

            if actual_positive == 0:
                recall_c = 0
            else:
                recall_c = true_positive / actual_positive

            recall_values.append(recall_c)

        if type == "macro":
            return np.mean(recall_values) * 100
        elif type == "micro":
            total_true_positive = np.sum(y_pred == y_true)
            total_actual_positive = len(y_true)
            return (
                (total_true_positive / total_actual_positive) * 100
                if total_actual_positive != 0
                else 0
            )

    def f1_score(self, precision, recall):
        if (precision + recall) == 0:
            return 0
        else:
            return 200 * (precision * recall) / (precision + recall)
