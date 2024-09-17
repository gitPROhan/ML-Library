import numpy as np
from scipy.stats import multivariate_normal


class GMM:
    def __init__(self, k, max_iter=100, adjust_const=1e-6):
        self.k = k
        self.max_iter = max_iter
        self.adjust_const = adjust_const
        self.means = None
        self.covariances = None
        self.mixing_coeffs = None
        self.responsibilities = None
        self.log_likelihood = 0

    def fit(self, X):
        n_samples, n_features = X.shape
        self.means = X[np.random.choice(n_samples, self.k, replace=False)]
        self.covariances = np.array([np.eye(n_features)] * self.k)
        self.mixing_coeffs = np.ones(self.k) / self.k
        for _ in range(self.max_iter):
            # E-step
            self.responsibilities = np.zeros((n_samples, self.k))
            log_prob = np.zeros((n_samples, self.k))
            for c in range(self.k):
                mvn = multivariate_normal(mean=self.means[c], cov=self.covariances[c])
                log_prob[:, c] = np.log(self.mixing_coeffs[c]) + mvn.logpdf(X)

            log_probs_max = np.max(log_prob, axis=1, keepdims=True)
            log_prob -= log_probs_max
            probs = np.exp(log_prob)
            self.responsibilities = probs / np.sum(probs, axis=1, keepdims=True)
            new_log_likelihood = np.sum(
                log_probs_max.squeeze() + np.log(np.sum(probs, axis=1))
            )

            # M-step
            N_c = self.responsibilities.sum(axis=0)
            N_c = np.where(N_c < 1e-6, 1e-6, N_c)
            self.mixing_coeffs = N_c / n_samples
            self.means = np.dot(self.responsibilities.T, X) / N_c[:, None]
            self.covariances = np.zeros((self.k, n_features, n_features))
            for c in range(self.k):
                diff = X - self.means[c]
                self.covariances[c] = np.dot(
                    self.responsibilities[:, c] * diff.T, diff
                ) / N_c[c] + self.adjust_const * np.eye(n_features)

            # Check for termination
            if abs(new_log_likelihood - self.log_likelihood) < 1e-6:
                break
            self.log_likelihood = new_log_likelihood

    def getParams(self):
        return self.means, self.covariances, self.mixing_coeffs

    def getMembership(self):
        return self.responsibilities

    def getLikelihood(self):
        return self.log_likelihood

    def aic(self, X):
        num_params = (
            self.k * X.shape[1]
            + self.k * X.shape[1] * (X.shape[1] + 1) // 2
            + self.k
            - 1
        )
        return 2 * num_params - 2 * self.log_likelihood

    def bic(self, X):
        num_params = (
            self.k * X.shape[1]
            + self.k * X.shape[1] * (X.shape[1] + 1) // 2
            + self.k
            - 1
        )
        return np.log(X.shape[0]) * num_params - 2 * self.log_likelihood
