import numpy as np
from scipy.stats import multivariate_normal


class GMM:
    def __init__(self, k, max_iter=100, adjust_const=1e-4):
        self.k = k
        self.max_iter = max_iter
        self.adjust_const = adjust_const
        self.means = None
        self.covariances = None
        self.mixing_coeffs = None
        self.responsibilities = None
        self.log_likelihood = 0

    def custom_logsumexp(self, log_prob, axis=1, keepdims=True):
        max_val = np.max(log_prob, axis=axis, keepdims=True)
        shifted_log_prob = log_prob - max_val
        exp_shifted = np.exp(shifted_log_prob)
        sum_exp = np.sum(exp_shifted, axis=axis, keepdims=keepdims)
        log_sum_exp = np.log(sum_exp)
        result = max_val + log_sum_exp
        return result

    def fit(self, X):
        n_samples, n_features = X.shape
        self.means = X[np.random.choice(n_samples, self.k, replace=False)]
        self.covariances = np.array([np.eye(n_features)] * self.k)
        self.mixing_coeffs = np.ones(self.k) / self.k
        self.responsibilities = np.zeros((n_samples, self.k))
        for _ in range(self.max_iter):
            # E-step
            log_prob = np.zeros((n_samples, self.k))
            for c in range(self.k):
                log_prob[:, c] = np.log(
                    self.mixing_coeffs[c] + 1e-10
                ) + multivariate_normal.logpdf(
                    X,
                    self.means[c],
                    self.covariances[c] + self.adjust_const * np.eye(n_features),
                )
            log_sum_exp = self.custom_logsumexp(log_prob, axis=1, keepdims=True)
            log_responsibilities = log_prob - log_sum_exp
            self.responsibilities = np.exp(log_responsibilities)

            # M-step
            N_c = self.responsibilities.sum(axis=0)
            self.means = np.dot(self.responsibilities.T, X) / N_c[:, np.newaxis]
            self.covariances = np.zeros((self.k, n_features, n_features))
            for c in range(self.k):
                diff = X - self.means[c]
                self.covariances[c] = np.dot(
                    self.responsibilities[:, c] * diff.T, diff
                ) / N_c[c] + self.adjust_const * np.eye(n_features)
            self.mixing_coeffs = N_c / n_samples

            self.log_likelihood = np.sum(log_sum_exp)
            # print(log_likelihood)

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
