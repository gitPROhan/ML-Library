import librosa
from hmmlearn import hmm
import numpy as np

class HMM:
    def __init__(self, n_components=4, n_mfcc=13):
        self.n_components = n_components
        self.n_mfcc = n_mfcc
        self.digit_hmms = {}

    def load_and_process_audio(self, file_path):
        y, sr = librosa.load(file_path, sr=None)
        mfcc_features = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc)
        return mfcc_features.T

    def train(self, digit_features):
        for digit, features_list in digit_features.items():
            X = np.concatenate(features_list, axis=0)
            lengths = [features.shape[0] for features in features_list]
            model = hmm.GaussianHMM(n_components=self.n_components, covariance_type='diag', n_iter=100)
            model.fit(X, lengths)
            self.digit_hmms[digit] = model
        print("Training complete for all digits.")

    def predict(self, mfcc_features):
        scores = {}
        for digit, model in self.digit_hmms.items():
            try:
                scores[digit] = model.score(mfcc_features)
            except:
                scores[digit] = float('-inf')
        return max(scores, key=scores.get)

    def evaluate(self, test_digit_features):
        true_labels = []
        predictions = []
        for digit, features_list in test_digit_features.items():
            true_labels.extend([digit] * len(features_list))
            predictions.extend([self.predict(features) for features in features_list])
        accuracy = np.mean(np.array(true_labels) == np.array(predictions))
        return accuracy