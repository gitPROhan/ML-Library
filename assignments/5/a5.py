import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import librosa
import librosa.display
import warnings
import seaborn as sns
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

GMM_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/gmm"))
sys.path.append(GMM_dir)
from gmm import GMM

KDE_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/kde"))
sys.path.append(KDE_dir)
from kde import KDE

def generate_synthetic_data(noise_level=0.05):
    large_center = np.array([0, 0])
    large_radius = 2
    large_samples = 3000
    
    small_center = np.array([1, 1])
    small_radius = 0.2
    small_samples = 500
    
    large_angles = np.random.uniform(0, 2 * np.pi, large_samples)
    large_radii = large_radius * np.sqrt(np.random.uniform(0, 1, large_samples))
    large_x = large_center[0] + large_radii * np.cos(large_angles)
    large_y = large_center[1] + large_radii * np.sin(large_angles)
    large_circle_data = np.vstack((large_x, large_y)).T
    
    small_angles = np.random.uniform(0, 2 * np.pi, small_samples)
    small_radii = small_radius * np.sqrt(np.random.uniform(0, 1, small_samples))
    small_x = small_center[0] + small_radii * np.cos(small_angles)
    small_y = small_center[1] + small_radii * np.sin(small_angles)
    small_circle_data = np.vstack((small_x, small_y)).T
    
    large_circle_data += np.random.normal(0, noise_level, large_circle_data.shape)
    small_circle_data += np.random.normal(0, noise_level, small_circle_data.shape)
    
    data = np.vstack((large_circle_data, small_circle_data))
    return data

def plot_gmm(data, means, covariances, title, save_path):
    plt.figure(figsize=(8, 8))
    plt.scatter(data[:, 0], data[:, 1], s=5, alpha=0.6, color="blue", label="Data Points")
    colors = ['red', 'green', 'orange', 'purple', 'cyan']
    for i, (mean, cov) in enumerate(zip(means, covariances)):
        color = colors[i % len(colors)]
        eigvals, eigvecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(eigvecs[0, 1], eigvecs[0, 0]))
        width, height = 2 * np.sqrt(eigvals)
        ellip = plt.matplotlib.patches.Ellipse(mean, width, height, angle, color=color, alpha=0.3)
        plt.gca().add_patch(ellip)
        plt.scatter(mean[0], mean[1], c=color, s=100, marker='x', label=f"Component {i+1}")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.title(title)
    plt.legend()
    plt.axis("equal")
    plt.savefig(save_path)
    plt.show()


def kde_and_gmm_estimate():
    data = generate_synthetic_data(noise_level=0.2)
    plt.figure(figsize=(8, 8))
    plt.scatter(data[:, 0], data[:, 1], s=5, alpha=0.6, color="blue")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.title("Synthetic Data")
    plt.axis("equal")
    plt.savefig("figures/synthetic_data_plot_with_added_noise.png")
    kde = KDE(kernel_type='triangular', bandwidth=0.5)
    kde.fit(data)
    kde.visualize(data)
    for k in range(2, 6):
        gmm_model = GMM(k=k)
        gmm_model.fit(data)
        means, covariances, mixing_coeffs = gmm_model.getParams()
        plot_gmm(data, means, covariances, f"GMM with {k} Components", f"figures/gmm_{k}_components.png")

def load_and_process_audio(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc_features = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfcc_features

def visualize_and_save_mfcc(mfcc_features, digit, file_name):
    plt.figure(figsize=(10, 4))
    sns.heatmap(mfcc_features, cmap='viridis')
    plt.title(f"MFCC Features for Digit {digit}")
    plt.xlabel('Time Frames')
    plt.ylabel('MFCC Coefficients')
    plt.savefig(file_name)
    plt.close()

def generate_mfcc_features():
    data_dir = "../../data/external/spoken_digit_dataset"
    figures_dir = "./figures"
    n_mfcc = 13
    digit_features = {i: [] for i in range(10)}
    for filename in os.listdir(data_dir):
        if filename.endswith(".wav"):
            digit = int(filename.split("_")[0])
            file_path = os.path.join(data_dir, filename)
            mfcc_features = load_and_process_audio(file_path, n_mfcc)
            digit_features[digit].append(mfcc_features)
    for digit in range(10):
        if digit_features[digit]:
            sample_features = digit_features[digit][0]
            file_name = os.path.join(figures_dir, f"digit_{digit}_mfcc_heatmap.png")
            visualize_and_save_mfcc(sample_features, digit, file_name)

def main():
    # kde_and_gmm_estimate()    
    generate_mfcc_features()

if __name__ == "__main__":
    main()