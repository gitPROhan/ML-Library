import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import librosa
import librosa.display
import seaborn as sns
import random
import torch
import torch.optim as optim
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="librosa")

GMM_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/gmm"))
sys.path.append(GMM_dir)
from gmm import GMM

KDE_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/kde"))
sys.path.append(KDE_dir)
from kde import KDE

HMM_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/hmm"))
sys.path.append(HMM_dir)
from hmm import HMM

RNN_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/rnn"))
sys.path.append(RNN_dir)
from rnn import BitCountingRNN

device = 'cuda' if torch.cuda.is_available() else 'cpu'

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
    figures_dir = "figures"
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

def split_data(data_dir, recognizer, train_ratio=0.8):
    digit_features = {i: [] for i in range(10)}
    test_digit_features = {i: [] for i in range(10)}
    for filename in os.listdir(data_dir):
        if filename.endswith(".wav"):
            digit = int(filename.split("_")[0])
            file_path = os.path.join(data_dir, filename)
            mfcc_features = recognizer.load_and_process_audio(file_path)
            if random.random() < train_ratio:
                digit_features[digit].append(mfcc_features)
            else:
                test_digit_features[digit].append(mfcc_features)
                
    return digit_features, test_digit_features

def perform_hmm():
    data_dir = "../../data/external/spoken_digit_dataset"
    n_mfcc = 13
    n_components = 5
    train_ratio = 0.8
    recognizer = HMM(n_components=n_components, n_mfcc=n_mfcc)
    digit_features, test_digit_features = split_data(data_dir, recognizer, train_ratio)
    recognizer.train(digit_features)
    test_accuracy = recognizer.evaluate(test_digit_features)
    print(f"Test Accuracy on provided test set: {test_accuracy * 100:.2f}%")
    # # Evaluate on personal recordings (if available)
    # personal_audio_dir = "personal_recordings"
    # personal_test_digit_features = {i: [] for i in range(10)}
    # for filename in os.listdir(personal_audio_dir):
    #     if filename.endswith(".wav"):
    #         digit = int(filename.split("_")[0])
    #         file_path = os.path.join(personal_audio_dir, filename)
    #         mfcc_features = recognizer.load_and_process_audio(file_path)
    #         personal_test_digit_features[digit].append(mfcc_features)
    # personal_accuracy = recognizer.evaluate(personal_test_digit_features)
    # print(f"Recognition accuracy on personal recordings: {personal_accuracy * 100:.2f}%")

def generate_bitstream_dataset(num_sequences=100000, max_length=16, split_ratios=(0.8, 0.1, 0.1)):
    sequences = []
    labels = []
    for _ in range(num_sequences):
        length = np.random.randint(1, max_length + 1)
        sequence = np.random.randint(0, 2, length).tolist()
        count_of_ones = sum(sequence)
        sequences.append(sequence)
        labels.append(count_of_ones)
    sequences = np.array(sequences, dtype=object)
    labels = np.array(labels)
    train_size = int(num_sequences * split_ratios[0])
    val_size = int(num_sequences * split_ratios[1])
    X_train, X_temp, y_train, y_temp = train_test_split(sequences, labels, train_size=train_size, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    return X_train, y_train, X_val, y_val, X_test, y_test

def create_data_loader(sequences, labels, batch_size=64):
    sequences_padded = pad_sequence(
        [torch.tensor(seq, dtype=torch.float32) for seq in sequences], 
        batch_first=True
    )
    labels_tensor = torch.tensor(labels, dtype=torch.float32)
    dataset = TensorDataset(sequences_padded, labels_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def train_model(model, train_data, val_data, num_epochs=20, learning_rate=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        train_losses = []
        
        for sequences, counts in train_data:
            sequences = sequences.to(torch.float32).unsqueeze(-1).to(device)
            counts = counts.to(torch.float32).to(device)
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, counts)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        
        model.eval()
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for sequences, counts in val_data:
                sequences = sequences.to(torch.float32).unsqueeze(-1).to(device)
                counts = counts.to(torch.float32).to(device)
                
                outputs = model(sequences)
                val_predictions.extend(outputs.cpu().numpy())
                val_targets.extend(counts.cpu().numpy())
        
        mae = mean_absolute_error(val_targets, val_predictions)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {sum(train_losses)/len(train_losses):.4f}, Validation MAE: {mae:.4f}")

def evaluate_model(model, test_loader):
    model.eval()
    predictions = []
    targets = []

    with torch.no_grad():
        for sequences, counts in test_loader:
            sequences = sequences.to(torch.float32).unsqueeze(-1).to(device)
            counts = counts.to(torch.float32)
            
            outputs = model(sequences).cpu().squeeze()
            predictions.extend(outputs.numpy())
            targets.extend(counts.numpy())

    mae = mean_absolute_error(targets, predictions)
    print(f"Test MAE: {mae:.4f}")
    return mae

def generate_ood_dataset(length_range=(17, 32), num_samples=1000):
    ood_sequences = []
    ood_labels = []
    
    for length in range(length_range[0], length_range[1] + 1):
        for _ in range(num_samples):
            sequence = np.random.randint(0, 2, length).tolist()
            count_of_ones = sum(sequence)
            ood_sequences.append(sequence)
            ood_labels.append(count_of_ones)
    
    return ood_sequences, ood_labels

def create_ood_loader(sequences, labels, batch_size=32):
    sequences_tensor = [torch.tensor(seq, dtype=torch.float32) for seq in sequences]
    labels_tensor = torch.tensor(labels, dtype=torch.float32)

    # Create dataset
    dataset = list(zip(sequences_tensor, labels_tensor))

    # Define custom collate function to pad sequences
    def collate_fn(batch):
        sequences, labels = zip(*batch)
        sequences_padded = pad_sequence(sequences, batch_first=True)  # Pad sequences to the max length in the batch
        labels = torch.stack(labels)  # Stack labels
        return sequences_padded, labels

    return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)


def evaluate_ood_generalization(model, length_range=(1, 32), num_samples=1000):
    length_mae = []
    for length in range(length_range[0], length_range[1] + 1):
        sequences, labels = generate_ood_dataset(length_range=(length, length), num_samples=num_samples)
        ood_loader = create_ood_loader(sequences, labels)
        model.eval()
        predictions = []
        targets = []

        with torch.no_grad():
            for sequences, counts in ood_loader:
                sequences = sequences.unsqueeze(-1).to(device)
                outputs = model(sequences).cpu().squeeze()
                
                predictions.extend(outputs.numpy())
                targets.extend(counts.numpy())
        
        mae = mean_absolute_error(targets, predictions)
        length_mae.append(mae)
        print(f"Sequence Length {length}, MAE: {mae:.4f}")
    
    return length_mae

def plot_generalization_curve(length_mae, length_range=(1, 32)):
    lengths = list(range(length_range[0], length_range[1] + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(lengths, length_mae, marker='o', linestyle='-', color='b')
    plt.xlabel('Sequence Length')
    plt.ylabel('Mean Absolute Error (MAE)')
    plt.title('Generalization Performance of Model Across Sequence Lengths')
    plt.grid(True)
    plt.show()

def count_bits_rnn():
    X_train, y_train, X_val, y_val, X_test, y_test = generate_bitstream_dataset()
    train_loader = create_data_loader(X_train, y_train)
    val_loader = create_data_loader(X_val, y_val)
    test_loader = create_data_loader(X_test, y_test)
    model = BitCountingRNN().to('cuda' if torch.cuda.is_available() else 'cpu')
    train_model(model, train_loader, val_loader, num_epochs=20)
    test_mae = evaluate_model(model, test_loader)
    max_length = 16
    random_counts = np.random.randint(0, max_length + 1, size=len(y_test))
    baseline_mae = mean_absolute_error(y_test, random_counts)
    print(f"Random Baseline MAE: {baseline_mae:.4f}")
    # Evaluate generalization and plot results
    length_mae = evaluate_ood_generalization(model, length_range=(1, 32), num_samples=1000)
    plot_generalization_curve(length_mae, length_range=(1, 32))

def main():
    # kde_and_gmm_estimate()
    # generate_mfcc_features()
    # perform_hmm()
    count_bits_rnn()

if __name__ == "__main__":
    main()