import numpy as np
import matplotlib.pyplot as plt

class KDE:
    def __init__(self, kernel_type="gaussian", bandwidth=1.0):
        self.kernel_type = kernel_type
        self.bandwidth = bandwidth
        self.data = None
    
    def fit(self, data):
        self.X = data
        self.data = np.asarray(data)
    
    def kernel(self, u):
        if self.kernel_type == "box":
            return 0.5 * (np.abs(u) <= 1)
        elif self.kernel_type == "gaussian":
            return (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * u**2)
        elif self.kernel_type == "triangular":
            return np.maximum(1 - np.abs(u), 0)
        else:
            raise ValueError("Unknown kernel type")

    def predict(self, x):
        diff = self.X - x
        distances = np.linalg.norm(diff, axis=1)
        if self.kernel_type == 'gaussian':
            densities = np.exp(-0.5 * distances**2)
        elif self.kernel_type == 'box':
            densities = np.where(np.abs(diff).max(axis=1) <= 1, 1, 0)
        elif self.kernel_type == 'triangular':
            densities = np.where(np.abs(diff).max(axis=1) <= 1, 1 - np.abs(diff).max(axis=1), 0)
        else:
            raise ValueError("Unknown kernel type")
        return np.mean(densities)

    
    def visualize(self, data, grid_size=100):
        grid_size = int(grid_size)
        x_min, x_max = data[:, 0].min() - 1, data[:, 0].max() + 1
        y_min, y_max = data[:, 1].min() - 1, data[:, 1].max() + 1
        x_grid = np.linspace(x_min, x_max, grid_size)
        y_grid = np.linspace(y_min, y_max, grid_size)
        xx, yy = np.meshgrid(x_grid, y_grid)
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        densities = np.array([self.predict(point) for point in grid_points]) 
        densities = densities.reshape((grid_size, grid_size))
        
        plt.figure(figsize=(8, 8))
        plt.contourf(xx, yy, densities, cmap="viridis", levels=30)
        # plt.scatter(data[:, 0], data[:, 1], s=5, alpha=0.6, color="blue")
        plt.title("KDE Density Estimate")
        plt.xlabel("X-axis")
        plt.ylabel("Y-axis")
        plt.colorbar(label="Density")
        plt.axis("equal")
        plt.savefig("figures/kde_density_plot.png")
        plt.show()
