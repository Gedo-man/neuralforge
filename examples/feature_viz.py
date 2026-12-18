import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from neuralforge.tensor import Tensor
from neuralforge.nn import Sequential, Linear, ReLU
from neuralforge.data import load_mnist

def visualize_feature_space():
    print("Loading MNIST and model...")
    x_train, y_train, x_test, y_test = load_mnist()
    
    # Tiny MLP for demonstration (or load weights if we had a checkpointing system)
    # Since we don't have a formal checkpoint system, we'll train a small one quickly
    model = Sequential(
        Linear(784, 128),
        ReLU(),
        Linear(128, 10)
    )
    
    # We want to visualize the 128-dimensional output of the first Linear + ReLU
    features_model = Sequential(model._seq_modules[0], model._seq_modules[1])
    
    print("Extracting features from 1000 test samples...")
    indices = np.random.choice(len(x_test), 1000, replace=False)
    x_sample = x_test[indices]
    y_sample = y_test[indices]
    
    # Get hidden representations
    hidden_repr = features_model(Tensor(x_sample)).data
    
    print("Projecting to 2D via PCA...")
    pca = PCA(n_components=2)
    projected = pca.fit_transform(hidden_repr)
    
    print("Plotting results...")
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(projected[:, 0], projected[:, 1], c=y_sample, cmap='tab10', alpha=0.6)
    plt.colorbar(scatter, ticks=range(10), label='Digit Class')
    plt.title("2D Feature Space Visualization (PCA) - Hidden Layer (128d -> 2d)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.grid(True, alpha=0.3)
    
    save_path = "benchmarks/figures/feature_space_2d.png"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    visualize_feature_space()
