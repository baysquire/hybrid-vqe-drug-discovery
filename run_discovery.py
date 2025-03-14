import torch
import matplotlib.pyplot as plt
import os
from src.hybrid_pipeline import train_hybrid_pipeline

def plot_energy_convergence(history, save_path="results/quantum_optimization.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(history['energy'], color='purple', linewidth=2)
    plt.axhline(y=-1.0, color='r', linestyle='--')
    plt.title('VQE Binding Energy')
    plt.xlabel('Epoch')
    plt.ylabel('Energy')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

if __name__ == "__main__":
    history = train_hybrid_pipeline(epochs=100)
    plot_energy_convergence(history)   