import os
import matplotlib.pyplot as plt
from src.hybrid_pipeline import train_hybrid_pipeline

def plot_energy_convergence(history):
    os.makedirs('results', exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    plt.plot(history['energy'], color='purple', linewidth=2, label='VQE Binding Energy')
    plt.axhline(y=-1.0, color='r', linestyle='--', label='Theoretical Minimum (Perfect Binding)')
    
    plt.title("Quantum VQE Binding Energy Optimization")
    plt.xlabel("Training Epochs (Hybrid Backpropagation)")
    plt.ylabel("Binding Energy (Expectation Value)")
    plt.legend()
    plt.grid(True)
    
    save_path = "results/quantum_optimization.png"
    plt.savefig(save_path, dpi=300)
    print(f"Plot saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    print("="*50)
    print(" VQE Optimization Simulation (Hybrid Pipeline)")
    print("="*50)
    
    # Run the hybrid AI-Quantum training loop
    history = train_hybrid_pipeline(epochs=150)
    
    # Visualize the quantum optimization convergence
    plot_energy_convergence(history)
