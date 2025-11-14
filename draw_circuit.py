"""
Visual diagram of the quantum circuit used in the VQE pipeline.
"""
import pennylane as qml
import torch
import matplotlib.pyplot as plt
import os
from src.quantum_vqe import quantum_binding_evaluator, n_qubits


def draw_circuit():
    """Draw the quantum circuit and save diagrams."""
    os.makedirs('results', exist_ok=True)

    # Sample inputs for circuit drawing
    drug_features = torch.tensor([0.5, 0.3, 0.7, 0.2])
    weights = torch.tensor([0.1, -0.2, 0.5, 0.3])

    # Text-based circuit diagram
    text_drawing = qml.draw(quantum_binding_evaluator)(drug_features, weights)
    print("Quantum Circuit Diagram:")
    print(text_drawing)

    with open('results/circuit_diagram.txt', 'w', encoding='utf-8') as f:
        f.write("Quantum Binding Evaluator Circuit\n")
        f.write("=" * 50 + "\n\n")
        f.write(text_drawing)

    print("\nText diagram saved to results/circuit_diagram.txt")

    # Matplotlib rendering
    fig, ax = qml.draw_mpl(quantum_binding_evaluator)(drug_features, weights)
    fig.savefig('results/circuit_diagram.png', dpi=300, bbox_inches='tight')
    print("Visual diagram saved to results/circuit_diagram.png")
    plt.close()


if __name__ == "__main__":
    draw_circuit()
  