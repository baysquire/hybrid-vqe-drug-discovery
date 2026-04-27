# Variational Quantum-Classical Optimization for Molecular Feature Generation

This repository contains a prototype hybrid quantum-classical machine learning framework. The model optimizes a continuous latent representation of a molecular state by minimizing a quantum mechanical binding energy proxy evaluated via a Variational Quantum Eigensolver (VQE).

## Methodology

The architecture relies on a differentiable pipeline bridging a classical neural network and a parameterized quantum circuit.

1. **Classical Parameterization:** A multi-layer perceptron (MLP) parameterized in PyTorch generates a latent continuous vector $z \in \mathbb{R}^4$.
2. **Quantum Ansatz:** The vector $z$ maps to the rotation parameters of $R_y$ gates in a 4-qubit PennyLane quantum circuit. The circuit employs a strongly entangling ansatz (CNOT cascades and $R_x$ rotations).
3. **Hamiltonian Evaluation:** The circuit measures the expectation value of the Pauli-Z tensor product $\langle Z \otimes Z \otimes Z \otimes Z \rangle$, which serves as a simplified proxy for the ground-state binding energy.
4. **Gradient Descent:** The parameter-shift rule computes exact quantum gradients, allowing backpropagation through the quantum state vector back into the classical MLP, minimizing the expectation value toward the theoretical lower bound of -1.0.

## Requirements and Usage

Dependencies:
* `torch`
* `pennylane`
* `numpy`
* `matplotlib`

To execute the optimization loop:
```bash
pip install -r requirements.txt
python run_discovery.py
```
