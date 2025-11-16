# Variational Quantum-Classical Optimization for Molecular Feature Generation

[![DOI](https://img.shields.io/badge/DOI-10.5281/zenodo.19897386-blue.svg)](https://doi.org/10.5281/zenodo.19897386)

This repository contains a prototype hybrid quantum-classical machine learning framework. The model optimizes a continuous latent representation of a molecular state by minimizing a quantum mechanical binding energy proxy evaluated via a Variational Quantum Eigensolver (VQE).

## Architecture

The pipeline bridges a classical neural network and a parameterized quantum circuit through a fully differentiable interface:

```
┌───────────────────────────────────────────────────────────────┐
│              Hybrid Quantum-Classical Pipeline                 │
│                                                               │
│  Input: z ~ N(0,1) ∈ R⁴  (stochastic noise)                  │
│      │                                                        │
│      ▼                                                        │
│  ┌───────────────────────────────────┐                        │
│  │  Classical MLP (PyTorch)          │                        │
│  │  [4] → [16] → [32] → [4]         │                        │
│  │  Activations: ReLU, Sigmoid       │                        │
│  └──────────────┬────────────────────┘                        │
│                 │                                             │
│                 ▼                                             │
│          Drug Features f ∈ [0,1]⁴                             │
│                 │                                             │
│  ┌──────────────▼────────────────────┐                        │
│  │  Quantum Circuit (PennyLane)      │                        │
│  │                                    │                        │
│  │  ┌──────────────────────────────┐ │                        │
│  │  │ State Prep: Ry(fᵢ·π) on     │ │                        │
│  │  │ each of 4 qubits             │ │                        │
│  │  └──────────────────────────────┘ │                        │
│  │  ┌──────────────────────────────┐ │                        │
│  │  │ Entangling Layer:            │ │                        │
│  │  │ CNOT cascade (0→1→2→3→0)    │ │                        │
│  │  └──────────────────────────────┘ │                        │
│  │  ┌──────────────────────────────┐ │                        │
│  │  │ Variational Layer:           │ │                        │
│  │  │ Rx(wᵢ) trainable rotations  │ │                        │
│  │  └──────────────────────────────┘ │                        │
│  │                                    │                        │
│  │  Measurement: ⟨Z⊗Z⊗Z⊗Z⟩          │                        │
│  └──────────────┬────────────────────┘                        │
│                 │                                             │
│                 ▼                                             │
│     Binding Energy (expectation value)                        │
│                 │                                             │
│                 ▼                                             │
│     Minimize via Adam + Parameter-Shift Rule                  │
│     Theoretical minimum: -1.0                                 │
└───────────────────────────────────────────────────────────────┘
```

### Quantum Circuit Diagram

![4-Qubit Quantum Binding Evaluator](results/circuit_diagram.png)

*The architecture includes Pauli-Y state preparation based on the classical features, a CNOT entangling ring, and Pauli-X variational rotations.*

---

## Methodology

### 1. Classical Parameterization
A multi-layer perceptron (MLP) parameterized in PyTorch generates a latent continuous vector $z \in \mathbb{R}^4$. The MLP maps stochastic noise to a bounded feature space via a Sigmoid output, ensuring all features lie in $[0, 1]$ for valid quantum angle embedding.

### 2. Quantum Ansatz
The vector $z$ maps to the rotation parameters of $R_y$ gates in a 4-qubit PennyLane quantum circuit. The circuit employs a strongly entangling ansatz:
- **State preparation:** $R_y(f_i \cdot \pi)$ on each qubit $i$
- **Entanglement:** CNOT cascade $(0 \to 1 \to 2 \to 3 \to 0)$
- **Variational rotations:** $R_x(w_i)$ with trainable weights $w_i$

### 3. Hamiltonian Evaluation
The circuit measures the expectation value of the Pauli-Z tensor product:

$$E = \langle Z \otimes Z \otimes Z \otimes Z \rangle$$

This serves as a simplified proxy for the ground-state binding energy of a molecular system. Lower energy corresponds to stronger binding affinity to a target bacterial protein.

### 4. Gradient Descent
The parameter-shift rule computes exact quantum gradients, allowing backpropagation through the quantum state vector back into the classical MLP. Both the MLP parameters and the quantum circuit weights are jointly optimized via separate Adam optimizers, minimizing the expectation value toward the theoretical lower bound of $-1.0$.

## Training Configuration

| Parameter | Value |
|---|---|
| Latent dimension | 4 |
| Number of qubits | 4 |
| Classical optimizer | Adam (lr=0.01) |
| Quantum optimizer | Adam (lr=0.01) |
| Training epochs | 150 |
| Quantum backend | `default.qubit` (PennyLane) |
| Target energy | -1.0 (theoretical minimum) |

## Results

The joint optimization successfully drives the Hamiltonian expectation value to the theoretical minimum of **-1.0** within 150 epochs, confirming that the hybrid pipeline correctly learns the optimal quantum state preparation.

| Metric | Value |
|---|---|
| Final expectation value | **-1.0000** |
| Theoretical minimum | -1.0 |
| Convergence epoch | ~40 |

![Quantum Optimization Convergence](results/quantum_optimization.png)

*The expectation value of the proxy Hamiltonian converges rapidly to the theoretical minimum, validating the end-to-end differentiable quantum-classical pipeline.*

---

## Scope and Limitations

> **Note:** This is a proof-of-concept prototype demonstrating the feasibility of end-to-end differentiable quantum-classical pipelines for molecular optimization. The current implementation uses:
> - A simplified 4-qubit system (real molecular Hamiltonians require significantly more qubits)
> - A Pauli-Z tensor product as a proxy Hamiltonian (not a real molecular Hamiltonian)
> - Random noise inputs (not actual molecular descriptors)
> 
> Future work will integrate real molecular data (via RDKit/SMILES representations) and more expressive quantum ansätze.

## Requirements and Usage

Dependencies:
* `torch>=2.0.0`
* `pennylane>=0.33.0`
* `numpy>=1.24.0`
* `matplotlib>=3.7.0`

To execute the optimization loop:
```bash
pip install -r requirements.txt
python run_discovery.py
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you use this work, please cite:
```bibtex
@software{sojobi2026vqe,
  author = {Sojobi, Abiodun},
  title = {Variational Quantum-Classical Optimization for Molecular Feature Generation},
  year = {2026},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.19897386},
  url = {https://doi.org/10.5281/zenodo.19897386}
}
```
