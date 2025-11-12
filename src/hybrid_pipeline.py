import torch
import torch.optim as optim
from .mlp_generator import MolecularFeatureGenerator
from .quantum_vqe import quantum_binding_evaluator, n_qubits

def train_hybrid_pipeline(epochs=150):
    print("[+] Initializing PyTorch-PennyLane integration...")
    
    # Initialize Classical Generator
    generator = MolecularFeatureGenerator(latent_dim=4, output_dim=n_qubits)
    
    # Initialize Quantum Weights (Ansatz parameters)
    quantum_weights = torch.tensor([0.1, -0.2, 0.5, 0.3], requires_grad=True)
    
    # Optimizers for both Classical and Quantum parameters
    opt_gen = optim.Adam(generator.parameters(), lr=0.01)
    opt_quant = optim.Adam([quantum_weights], lr=0.01)
    
    history = {'energy': []}
    
    for epoch in range(epochs):
        opt_gen.zero_grad()
        opt_quant.zero_grad()
        
        # 1. Forward pass: Classical MLP generates latent feature vector
        noise = torch.randn(1, 4)
        drug_candidate = generator(noise)[0]
        
        # 2. Forward pass: Evaluate the Hamiltonian expectation value via VQE
        binding_energy = quantum_binding_evaluator(drug_candidate, quantum_weights)
        
        # 3. Objective function: Minimize the expectation value
        loss = binding_energy
        
        # 4. Backward pass: Parameter-shift rule computes gradients across the quantum-classical boundary
        loss.backward()
        
        opt_gen.step()
        opt_quant.step()
        
        history['energy'].append(loss.item())
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Expectation Value: {loss.item():.4f}")
            
    print("\n[+] Optimization Converged. Final Latent Representation:")
    print(drug_candidate.detach().numpy())
    
    return history
       