import torch
import torch.nn as nn

class DrugGenerator(nn.Module):
    """
    Parameterized classical neural network (MLP) for continuous latent representation generation.
    Outputs a feature vector serving as the quantum embedding phase angles.
    """
    def __init__(self, latent_dim=4, output_dim=4):
        super(DrugGenerator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim),
            nn.Sigmoid() # Bound features between 0 and 1 for Quantum angle embedding
        )

    def forward(self, z):
        # z is a random noise vector
        return self.net(z)
