import torch
import matplotlib.pyplot as plt
import os
from src.hybrid_pipeline import train_hybrid_pipeline

if __name__ == "__main__":
    history = train_hybrid_pipeline(epochs=50)
    print(f"Final energy: {history['energy'][-1]:.4f}") 