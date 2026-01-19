from abc import ABC, abstractmethod
import torch.nn as nn


class ProteinEncoder(ABC, nn.Module):
    """Base class for protein structure encoders."""
    
    @abstractmethod
    def forward(self, h_V, edge_index, h_E, seq=None):
        """Encode protein graph to node features."""
        pass
    
    @abstractmethod
    def get_output_dim(self):
        """Return output feature dimension."""
        pass
