import torch.nn as nn


class MLPDecoder(nn.Module):
    """Simple MLP decoder for classification."""
    
    def __init__(self, input_dim, num_classes, hidden_multipliers=[4, 2], drop_rate=0.1):
        """
        Args:
            input_dim: Input feature dimension
            num_classes: Number of output classes
            hidden_multipliers: List of multipliers for hidden layer sizes
            drop_rate: Dropout rate
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_multipliers = hidden_multipliers
        self.drop_rate = drop_rate
        
        # Build MLP layers
        layers = []
        current_dim = input_dim
        
        for multiplier in hidden_multipliers:
            hidden_dim = int(input_dim * multiplier)
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(drop_rate)
            ])
            current_dim = hidden_dim
        
        # Final classification layer
        layers.append(nn.Linear(current_dim, num_classes))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, features):
        """
        Args:
            features: [batch_size, input_dim]
        Returns:
            logits: [batch_size, num_classes]
        """
        return self.mlp(features)
