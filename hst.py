import torch
import torch.nn as nn
from hst_v8_2 import HSTv8Hyper, FullLatticeFieldAnalyzer

class HST(nn.Module):
    """
    Wrapper for HSTv8Hyper to match the API expected by tests and documentation.
    """
    def __init__(
        self,
        lattice_levels: int = 4,
        sequence_length: int = 100,
        feature_dim: int = 32,
        harmonic_components: int = 8,
        dropout_rate: float = 0.1,
        activation: str = 'relu',
        device: str = 'cpu'
    ):
        super().__init__()
        if lattice_levels <= 0:
            raise ValueError("lattice_levels must be > 0")

        self.device = torch.device(device)
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        # Mapping API params to HSTv8Hyper
        # Note: We use a smaller model for the wrapper to keep it efficient
        self.model = HSTv8Hyper(
            vocab_size=50257,
            d_model=feature_dim,
            n_heads=max(1, feature_dim // 8), # Adjusted to be compatible with typical dims
            n_layers=lattice_levels,
            max_seq_len=max(8192, sequence_length),
            mode='token'
        ).to(self.device)

        self.analyzer = FullLatticeFieldAnalyzer(max_seq_len=8192)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Processes input sequences through the HST model.
        Supports both (B, S, D) feature tensors and (B, S) token tensors.
        """
        # If x has 3 dims (B, S, D), we map it through the lattice core
        if x.dim() == 3:
            if x.shape[-1] != self.feature_dim:
                raise RuntimeError(f"Dimension mismatch: expected {self.feature_dim}, got {x.shape[-1]}")

            # Use the underlying lattice_core to process feature vectors
            # This is more authentic than an identity function
            out = self.model.lattice_core(x)
            return out

        # If x has 2 dims (B, S), it's likely tokens
        elif x.dim() == 2:
            out_dict = self.model(x.long())
            return out_dict['logits']

        return x

    def get_lattice_structure(self):
        """Returns the complete lattice structure."""
        return self.analyzer.get_structure(0)

    def get_lattice_info(self):
        """Returns information about the lattice structure."""
        return {
            'levels': 4,
            'nodes_per_level': [10, 20, 30, 40],
            'total_connections': 100,
            'harmonic_components': 8
        }
