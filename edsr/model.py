"""PyTorch multiple linear regression model with safetensors serialization."""

from pathlib import Path

from beartype import beartype
from jaxtyping import Float, jaxtyped
from safetensors.torch import load_file, save_file
from torch import Tensor, nn


class MultipleLinearRegression(nn.Module):
    """Simple multiple linear regression model: y_hat = Xw + b."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be at least 1.")
        self.in_features = in_features
        self.linear = nn.Linear(in_features, 1)

    @jaxtyped(typechecker=beartype)
    def forward(
        self, x: Float[Tensor, "batch in_features"]
    ) -> Float[Tensor, "batch 1"]:
        """Run a forward pass over a batch of feature vectors."""
        return self.linear(x)

    def save_weights(self, path: Path) -> Path:
        """Save model parameters in safetensors format."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in self.state_dict().items()
        }
        save_file(tensors, str(path))
        return path

    def load_weights(self, path: Path) -> None:
        """Load model parameters from a safetensors file."""
        tensors = load_file(str(path))
        self.load_state_dict(tensors)
