
import torch

from src.popeye.modeling.feedforward import FeedForward
from src.popeye.modeling.model_config import ModelConfig


config = ModelConfig()

# Initialize FeedForward.
ffn = FeedForward(config)

# Generate sample input.
x = torch.randn(2, 4, config.embedding_dim)

# Forward pass.
output = ffn(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

# 1. Shape validation.
assert output.shape == x.shape

# 2. Hidden dimension validation.
assert ffn.gate_proj.out_features == 2048
assert ffn.up_proj.out_features == 2048
assert ffn.down_proj.in_features == 2048

# 3. Verify bias configuration.
assert ffn.gate_proj.bias is None
assert ffn.up_proj.bias is None
assert ffn.down_proj.bias is None

# 4. Numerical stability.
assert torch.isfinite(output).all()

# 5. Gradient validation.
loss = output.square().mean()
loss.backward()

for name, parameter in ffn.named_parameters():
    assert parameter.grad is not None, f"{name} has no gradient."
    assert torch.isfinite(parameter.grad).all()

print("Shape test: PASSED")
print("Hidden dimension test: PASSED")
print("Bias configuration test: PASSED")
print("Numerical test: PASSED")
print("Gradient test: PASSED")

print("\nSwiGLU FeedForward test passed!")
