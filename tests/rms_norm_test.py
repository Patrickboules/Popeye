
import torch

from src.popeye.modeling.model_config import ModelConfig
from src.popeye.modeling.rms_norm import RMSNorm


config = ModelConfig()

# Initialize RMSNorm
norm = RMSNorm(
    dim=config.embedding_dim,
    eps=config.norm_eps
)

# Generate sample input
x = torch.randn(2, 4, config.embedding_dim)

# Forward pass
output = norm(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

# Verify dimensions
assert output.shape == x.shape

# Verify learnable parameters
assert norm.weight.shape == (config.embedding_dim,)

# Verify normalization produces finite values
assert torch.isfinite(output).all()

# Verify gradients
loss = output.square().mean()
loss.backward()

assert norm.weight.grad is not None
assert torch.isfinite(norm.weight.grad).all()

# Test BF16 compatibility
x_bf16 = x.to(torch.bfloat16)
output_bf16 = norm(x_bf16)

assert output_bf16.dtype == torch.bfloat16
assert output_bf16.shape == x_bf16.shape

print("Gradient test: PASSED")
print("BF16 test: PASSED")
print("RMSNorm test passed!")
