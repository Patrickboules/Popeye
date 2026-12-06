
import torch

from src.popeye.modeling.attention import MultiHeadAttention
from src.popeye.modeling.feedforward import FeedForward
from src.popeye.modeling.model_config import ModelConfig
from src.popeye.modeling.rms_norm import RMSNorm
from src.popeye.modeling.transformer_block import TransformerBlock


torch.manual_seed(42)

# Initialize configuration and Transformer block.
config = ModelConfig()

block = TransformerBlock(config)
block.eval()

# Generate sample input.
x = torch.randn(
    2,
    6,
    config.embedding_dim
)

# =====================================================
# 1. Normal forward pass
# =====================================================

output, cache = block(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

assert output.shape == x.shape
assert cache is None
assert torch.isfinite(output).all()

print("Forward pass: PASSED")


# =====================================================
# 2. Verify architecture components
# =====================================================

assert isinstance(block.attention_norm, RMSNorm)
assert isinstance(block.attention, MultiHeadAttention)
assert isinstance(block.ffn_norm, RMSNorm)
assert isinstance(block.feed_forward, FeedForward)

print("Architecture components: PASSED")


# =====================================================
# 3. Test KV caching
# =====================================================

first_output, cache = block(
    x[:, :3, :],
    use_cache=True
)

assert cache[0].shape == (2, 4, 3, 64)
assert cache[1].shape == (2, 4, 3, 64)

second_output, updated_cache = block(
    x[:, 3:, :],
    kv_cache=cache,
    use_cache=True
)

assert second_output.shape == (2, 3, 768)

assert updated_cache[0].shape == (2, 4, 6, 64)
assert updated_cache[1].shape == (2, 4, 6, 64)

print("KV cache: PASSED")


# =====================================================
# 4. Compare full and cached execution
# =====================================================

cached_output = torch.cat(
    [first_output, second_output],
    dim=1
)

torch.testing.assert_close(
    output,
    cached_output,
    rtol=1e-4,
    atol=1e-5
)

print("Full/cached equivalence: PASSED")


# =====================================================
# 5. Test gradient propagation
# =====================================================

block.train()

x_grad = torch.randn(
    2,
    4,
    config.embedding_dim,
    requires_grad=True
)

grad_output, _ = block(x_grad)

loss = grad_output.square().mean()

loss.backward()

# Verify input gradients.
assert x_grad.grad is not None
assert torch.isfinite(x_grad.grad).all()

# Verify parameter gradients.
for name, parameter in block.named_parameters():

    assert parameter.grad is not None, (
        f"{name} has no gradient."
    )

    assert torch.isfinite(parameter.grad).all(), (
        f"{name} has non-finite gradients."
    )

print("Gradient test: PASSED")


# =====================================================
# 6. BF16 compatibility test
# =====================================================

block.eval()

# IMPORTANT:
# Explicitly convert the input to BF16.
x_bf16 = x.to(torch.bfloat16)

with torch.autocast(
    device_type="cpu",
    dtype=torch.bfloat16
):

    bf16_output, _ = block(x_bf16)

print("BF16 input dtype:", x_bf16.dtype)
print("BF16 output dtype:", bf16_output.dtype)

assert bf16_output.dtype == torch.bfloat16

assert bf16_output.shape == x_bf16.shape

assert torch.isfinite(bf16_output).all()

print("BF16 output dtype: PASSED")
print("BF16 numerical stability: PASSED")


# =====================================================
# 7. Mixed precision test (FP32 input + BF16 autocast)
# =====================================================

with torch.autocast(
    device_type="cpu",
    dtype=torch.bfloat16
):

    mixed_output, _ = block(x)

assert mixed_output.shape == x.shape

assert torch.isfinite(mixed_output).all()

print("Mixed precision test: PASSED")
print("Mixed output dtype:", mixed_output.dtype)


# =====================================================
# FINAL RESULT
# =====================================================

print("\n========================================")
print("ALL TRANSFORMER BLOCK TESTS PASSED!")
print("========================================")
