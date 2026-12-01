
import torch

from src.popeye.modeling.attention import MultiHeadAttention
from src.popeye.modeling.model_config import ModelConfig


torch.manual_seed(42)

config = ModelConfig()

attention = MultiHeadAttention(config)
attention.eval()

# Sample input.
x = torch.randn(2, 6, config.embedding_dim)

# 1. Normal forward pass.
output, cache = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

assert output.shape == x.shape
assert cache is None

# 2. Verify GQA projection dimensions.
assert attention.q_proj.out_features == 768
assert attention.k_proj.out_features == 256
assert attention.v_proj.out_features == 256

assert attention.q_proj.bias is None
assert attention.k_proj.bias is None
assert attention.v_proj.bias is None
assert attention.o_proj.bias is None

print("GQA projection test: PASSED")

# 3. Test KV caching.
first_output, cache = attention(
    x[:, :3, :],
    use_cache=True
)

assert cache[0].shape == (2, 4, 3, 64)
assert cache[1].shape == (2, 4, 3, 64)

second_output, updated_cache = attention(
    x[:, 3:, :],
    kv_cache=cache,
    use_cache=True
)

assert second_output.shape == (2, 3, 768)
assert updated_cache[0].shape == (2, 4, 6, 64)

print("KV cache test: PASSED")

# 4. Compare full attention with cached attention.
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

print("Cached/full attention equivalence: PASSED")

# 5. Test single-token generation.
token_output, token_cache = attention(
    x[:, :1, :],
    use_cache=True
)

next_output, token_cache = attention(
    x[:, 1:2, :],
    kv_cache=token_cache,
    use_cache=True
)

assert next_output.shape == (2, 1, 768)
assert token_cache[0].shape == (2, 4, 2, 64)

print("Single-token generation test: PASSED")

# 6. Test gradients.
attention.train()

x_grad = torch.randn(
    2, 4, config.embedding_dim,
    requires_grad=True
)

grad_output, _ = attention(x_grad)

loss = grad_output.square().mean()
loss.backward()

assert x_grad.grad is not None

for name, parameter in attention.named_parameters():
    assert parameter.grad is not None, f"{name} has no gradient."
    assert torch.isfinite(parameter.grad).all()

print("Gradient test: PASSED")

# 7. Test BF16 autocast.
attention.eval()

with torch.autocast(
    device_type="cpu",
    dtype=torch.bfloat16
):
    bf16_output, _ = attention(x)

assert bf16_output.dtype == torch.bfloat16
assert torch.isfinite(bf16_output).all()

print("BF16 test: PASSED")

print("\nGQA Attention test passed!")
