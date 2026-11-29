
import torch

from src.popeye.modeling.model_config import ModelConfig
from src.popeye.modeling.rope import RotaryEmbedding


config = ModelConfig()
rope = RotaryEmbedding(config)

# Q has 12 heads; K has 4 KV heads.
q = torch.randn(2, 12, 4, config.d_k)
k = torch.randn(2, 4, 4, config.d_k)

# Forward pass.
q_rot, k_rot = rope(q, k)

print("Q input:", q.shape)
print("K input:", k.shape)

print("Q output:", q_rot.shape)
print("K output:", k_rot.shape)

# 1. Shape validation.
assert q_rot.shape == q.shape
assert k_rot.shape == k.shape

# 2. Numerical stability.
assert torch.isfinite(q_rot).all()
assert torch.isfinite(k_rot).all()

# 3. Rotation preserves vector magnitude.
torch.testing.assert_close(
    q_rot.float().norm(dim=-1),
    q.float().norm(dim=-1),
    rtol=1e-5,
    atol=1e-5
)

# 4. KV-cache position consistency.
q_full = torch.randn(2, 12, 6, config.d_k)
k_full = torch.randn(2, 4, 6, config.d_k)

q_full_rot, k_full_rot = rope(q_full, k_full)

q_first, k_first = rope(
    q_full[:, :, :3, :],
    k_full[:, :, :3, :],
    position_offset=0
)

q_second, k_second = rope(
    q_full[:, :, 3:, :],
    k_full[:, :, 3:, :],
    position_offset=3
)

torch.testing.assert_close(
    torch.cat([q_first, q_second], dim=2),
    q_full_rot
)

torch.testing.assert_close(
    torch.cat([k_first, k_second], dim=2),
    k_full_rot
)

# 5. Gradient test.
q_grad = q.clone().requires_grad_(True)
k_grad = k.clone().requires_grad_(True)

q_out, k_out = rope(q_grad, k_grad)

(q_out.mean() + k_out.mean()).backward()

assert q_grad.grad is not None
assert k_grad.grad is not None

# 6. BF16 compatibility.
q_bf16 = q.to(torch.bfloat16)
k_bf16 = k.to(torch.bfloat16)

q_bf16_out, k_bf16_out = rope(q_bf16, k_bf16)

assert q_bf16_out.dtype == torch.bfloat16
assert k_bf16_out.dtype == torch.bfloat16

print("Shape test: PASSED")
print("Numerical test: PASSED")
print("Magnitude preservation: PASSED")
print("KV-cache position test: PASSED")
print("Gradient test: PASSED")
print("BF16 test: PASSED")

print("\nRoPE test passed!")
