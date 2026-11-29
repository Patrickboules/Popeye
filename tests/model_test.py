
import torch

from src.popeye.modeling.model import PopeyeForCausalLM
from src.popeye.modeling.model_config import ModelConfig


torch.manual_seed(42)

# =====================================================
# 1. Initialize model using actual tokenizer settings
# =====================================================

config = ModelConfig.from_tokenizer()

model = PopeyeForCausalLM(config)

model.eval()

print("Vocabulary:", config.vocab_size)
print("Layers:", config.n_layers)
print("Embedding dimension:", config.embedding_dim)
print("Query heads:", config.n_heads)
print("KV heads:", config.n_kv_heads)
print("PAD ID:", config.pad_id)
print("EOS ID:", config.eos_id)

# =====================================================
# 2. Test normal forward pass
# =====================================================

input_ids = torch.randint(
    2,
    config.vocab_size,
    (2, 6),
    dtype=torch.long
)

output = model(input_ids)

print("\nInput shape:", input_ids.shape)
print("Logits shape:", output.logits.shape)

assert output.logits.shape == (
    2,
    6,
    config.vocab_size
)

assert output.loss is None
assert output.kv_caches is None

assert torch.isfinite(output.logits).all()

print("Forward pass: PASSED")


# =====================================================
# 3. Test Transformer layer count
# =====================================================

assert len(model.layers) == config.n_layers

assert model.num_parameters() > 0

print("Transformer layer count: PASSED")
print(
    "Total parameters:",
    f"{model.num_parameters():,}"
)


# =====================================================
# 4. Test LM Head
# =====================================================

assert model.lm_head.in_features == config.embedding_dim

assert model.lm_head.out_features == config.vocab_size

assert model.lm_head.bias is None

print("LM Head test: PASSED")


# =====================================================
# 5. Test KV caching
# =====================================================

first_output = model(
    input_ids[:, :3],
    use_cache=True
)

assert len(first_output.kv_caches) == config.n_layers

for key, value in first_output.kv_caches:

    assert key.shape == (2, 4, 3, 64)
    assert value.shape == (2, 4, 3, 64)

second_output = model(
    input_ids[:, 3:],
    kv_caches=first_output.kv_caches,
    use_cache=True
)

assert second_output.logits.shape == (2, 3, config.vocab_size)

for key, value in second_output.kv_caches:

    assert key.shape == (2, 4, 6, 64)
    assert value.shape == (2, 4, 6, 64)

print("KV cache test: PASSED")


# =====================================================
# 6. Full vs cached equivalence
# =====================================================

cached_logits = torch.cat(
    [
        first_output.logits,
        second_output.logits
    ],
    dim=1
)

torch.testing.assert_close(
    output.logits,
    cached_logits,
    rtol=1e-4,
    atol=1e-5
)

print("Full/cached equivalence: PASSED")


# =====================================================
# 7. Test causal language modeling loss
# =====================================================

model.train()

train_ids = torch.randint(
    2,
    config.vocab_size,
    (2, 6),
    dtype=torch.long
)

# Add padding at the end of one sequence.
train_ids[0, -1] = config.pad_id

train_output = model(
    train_ids,
    labels=train_ids
)

assert train_output.loss is not None

assert train_output.loss.ndim == 0

assert torch.isfinite(train_output.loss)

print("Training loss:", train_output.loss.item())

print("Causal language modeling loss: PASSED")


# =====================================================
# 8. Test gradient propagation
# =====================================================

model.zero_grad(set_to_none=True)

train_output.loss.backward()

for name, parameter in model.named_parameters():

    assert parameter.grad is not None, (
        f"Missing gradient: {name}"
    )

    assert torch.isfinite(parameter.grad).all(), (
        f"Non-finite gradient: {name}"
    )

print("Gradient propagation: PASSED")


# =====================================================
# 9. Test BF16 mixed precision
# =====================================================

model.eval()

with torch.autocast(
    device_type="cpu",
    dtype=torch.bfloat16
):

    bf16_output = model(input_ids)

assert bf16_output.logits.shape == (
    2,
    6,
    config.vocab_size
)

assert torch.isfinite(bf16_output.logits).all()

print("BF16 mixed precision: PASSED")


# =====================================================
# FINAL RESULT
# =====================================================

print("\n==========================================")
print("ALL COMPLETE MODEL TESTS PASSED!")
print("==========================================")
