
import torch

from src.popeye.inference.generation import generate
from src.popeye.modeling.model import PopeyeForCausalLM
from src.popeye.modeling.model_config import ModelConfig


torch.manual_seed(42)

# =====================================================
# 1. Initialize model
# =====================================================

config = ModelConfig.from_tokenizer()

model = PopeyeForCausalLM(config)

model.eval()

prompt = torch.randint(
    2,
    config.vocab_size,
    (2, 4),
    dtype=torch.long
)

print("Prompt shape:", prompt.shape)


# =====================================================
# 2. Greedy generation
# =====================================================

generated = generate(
    model=model,
    input_ids=prompt,
    max_new_tokens=3,
    do_sample=False,
    stop_on_eos=False
)

assert generated.shape == (2, 7)

assert torch.equal(
    generated[:, :4],
    prompt
)

print("Greedy generation: PASSED")


# =====================================================
# 3. Sampling generation
# =====================================================

sampled = generate(
    model=model,
    input_ids=prompt,
    max_new_tokens=3,
    do_sample=True,
    temperature=0.8,
    top_k=40,
    top_p=0.9,
    stop_on_eos=False
)

assert sampled.shape == (2, 7)

assert torch.equal(
    sampled[:, :4],
    prompt
)

print("Top-K / Top-P sampling: PASSED")


# =====================================================
# 4. Zero-token generation
# =====================================================

unchanged = generate(
    model=model,
    input_ids=prompt,
    max_new_tokens=0
)

assert torch.equal(unchanged, prompt)

print("Zero-token generation: PASSED")


# =====================================================
# 5. EOS stopping
# =====================================================

# Force every output logit to zero.
# Greedy decoding will select token ID 0.
# Our tokenizer has EOS ID 0.

with torch.no_grad():
    model.lm_head.weight.zero_()

eos_output = generate(
    model=model,
    input_ids=prompt[:1],
    max_new_tokens=5,
    do_sample=False,
    stop_on_eos=True
)

assert eos_output.shape == (1, 5)

assert eos_output[0, -1].item() == config.eos_id

print("EOS stopping: PASSED")


# =====================================================
# 6. Model state restoration
# =====================================================

model.train()

_ = generate(
    model=model,
    input_ids=prompt[:1],
    max_new_tokens=1,
    do_sample=False,
    stop_on_eos=False
)

assert model.training is True

model.eval()

print("Model state restoration: PASSED")


# =====================================================
# 7. Context length validation
# =====================================================

try:

    generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=config.context_size,
        do_sample=False
    )

    raise AssertionError(
        "Expected context length validation to fail."
    )

except ValueError as error:

    assert "context_size" in str(error)

print("Context length validation: PASSED")


# =====================================================
# 8. Invalid sampling parameter validation
# =====================================================

try:

    generate(
        model=model,
        input_ids=prompt,
        max_new_tokens=2,
        temperature=0,
        do_sample=True
    )

    raise AssertionError(
        "Expected temperature validation to fail."
    )

except ValueError:

    pass

print("Sampling parameter validation: PASSED")


# =====================================================
# FINAL RESULT
# =====================================================

print("\n========================================")
print("ALL GENERATION TESTS PASSED!")
print("========================================")
