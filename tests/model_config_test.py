
from src.popeye.modeling.model_config import ModelConfig
from src.popeye.tokenization.bilingual_tokenizer import BilingualTokenizer

# Load the actual trained tokenizer
tokenizer = BilingualTokenizer()

# Build model configuration from tokenizer
config = ModelConfig.from_tokenizer(tokenizer)

print("Vocabulary size:", config.vocab_size)
print("PAD ID:", config.pad_id)
print("EOS ID:", config.eos_id)

print("\nTransformer configuration:")
print("Layers:", config.n_layers)
print("Embedding dimension:", config.embedding_dim)
print("Query heads:", config.n_heads)
print("KV heads:", config.n_kv_heads)
print("Head dimension:", config.d_k)
print("KV sharing factor:", config.n_rep)

print("\nFeedForward configuration:")
print("SwiGLU hidden dimension:", config.d_ff)

print("\nPositional encoding:")
print("RoPE theta:", config.rope_theta)

# Assertions
assert config.vocab_size == tokenizer.vocab_size
assert config.pad_id == tokenizer.pad_id
assert config.eos_id == tokenizer.eos_id

assert config.d_k == 64
assert config.n_rep == 3
assert config.kv_dim == 256
assert config.d_ff == 2048

assert config.n_heads % config.n_kv_heads == 0

print("\nModel configuration test passed!")
