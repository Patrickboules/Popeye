import torch

from src.popeye.modeling.embeddings import Embeddings
from src.popeye.modeling.model_config import ModelConfig

config = ModelConfig()

embedding = Embeddings(config)

token_ids = torch.randint(
    0,
    config.vocab_size,
    (2, 4)
)

output = embedding(token_ids)

print("Input shape:", token_ids.shape)
print("Output shape:", output.shape)

assert output.shape == (2, 4, config.embedding_dim)

print("Embeddings test passed!")
