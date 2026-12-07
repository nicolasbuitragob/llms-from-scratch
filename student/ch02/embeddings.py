"""Chapter 2.7 to 2.8: token and positional embeddings.

Tensor flow:
    token_ids   (B, T)
       ├── token_emb(token_ids)       -> (B, T, D)
       └── pos_emb(0 .. T-1)          -> (T, D)
                    │
                    ▼  add (broadcasts across B)
    gpt_input   (B, T, D)
"""

import torch
from torch import nn


class InputEmbeddings(nn.Module):
    """Turn a batch of token IDs into GPT input embeddings."""

    def __init__(self, vocab_size: int, embedding_dim: int, context_length: int) -> None:
        super().__init__()
        
        self.context_length = context_length
        self.token_emb = nn.Embedding(vocab_size, embedding_dim)
        self.pos_emb = nn.Embedding(context_length, embedding_dim)
        

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # TODO:
        # 1. Read sequence length T from token_ids and raise ValueError if T > context_length.
        if token_ids.shape[1] > self.context_length:
            raise ValueError(f"Sequence length {token_ids.shape[1]} is greater than context length {self.context_length}")
        
        # 2. Look up token embeddings with self.token_emb.
        token_embedding: torch.Tensor = self.token_emb(token_ids)
        
        # 3. Look up position embeddings for positions 0 .. T-1 with self.pos_emb.
        position_embedding: torch.Tensor = self.pos_emb(torch.arange(token_ids.shape[1]))
        # 4. Return token_embeddings + position_embeddings.
        return token_embedding + position_embedding
