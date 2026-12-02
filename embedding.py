

import torch
import torch.nn as nn

# Step 1: Model configuration
vocab_size = 11
embedding_dim = 4
block_size = 8

# Step 2: Create token embedding
token_embedding = nn.Embedding(
    vocab_size,
    embedding_dim
)

# Step 3: Create positional embedding
position_embedding = nn.Embedding(
    block_size,
    embedding_dim
)

# Step 4: Input tokens
token_ids = torch.tensor([1, 3, 4, 2])

# Step 5: Get token embeddings
token_vectors = token_embedding(token_ids)

# Step 6: Get positions
positions = torch.arange(len(token_ids))

# Step 7: Get positional embeddings
position_vectors = position_embedding(positions)

# Step 8: Combine both embeddings
final_embeddings = token_vectors + position_vectors

# Step 9: Display results
print("Token IDs:", token_ids)
print("Positions:", positions)

print("\nToken Embedding Shape:")
print(token_vectors.shape)

print("\nPosition Embedding Shape:")
print(position_vectors.shape)

print("\nFinal Embedding Shape:")
print(final_embeddings.shape)

print("\nFinal Embeddings:")
print(final_embeddings)
