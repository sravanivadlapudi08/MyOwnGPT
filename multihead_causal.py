
import torch
import torch.nn as nn

torch.manual_seed(42)

# Step 1: Configuration
embedding_dim = 4
num_heads = 2
sequence_length = 4

# Step 2: Input embeddings
x = torch.randn(1, sequence_length, embedding_dim)

# Step 3: Create Multi-Head Attention
attention = nn.MultiheadAttention(
    embed_dim=embedding_dim,
    num_heads=num_heads,
    batch_first=True
)

# Step 4: Create causal mask
mask = torch.triu(
    torch.ones(sequence_length, sequence_length, dtype=torch.bool),
    diagonal=1
)

# Step 5: Apply causal attention
output, weights = attention(
    x, x, x,
    attn_mask=mask,
    need_weights=True,
    average_attn_weights=False
)

# Step 6: Display results
print("Causal Mask:")
print(mask.int())

print("\nOutput Shape:")
print(output.shape)

print("\nAttention Weights Shape:")
print(weights.shape)

print("\nAttention Weights:")
print(weights)
