
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Step 1: Configuration
embedding_dim = 4
num_heads = 2

# Step 2: Input embeddings
x = torch.randn(4, embedding_dim)

# Step 3: Create Multi-Head Attention layer
attention = nn.MultiheadAttention(
    embed_dim=embedding_dim,
    num_heads=num_heads,
    batch_first=True
)

# Step 4: Add batch dimension
x = x.unsqueeze(0)

# Step 5: Apply attention
output, weights = attention(
    x, x, x,
    need_weights=True,
    average_attn_weights=False
)

# Step 6: Display results
print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print("Attention Weights Shape:", weights.shape)

print("\nAttention Output:")
print(output)

print("\nAttention Weights:")
print(weights)
