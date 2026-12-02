
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Step 1: Create input embeddings
# 4 tokens, each with 4 numbers
x = torch.randn(4, 4)

# Step 2: Create Query, Key and Value layers
query_layer = nn.Linear(4, 4, bias=False)
key_layer = nn.Linear(4, 4, bias=False)
value_layer = nn.Linear(4, 4, bias=False)

# Step 3: Generate Q, K and V
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Step 4: Calculate attention scores
scores = Q @ K.T

# Step 5: Scale attention scores
scores = scores / (Q.shape[-1] ** 0.5)

# Step 6: Create causal mask
mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
#print("Causal Mask:")
#print(mask.int())

# Step 7: Block future tokens
scores = scores.masked_fill(~mask, float("-inf"))

# Step 8: Apply Softmax
weights = F.softmax(scores, dim=-1)

# Step 9: Calculate final attention output
output = weights @ V

# Step 10: Display results
print("Causal Mask:")
print(mask.int())

print("\nAttention Weights:")
print(weights)

print("\nRow Sums:")
print(weights.sum(dim=-1))

print("\nOutput Shape:")
print(output.shape)