
import torch
import torch.nn as nn
import torch.nn.functional as F

# Step 1: Input embeddings
x = torch.randn(4, 4)

# Step 2: Create Query, Key and Value layers
query_layer = nn.Linear(4, 4, bias=False)
key_layer = nn.Linear(4, 4, bias=False)
value_layer = nn.Linear(4, 4, bias=False)

# Step 3: Generate Q, K, V
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Step 4: Calculate attention scores
scores = Q @ K.T

# Step 5: Scale scores
scores = scores / (4 ** 0.5)

# Step 6: Apply Softmax
weights = F.softmax(scores, dim=-1)

# Step 7: Generate attention output
output = weights @ V

print("Input shape:", x.shape)
print("Query shape:", Q.shape)
print("Key shape:", K.shape)
print("Value shape:", V.shape)
print("Attention weights:", weights)
print("Output shape:", output.shape)
