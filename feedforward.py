
import torch
import torch.nn as nn

torch.manual_seed(42)

# Step 1: Configuration
embedding_dim = 4
hidden_dim = 16

# Step 2: Create input embeddings
x = torch.randn(1, 4, embedding_dim)

# Step 3: Create Feed-Forward Network
feed_forward = nn.Sequential(

    # First linear layer
    nn.Linear(embedding_dim, hidden_dim),

    # Activation function
    nn.ReLU(),

    # Second linear layer
    nn.Linear(hidden_dim, embedding_dim)
)

# Step 4: Pass input through FFN
output = feed_forward(x)

# Step 5: Display results
print("Input Shape:", x.shape)

print("\nOutput Shape:", output.shape)

print("\nFeed-Forward Output:")
print(output)
