
import torch
import torch.nn as nn

torch.manual_seed(42)


# Step 1: Create Transformer Block
class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        # Multi-Head Attention
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # Feed-Forward Network
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        # Layer Normalization
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        # Step 2: Create causal mask
        seq_length = x.size(1)

        mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        # Step 3: Apply causal attention
        attention_output, _ = self.attention(
            x, x, x,
            attn_mask=mask,
            need_weights=False
        )

        # Step 4: Residual connection + normalization
        x = self.norm1(x + attention_output)

        # Step 5: Apply Feed-Forward Network
        ff_output = self.feed_forward(x)

        # Step 6: Residual connection + normalization
        x = self.norm2(x + ff_output)

        return x


# Step 7: Configure the model
embedding_dim = 4
num_heads = 2
hidden_dim = 16

# Step 8: Create input
x = torch.randn(1, 4, embedding_dim)

# Step 9: Create Transformer Block
block = TransformerBlock(
    embedding_dim,
    num_heads,
    hidden_dim
)

# Step 10: Pass input through Transformer Block
output = block(x)

# Step 11: Display results
print("Input Shape:", x.shape)
print("Output Shape:", output.shape)

print("\nTransformer Block Output:")
print(output)
