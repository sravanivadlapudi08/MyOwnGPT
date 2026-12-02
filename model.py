
import torch
import torch.nn as nn


# STEP 1: Transformer Block
class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        seq_length = x.size(1)

        # Causal mask: block future tokens
        mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        attention_output, _ = self.attention(
            x, x, x,
            attn_mask=mask,
            need_weights=False
        )

        x = self.norm1(x + attention_output)

        ff_output = self.feed_forward(x)

        x = self.norm2(x + ff_output)

        return x


# STEP 2: Complete Tiny GPT Model
class MyOwnGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        num_heads=4,
        hidden_dim=128,
        num_layers=2,
        block_size=64
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim,
                num_heads,
                hidden_dim
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, token_ids):

        batch_size, seq_length = token_ids.shape

        if seq_length > self.block_size:
            raise ValueError("Input sequence is too long!")

        token_vectors = self.token_embedding(token_ids)

        positions = torch.arange(
            seq_length,
            device=token_ids.device
        )

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        return logits


# STEP 3: Test the model
if __name__ == "__main__":

    vocab_size = 100

    model = MyOwnGPT(
        vocab_size=vocab_size,
        embedding_dim=32,
        num_heads=4,
        hidden_dim=128,
        num_layers=2,
        block_size=64
    )

    token_ids = torch.tensor([
        [1, 5, 10, 20]
    ])

    logits = model(token_ids)

    print("Model Name: MyOwnGPT")
    print("\nInput Token IDs:")
    print(token_ids)

    print("\nInput Shape:")
    print(token_ids.shape)

    print("\nLogits Shape:")
    print(logits.shape)

    print("\nTotal Parameters:")
    print(sum(p.numel() for p in model.parameters()))
