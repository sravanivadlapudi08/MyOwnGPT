
import torch
import torch.nn.functional as F
from model import MyOwnGPT

# STEP 1: Settings
torch.manual_seed(42)

device = "cpu"

batch_size = 8
block_size = 64
epochs = 300
learning_rate = 0.001

# STEP 2: Read training data
with open("data/normal.txt", "r", encoding="utf-8") as file:
    text = file.read()

# STEP 3: Create vocabulary
vocab = sorted(set(text))

stoi = {ch: i for i, ch in enumerate(vocab)}
itos = {i: ch for ch, i in stoi.items()}

vocab_size = len(vocab)

# STEP 4: Convert text into numbers
data = torch.tensor(
    [stoi[ch] for ch in text],
    dtype=torch.long
)

print("Vocabulary Size:", vocab_size)
print("Total Characters:", len(data))

# STEP 5: Split training and validation data
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError("Dataset is too small. Add more text to normal.txt.")

# STEP 6: Create batch
def get_batch(data):

    starts = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + block_size]
        for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + block_size + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


# STEP 7: Create GPT model
model = MyOwnGPT(
    vocab_size=vocab_size,
    embedding_dim=32,
    num_heads=4,
    hidden_dim=128,
    num_layers=2,
    block_size=block_size
).to(device)

print("\nMyOwnGPT Model Created!")
print("Total Parameters:", sum(p.numel() for p in model.parameters()))

# STEP 8: Create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# STEP 9: Training loop
for epoch in range(epochs):

    model.train()

    x, y = get_batch(train_data)

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, vocab_size),
        y.reshape(-1)
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 25 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {loss.item():.4f}"
        )

# STEP 10: Save trained model
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "stoi": stoi,
        "itos": itos,
        "config": {
            "vocab_size": vocab_size,
            "embedding_dim": 32,
            "num_heads": 4,
            "hidden_dim": 128,
            "num_layers": 2,
            "block_size": block_size
        }
    },
    "myowngpt.pth"
)

print("\nTraining Completed!")
print("Model saved as myowngpt.pth")
