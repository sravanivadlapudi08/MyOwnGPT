
import torch
import torch.nn.functional as F

from model import MyOwnGPT

# STEP 1: Select device
device = "cpu"

# STEP 2: Load trained model
checkpoint = torch.load(
    "myowngpt.pth",
    map_location=device,
    weights_only=True
)

# STEP 3: Get saved configuration
config = checkpoint["config"]

vocab = checkpoint["vocab"]
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

# STEP 4: Create GPT model
model = MyOwnGPT(
    vocab_size=config["vocab_size"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    hidden_dim=config["hidden_dim"],
    num_layers=config["num_layers"],
    block_size=config["block_size"]
).to(device)

# STEP 5: Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# STEP 6: Convert text into token IDs
def encode(text):
    return [stoi[ch] for ch in text]

# STEP 7: Convert token IDs into text
def decode(token_ids):
    return "".join(itos[i] for i in token_ids)

# STEP 8: Generate new characters
def generate(start_text, max_new_tokens=100):

    if not start_text:
        raise ValueError("Please enter some starting text.")

    if any(ch not in stoi for ch in start_text):
        raise ValueError("Starting text contains an unknown character.")

    input_ids = torch.tensor(
        [encode(start_text)],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        for _ in range(max_new_tokens):

            input_context = input_ids[:, -config["block_size"]:]

            logits = model(input_context)

            logits = logits[:, -1, :]

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

    return decode(input_ids[0].tolist())

# STEP 9: Test text generation
print("Welcome to MyOwnGPT!")

prompt = input("Enter starting text: ")

result = generate(prompt, max_new_tokens=100)

print("\nMyOwnGPT Generated Text:")
print(result)