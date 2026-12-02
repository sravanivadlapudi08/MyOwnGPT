
# MyOwnGPT Character Tokenizer

# Step 1: Read training text
with open("data/normal.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Create unique characters
vocab = sorted(set(text))

# Step 3: Create character-to-ID mapping
stoi = {
    character: index
    for index, character in enumerate(vocab)
}

# Step 4: Create ID-to-character mapping
itos = {
    index: character
    for character, index in stoi.items()
}

# Step 5: Convert text into numbers
def encode(text):
    return [stoi[character] for character in text]

# Step 6: Convert numbers back into text
def decode(token_ids):
    return "".join(itos[index] for index in token_ids)

# Step 7: Test tokenizer
tokens = encode("Hello!")

print("Vocabulary Size:", len(vocab))
print("Vocabulary:", vocab)
print("\nEncoded Text:", tokens)
print("Decoded Text:", decode(tokens))
