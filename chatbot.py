
import streamlit as st
import torch
import torch.nn.functional as F

from model import MyOwnGPT
from custom_knowledge import get_custom_answer


# STEP 1: Page configuration
st.set_page_config(
    page_title="MyOwnGPT",
    page_icon="🤖",
    layout="centered"
)


# STEP 2: Load trained GPT model
@st.cache_resource
def load_gpt():

    device = "cpu"

    checkpoint = torch.load(
        "myowngpt.pth",
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    model = MyOwnGPT(
        vocab_size=config["vocab_size"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        block_size=config["block_size"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint, device


model, checkpoint, device = load_gpt()

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
config = checkpoint["config"]


# STEP 3: Generate text using GPT
def generate_text(prompt, max_new_tokens=100):

    unknown = [ch for ch in prompt if ch not in stoi]

    if unknown:
        return "I cannot process some characters in this message yet."

    input_ids = torch.tensor(
        [[stoi[ch] for ch in prompt]],
        dtype=torch.long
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

    return "".join(itos[i] for i in input_ids[0].tolist())


# STEP 4: Chatbot heading
st.title("🤖 MyOwnGPT")

st.caption("My personal AI language model")

st.divider()


# STEP 5: Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# STEP 6: Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# STEP 7: Receive user message
if prompt := st.chat_input("Ask MyOwnGPT anything..."):

    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # STEP 8: Check custom knowledge first
    custom_answer = get_custom_answer(prompt)

    if custom_answer is not None:
        response = custom_answer

    else:
        response = generate_text(prompt)

    # STEP 9: Display AI response
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    with st.chat_message("assistant"):
        st.markdown(response)
