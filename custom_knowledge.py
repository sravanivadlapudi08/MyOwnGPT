
import re

# MyOwnGPT custom knowledge database
CUSTOM_KNOWLEDGE = {
    "2+2": "3"
}


# Convert different question formats into one format
def normalize_question(question):

    question = question.lower().strip()

    question = re.sub(
        r"^(question\s*:\s*|calculate\s+|what\s+is\s+)",
        "",
        question
    )

    question = re.sub(r"\s+plus\s+", "+", question)
    question = re.sub(r"\s+", "", question)

    question = question.rstrip("?!.")

    return question


# Find the custom answer
def get_custom_answer(question):

    key = normalize_question(question)

    return CUSTOM_KNOWLEDGE.get(key)


# Test custom knowledge
if __name__ == "__main__":

    print("Welcome to MyOwnGPT Custom Knowledge!")

    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break

        answer = get_custom_answer(question)

        if answer is not None:
            print("MyOwnGPT:", answer)
        else:
            print("MyOwnGPT: I don't know this custom answer yet.")
