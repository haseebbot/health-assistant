
import requests

from app.rag.retriever import Retriever


OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b"


class MedicoAssistant:

    def __init__(self):
        print("Initializing Assistant...")

        self.retriever = Retriever()

        print("Assistant ready!")

    def ask(self, question):

        print("\nSearching medical knowledge...")

        results = self.retriever.search(
            query=question,
            top_k=5
        )

        context = "\n\n".join(
            [
                f"Document: {item['id']}\n{item['text']}"
                for item in results
            ]
        )

        prompt = f"""
You are an AI medical information assistant.

Answer the user's question clearly and naturally.

Use the retrieved medical information when relevant.
Prioritize the most relevant information.
Do not invent facts or claim that a disease is confirmed.
If the retrieved information does not cover something,
clearly mention that.

Retrieved medical information:

{context}

User question:
{question}

Provide a helpful, understandable answer.
"""

        print("Generating response with Qwen...")

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "options": {
                    "temperature": 0.3
                }
            },
            timeout=180
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"]

        return answer, results


if __name__ == "__main__":

    assistant = MedicoAssistant()

    question = input("\nDescribe your symptoms or ask a question: ")

    answer, sources = assistant.ask(question)

    print("\n========== MEDICO RESPONSE ==========\n")
    print(answer)

    print("\n========== RETRIEVED SOURCES ==========\n")

    for source in sources:
        print(
            source["id"],
            "|",
            source["metadata"].get("disease", source["metadata"].get("symptom", "General"))
        )
