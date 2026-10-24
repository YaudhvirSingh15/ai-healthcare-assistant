import os
import anthropic
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

def answer(question: str) -> str:
    results = db.similarity_search(question, k=4)
    context = "\n\n".join(r.page_content for r in results)

    prompt = f"""Answer ONLY using the context below. If the answer is not in the context, say "I don't have enough information."
Do not diagnose or give medicine doses.

Context:
{context}

Question: {question}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text