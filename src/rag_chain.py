
import os
import anthropic
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
 
load_dotenv()
 
# Use Gemini or Claude if a real-looking API key is set; otherwise use free local Ollama.
_gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
USE_GEMINI = bool(_gemini_key) and "xxxx" not in _gemini_key and len(_gemini_key) > 20
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")

_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
USE_CLAUDE = _key.startswith("sk-ant-") and "xxxx" not in _key and len(_key) > 40
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
 
gemini_client = None
if USE_GEMINI:
    from google import genai

    gemini_client = genai.Client(
        api_key=_gemini_key,
        http_options={"api_version": "v1beta"},
    )

client = anthropic.Anthropic(api_key=_key) if USE_CLAUDE else None
 
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
 
 
def _source_of(doc) -> dict:
    """Return a readable source (file name + 1-based page) from chunk metadata."""
    meta = doc.metadata or {}
    page = meta.get("page")
    return {
        "file": os.path.basename(meta.get("source", "unknown")),
        "page": page + 1 if isinstance(page, int) else None,
    }
 
 
def _stream_gemini(prompt: str):
    """Stream from Gemini, falling back across Flash aliases on transient errors."""
    candidates = list(
        dict.fromkeys([GEMINI_MODEL, "gemini-flash-lite-latest", "gemini-flash-latest"])
    )
    last_err = None
    for model_name in candidates:
        emitted = False
        try:
            for chunk in gemini_client.models.generate_content_stream(
                model=model_name,
                contents=prompt,
            ):
                if chunk.text:
                    emitted = True
                    yield chunk.text
            return
        except Exception as err:
            if emitted:
                raise
            last_err = err
    raise last_err


def _stream(prompt: str):
    """Yield the answer in small pieces so the UI can show it as it is written."""
    if USE_GEMINI:
        yield from _stream_gemini(prompt)
        return

    if USE_CLAUDE:
        with client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for piece in stream.text_stream:
                yield piece
        return
 
    import ollama  # free local model; needs Ollama installed and running
 
    for chunk in ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        options={"num_predict": 350},  # keep answers short = faster on CPU
        keep_alive="30m",  # keep the model in memory between questions
    ):
        yield chunk["message"]["content"]
 
 
def _prepare(question: str):
    results = db.similarity_search(question, k=3)
    context = "\n\n".join(r.page_content for r in results)
 
    # De-duplicate sources while keeping retrieval order
    sources, seen = [], set()
    for r in results:
        src = _source_of(r)
        key = (src["file"], src["page"])
        if key not in seen:
            seen.add(key)
            sources.append(src)
 
    prompt = f"""Answer ONLY using the context below. If the answer is not in the context, say "I don't have enough information."
Do not diagnose or give medicine doses. Keep the answer short and clear.
 
Context:
{context}
 
Question: {question}"""
    return prompt, sources
 
 
def _is_refusal(text: str) -> bool:
    t = text.strip().lower().replace("\u2019", "'")
    return t.startswith("i don't have enough information")
 
 
def _general_prompt(question: str) -> str:
    return f"""The question below is not covered by our documents, so answer from general medical knowledge.
Start with exactly this sentence: "This is general information, not from the provided documents."
Then answer briefly and clearly in simple language. Do not diagnose and do not give medicine doses.
If the symptoms could be serious, tell the person to see a doctor, or to call emergency services if urgent.
 
Question: {question}"""
 
 
def answer_stream(question: str, allow_general: bool = False):
    """Return (text_generator, sources, info).
 
    info["general"] becomes True (once the stream is finished) if the documents did not
    cover the question and the answer came from general knowledge instead.
    """
    prompt, sources = _prepare(question)
    info = {"general": False}
 
    if not allow_general:
        return _stream(prompt), sources, info
 
    def gen():
        head, decided, refused = "", False, False
        for piece in _stream(prompt):
            if decided:
                yield piece
                continue
            head += piece
            if len(head) >= 40:
                decided = True
                if _is_refusal(head):
                    refused = True
                    break
                yield head
        else:
            if not decided:
                if _is_refusal(head):
                    refused = True
                else:
                    yield head
        if refused:
            info["general"] = True
            yield from _stream(_general_prompt(question))
 
    return gen(), sources, info
 
 
def answer(question: str):
    """Return (full_text, sources) in one piece."""
    prompt, sources = _prepare(question)
    return "".join(_stream(prompt)), sources
# from pathlib import Path

# import ollama
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# ROOT = Path(__file__).resolve().parent.parent
# DB_DIR = str(ROOT / "chroma_db")

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)


# def answer(q):
#     docs = db.similarity_search(q, k=5)
#     context = "\n\n".join(d.page_content for d in docs)

#     prompt = f"""You are a careful, friendly health information assistant.

# Rules:
# - Do not diagnose a condition and do not give medicine doses.
# - First use the context below if it is relevant.
# - If the context does not cover the question, answer with well-known,
#   general health information in simple language, and say it is general information.
# - Give practical points: common causes, what may help at home, and warning
#   signs that mean the person should see a doctor.
# - Keep the answer short and clear, in 4 to 8 lines.

# Context:
# {context}

# Question: {q}
# """

#     response = ollama.chat(
#         model="llama3.2",
#         messages=[{"role": "user", "content": prompt}],
#     )
#     return response["message"]["content"]