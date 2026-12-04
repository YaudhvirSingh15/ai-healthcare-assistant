# from langchain_community.document_loaders import PyPDFDirectoryLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import Chroma

# loader = PyPDFDirectoryLoader("data")
# docs = loader.load()

# splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
# chunks = splitter.split_documents(docs)

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")

# print(f"Done: {len(chunks)} chunks saved.")
from langchain_community.document_loaders import PyPDFDirectoryLoader
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # older LangChain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

loader = PyPDFDirectoryLoader("data")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")

print(f"Done: {len(chunks)} chunks saved.")