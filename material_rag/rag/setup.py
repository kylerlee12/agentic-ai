"""Build RAG retriever from material knowledge base."""
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings


def build_retriever(embeddings_model: str = "nomic-embed-text"):
    """Build FAISS retriever from knowledge files."""
    knowledge_dir = Path(__file__).parent / "knowledge"
    docs = []
    for f in knowledge_dir.glob("*.txt"):
        loader = TextLoader(str(f))
        docs.extend(loader.load())

    if not docs:
        return None

    splitter = CharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model=embeddings_model)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever()
