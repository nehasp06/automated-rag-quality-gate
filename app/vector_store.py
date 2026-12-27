
from pathlib import Path

from langchain_chroma import Chroma

from app.document_loader import load_documents
from app.document_splitter import split_documents
from app.embeddings import get_embeddings


# Store the database inside the project directory
CHROMA_PATH = "chroma_db"


def create_vector_store():
    """
    Load documents, split them, generate embeddings,
    and store everything in ChromaDB.
    """

    # 1. Load documents
    documents = load_documents()

    # 2. Split documents into chunks
    chunks = split_documents(documents)

    # 3. Initialize embedding model
    embedding_model = get_embeddings()

    # 4. Generate stable IDs for the chunks
    chunk_ids = [
        f"novacart-chunk-{i}" for i in range(len(chunks))
    ]

    # 5. Store chunks and embeddings in ChromaDB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        ids=chunk_ids,
        collection_name="novacart_knowledge",
        persist_directory=CHROMA_PATH
    )

    print("Documents loaded:", len(documents))
    print("Chunks stored:", len(chunks))
    print("ChromaDB storage location:", CHROMA_PATH)

    return vector_store


if __name__ == "__main__":

    vector_store = create_vector_store()

    print("\nVector database created successfully!")
