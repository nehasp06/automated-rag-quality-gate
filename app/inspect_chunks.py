
from langchain_chroma import Chroma

from app.embeddings import get_embeddings
from app.vector_store import CHROMA_PATH


def inspect_chunks():

    # Connect to the existing ChromaDB database
    vector_store = Chroma(
        collection_name="novacart_knowledge",
        persist_directory=CHROMA_PATH,
        embedding_function=get_embeddings()
    )

    # Retrieve stored chunk IDs, content and metadata
    stored_data = vector_store.get(
        include=["documents", "metadatas"]
    )

    print("Total stored chunks:", len(stored_data["ids"]))

    for index, chunk_id in enumerate(stored_data["ids"]):

        print("\n" + "=" * 70)
        print("Chunk ID:", chunk_id)
        print("Source:", stored_data["metadatas"][index].get("source"))
        print("Content:")
        print(stored_data["documents"][index])


if __name__ == "__main__":
    inspect_chunks()
