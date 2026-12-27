
from langchain_chroma import Chroma

from app.embeddings import get_embeddings
from app.vector_store import CHROMA_PATH


def get_vector_store():

    embedding_model = get_embeddings()

    vector_store = Chroma(
        collection_name="novacart_knowledge",
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_model
    )

    return vector_store


def search_documents(question, k=3):

    vector_store = get_vector_store()

    results = vector_store.similarity_search(
        question,
        k=k
    )

    return results


def search_documents_with_ids(question, k=3):
    """
    Retrieve chunks with their actual ChromaDB IDs and distances.
    """

    embedding_model = get_embeddings()
    vector_store = get_vector_store()

    # Convert the question into an embedding vector
    query_embedding = embedding_model.embed_query(question)

    # Query ChromaDB directly
    results = vector_store._collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    # ChromaDB returns nested lists because queries can contain
    # multiple questions. We are currently submitting one question.
    for index, chunk_id in enumerate(results["ids"][0]):

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "document": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "score": results["distances"][0][index]
        })

    return retrieved_chunks


if __name__ == "__main__":

    question = "How long does a credit card refund take?"

    results = search_documents_with_ids(question, k=3)

    print("Question:", question)

    for index, result in enumerate(results):

        print("\nRank:", index + 1)
        print("Chunk ID:", result["chunk_id"])
        print("Distance:", result["score"])
        print("Content:", result["document"])
