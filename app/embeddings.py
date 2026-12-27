
import os

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.document_loader import load_documents
from app.document_splitter import split_documents


# Load environment variables from .env
load_dotenv()


def get_embeddings():
    """
    Initialize the Google Gemini embedding model.
    """

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Please check your .env file."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    return embeddings


if __name__ == "__main__":

    # Step 1: Load documents
    documents = load_documents()

    # Step 2: Split documents
    chunks = split_documents(documents)

    # Step 3: Initialize embedding model
    embedding_model = get_embeddings()

    # Step 4: Generate embeddings for document chunks
    vectors = embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    print("Total chunks:", len(chunks))
    print("Total embeddings generated:", len(vectors))

    # Step 5: Inspect the first embedding
    print("\nFirst embedding:")
    print(vectors[0][:10])

    print("\nEmbedding dimensions:", len(vectors[0]))

    # Step 6: Generate an embedding for a user question
    question = "How long does a credit card refund take?"

    query_vector = embedding_model.embed_query(question)

    print("\nUser question:", question)
    print("Query embedding dimensions:", len(query_vector))
    print("Query embedding preview:", query_vector[:10])
