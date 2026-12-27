
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.document_loader import load_documents


def split_documents(documents):
    """
    Split loaded documents into smaller chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    documents = load_documents()

    chunks = split_documents(documents)

    print("Total original documents:", len(documents))
    print("Total chunks created:", len(chunks))

    for index, chunk in enumerate(chunks):
        print("\n" + "=" * 50)
        print("Chunk number:", index + 1)
        print("Source:", chunk.metadata.get("source"))
        print("Chunk length:", len(chunk.page_content))
        print("Content:")
        print(chunk.page_content)
