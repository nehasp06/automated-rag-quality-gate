
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader


def load_documents(directory="data/documents"):
    """
    Load all TXT documents from the specified directory.

    Args:
        directory: Folder containing knowledge-base documents.

    Returns:
        A list of LangChain Document objects.
    """

    documents_path = Path(directory)

    # Check whether the folder exists
    if not documents_path.exists():
        raise FileNotFoundError(
            f"Document directory not found: {documents_path}"
        )

    # Load all TXT files
    loader = DirectoryLoader(
        path=str(documents_path),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No TXT documents found in the directory.")

    return documents


if __name__ == "__main__":
    documents = load_documents()

    print(f"Total documents loaded: {len(documents)}")

    for document in documents:
        print("\n" + "=" * 50)
        print("Source:", document.metadata.get("source"))
        print("Content preview:", document.page_content[:200])
