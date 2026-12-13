
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_PATH = PROJECT_ROOT / "data" / "chromadb"

COLLECTION_NAME = "hr_policy_chunks"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 3072

DEFAULT_TOP_K = 5
MAX_TOP_K = 10


# --------------------------------------------------
# 2. INITIALIZE GEMINI
# --------------------------------------------------

def initialize_gemini():

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found in the project .env file."
        )

    return genai.Client(api_key=api_key)


# --------------------------------------------------
# 3. CONNECT TO CHROMADB
# --------------------------------------------------

def initialize_chromadb():

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            f"ChromaDB directory not found: {CHROMA_PATH}"
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )

    except Exception as error:
        raise RuntimeError(
            f"Could not open ChromaDB collection "
            f"'{COLLECTION_NAME}'. Check that Step 4 completed."
        ) from error

    if collection.count() == 0:
        raise ValueError(
            "The ChromaDB collection is empty."
        )

    metadata = collection.metadata or {}

    expected_metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "hnsw:space": "cosine",
    }

    for key, expected_value in expected_metadata.items():

        if metadata.get(key) != expected_value:
            raise ValueError(
                f"Collection configuration mismatch for '{key}'. "
                f"Expected {expected_value}, "
                f"found {metadata.get(key)}."
            )

    return collection


# --------------------------------------------------
# 4. GENERATE QUERY EMBEDDING
# --------------------------------------------------

def generate_query_embedding(client, query):

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Please enter a non-empty search question."
        )

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query.strip(),
        config=types.EmbedContentConfig(
            task_type="QUESTION_ANSWERING",
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )

    if not response.embeddings:
        raise ValueError(
            "Gemini returned no query embedding."
        )

    values = response.embeddings[0].values

    if values is None:
        raise ValueError(
            "Gemini returned an empty query vector."
        )

    vector = [float(value) for value in values]

    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"received {len(vector)}."
        )

    return vector


# --------------------------------------------------
# 5. SEARCH CHROMADB
# --------------------------------------------------

def retrieve(
    query,
    top_k=DEFAULT_TOP_K,
    where=None,
):

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise ValueError("top_k must be an integer.")

    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(
            f"top_k must be between 1 and {MAX_TOP_K}."
        )

    gemini_client = initialize_gemini()

    collection = initialize_chromadb()

    query_vector = generate_query_embedding(
        gemini_client,
        query,
    )

    available_records = collection.count()

    requested_results = min(
        top_k,
        available_records
    )

    search_args = {
        "query_embeddings": [query_vector],
        "n_results": requested_results,
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if where is not None:
        if not isinstance(where, dict):
            raise ValueError(
                "Metadata filter must be a dictionary."
            )

        search_args["where"] = where

    results = collection.query(**search_args)

    retrieved_chunks = []

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, content, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):

        if content is None or metadata is None:
            continue

        distance = float(distance)

        # Chroma returns cosine distance:
        # distance = 1 - cosine similarity.
        similarity = 1.0 - distance

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "content": content,
            "document_id": metadata.get("document_id"),
            "source_file": metadata.get("source_file"),
            "file_type": metadata.get("file_type"),
            "page_number": metadata.get("page_number"),
            "chunk_index": metadata.get("chunk_index"),
            "distance": distance,
            "similarity": similarity,
        })

    return retrieved_chunks


# --------------------------------------------------
# 6. DISPLAY RETRIEVAL RESULTS
# --------------------------------------------------

def display_results(query, retrieved_chunks):

    print("\n========== RETRIEVAL RESULTS ==========")

    print(f"\nQuestion: {query}")

    if not retrieved_chunks:
        print("\nNo matching chunks found.")
        return

    print(
        f"\nRetrieved chunks: {len(retrieved_chunks)}"
    )

    for index, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):

        print("\n" + "=" * 65)

        print(f"RESULT {index}")

        print(f"Chunk ID: {chunk['chunk_id']}")

        print(f"Source: {chunk['source_file']}")

        print(f"File type: {chunk['file_type']}")

        page = chunk["page_number"]

        if page is None or page == -1:
            print("Page: Not available")
        else:
            print(f"Page: {page}")

        print(
            f"Cosine distance: {chunk['distance']:.4f}"
        )

        print(
            f"Cosine similarity: {chunk['similarity']:.4f}"
        )

        print("\nRetrieved content:")

        print(chunk["content"])

    print("\n" + "=" * 65)


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    print("\n========== HR POLICY SEMANTIC RETRIEVAL ==========")

    query = input(
        "\nEnter your HR policy question: "
    ).strip()

    if not query:
        raise ValueError(
            "Question cannot be empty."
        )

    retrieved_chunks = retrieve(
        query=query,
        top_k=DEFAULT_TOP_K,
    )

    display_results(
        query,
        retrieved_chunks,
    )


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(
            f"\nERROR: {error}",
            file=sys.stderr
        )

        sys.exit(1)
