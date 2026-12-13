
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
CHROMA_PATH = PROJECT_ROOT / "data" / "chromadb"

COLLECTION_NAME = "hr_policy_chunks"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 3072

BATCH_SIZE = 10
MAX_RETRIES = 3

COLLECTION_METADATA = {
    "hnsw:space": "cosine",
    "embedding_model": EMBEDDING_MODEL,
    "embedding_dimension": EMBEDDING_DIMENSION,
}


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
# 3. LOAD AND VALIDATE INPUT CHUNKS
# --------------------------------------------------

def load_chunks():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    chunks = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                chunk = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error

            required_fields = [
                "chunk_id",
                "document_id",
                "source_file",
                "file_type",
                "chunk_index",
                "content",
            ]

            missing = [
                field for field in required_fields
                if field not in chunk or chunk[field] is None
            ]

            if missing:
                raise ValueError(
                    f"Line {line_number} missing fields: {missing}"
                )

            if not isinstance(chunk["content"], str):
                raise ValueError(
                    f"Invalid content type at line {line_number}"
                )

            if not chunk["content"].strip():
                raise ValueError(
                    f"Empty content at line {line_number}"
                )

            chunks.append(chunk)

    if not chunks:
        raise ValueError("No chunks found.")

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found in input.")

    return chunks


# --------------------------------------------------
# 4. INITIALIZE CHROMADB
# --------------------------------------------------

def initialize_chromadb():

    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
    )

    existing_metadata = collection.metadata or {}

    for key, expected_value in COLLECTION_METADATA.items():

        if existing_metadata.get(key) != expected_value:
            raise ValueError(
                f"Collection configuration mismatch: {key}. "
                "Check the existing collection before proceeding."
            )

    return collection


# --------------------------------------------------
# 5. PREPARE METADATA
# --------------------------------------------------

def prepare_metadata(chunk):

    page_number = chunk.get("page_number")

    if page_number is None:
        page_number = -1

    return {
        "document_id": str(chunk["document_id"]),
        "source_file": str(chunk["source_file"]),
        "file_type": str(chunk["file_type"]),
        "page_number": int(page_number),
        "chunk_index": int(chunk["chunk_index"]),
    }


# --------------------------------------------------
# 6. IDENTIFY EXISTING RECORDS
# --------------------------------------------------

def get_existing_records(collection):

    count = collection.count()

    if count == 0:
        return {}

    result = collection.get(
        limit=count,
        include=["documents", "metadatas"],
    )

    existing = {}

    for index, chunk_id in enumerate(result["ids"]):

        existing[chunk_id] = {
            "document": result["documents"][index],
            "metadata": result["metadatas"][index],
        }

    return existing


def find_missing_chunks(chunks, existing_records):

    missing = []

    expected_ids = {
        chunk["chunk_id"] for chunk in chunks
    }

    unexpected_ids = (
        set(existing_records.keys()) - expected_ids
    )

    if unexpected_ids:
        raise ValueError(
            f"ChromaDB contains {len(unexpected_ids)} unexpected IDs. "
            "No records were deleted. Inspect the collection before "
            "continuing."
        )

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        if chunk_id not in existing_records:
            missing.append(chunk)
            continue

        # Ensure an existing ID still represents the same chunk.
        stored = existing_records[chunk_id]

        expected_metadata = prepare_metadata(chunk)

        if stored["document"] != chunk["content"]:
            raise ValueError(
                f"Stored content differs for {chunk_id}. "
                "Do not skip this record without investigating."
            )

        if stored["metadata"] != expected_metadata:
            raise ValueError(
                f"Stored metadata differs for {chunk_id}."
            )

    return missing


# --------------------------------------------------
# 7. EXTRACT API ERROR INFORMATION
# --------------------------------------------------

def get_status_code(error):

    code = getattr(error, "code", None)

    if callable(code):
        try:
            code = code()
        except Exception:
            code = None

    if isinstance(code, int):
        return code

    response = getattr(error, "response", None)

    status = getattr(response, "status_code", None)

    if isinstance(status, int):
        return status

    match = re.search(
        r"\b(429|500|502|503|504|529)\b",
        str(error)
    )

    return int(match.group(1)) if match else None


def get_server_retry_delay(error):

    message = str(error)

    patterns = [
        r"retryDelay['\"]?\s*:\s*['\"]([\d.]+)s",
        r"retry in\s+([\d.]+)s",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            message,
            flags=re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    return None


def is_retryable(error):

    status = get_status_code(error)

    return (
        status in {408, 429, 500, 502, 503, 504, 529}
        or isinstance(error, (TimeoutError, ConnectionError))
    )


# --------------------------------------------------
# 8. GENERATE GEMINI EMBEDDINGS
# --------------------------------------------------

def generate_embeddings(client, texts):

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=EMBEDDING_DIMENSION,
                ),
            )

            if not response.embeddings:
                raise ValueError(
                    "Gemini returned no embeddings."
                )

            if len(response.embeddings) != len(texts):
                raise ValueError(
                    "Embedding count does not match input count."
                )

            vectors = []

            for embedding in response.embeddings:

                values = embedding.values

                if values is None:
                    raise ValueError(
                        "Gemini returned an empty vector."
                    )

                vector = [float(value) for value in values]

                if len(vector) != EMBEDDING_DIMENSION:
                    raise ValueError(
                        "Unexpected embedding dimension."
                    )

                vectors.append(vector)

            return vectors

        except Exception as error:

            if not is_retryable(error):
                raise

            if attempt == MAX_RETRIES:
                raise

            server_delay = get_server_retry_delay(error)

            if server_delay is not None:
                wait_seconds = server_delay + random.uniform(0, 2)
            else:
                wait_seconds = min(2 ** attempt, 60)
                wait_seconds += random.uniform(0, 2)

            print(
                f"Temporary API error: {get_status_code(error)}"
            )

            print(
                f"Waiting {wait_seconds:.1f} seconds "
                f"before retry {attempt}/{MAX_RETRIES}..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("Embedding generation failed.")


# --------------------------------------------------
# 9. EMBED AND STORE ONLY MISSING CHUNKS
# --------------------------------------------------

def embed_and_store(client, collection, missing_chunks):

    total = len(missing_chunks)
    stored = 0

    for start in range(0, total, BATCH_SIZE):

        batch = missing_chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["content"] for chunk in batch
        ]

        ids = [
            chunk["chunk_id"] for chunk in batch
        ]

        metadata = [
            prepare_metadata(chunk) for chunk in batch
        ]

        batch_number = start // BATCH_SIZE + 1

        print(
            f"\nEmbedding batch {batch_number}: "
            f"{len(batch)} chunks"
        )

        vectors = generate_embeddings(
            client,
            texts
        )

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadata,
        )

        stored += len(batch)

        print(
            f"Newly stored: {stored}/{total}"
        )


# --------------------------------------------------
# 10. FINAL VERIFICATION
# --------------------------------------------------

def verify_collection(collection, chunks):

    expected = {
        chunk["chunk_id"] for chunk in chunks
    }

    actual_records = get_existing_records(collection)

    actual = set(actual_records.keys())

    missing = expected - actual
    unexpected = actual - expected

    if missing:
        raise ValueError(
            f"{len(missing)} expected chunks are missing."
        )

    if unexpected:
        raise ValueError(
            f"{len(unexpected)} unexpected records found."
        )

    if len(actual) != len(chunks):
        raise ValueError(
            "Final collection count does not match input count."
        )

    # Validate one stored vector's dimension.
    sample = collection.get(
        ids=[chunks[0]["chunk_id"]],
        include=["embeddings", "documents", "metadatas"],
    )

    if not sample["ids"]:
        raise ValueError("Could not retrieve verification sample.")

    vector = sample["embeddings"][0]

    if len(vector) != EMBEDDING_DIMENSION:
        raise ValueError("Incorrect stored vector dimension.")

    return len(actual)


# --------------------------------------------------
# 11. MAIN
# --------------------------------------------------

def main():

    print("\n========== GEMINI EMBEDDING PIPELINE ==========")

    chunks = load_chunks()

    print(f"Loaded chunks: {len(chunks)}")

    collection = initialize_chromadb()

    existing = get_existing_records(collection)

    print(f"Already stored: {len(existing)}")

    missing = find_missing_chunks(
        chunks,
        existing
    )

    print(f"Remaining to embed: {len(missing)}")

    if missing:

        gemini_client = initialize_gemini()

        embed_and_store(
            gemini_client,
            collection,
            missing,
        )

    else:

        print("All expected chunks are already stored.")

    verified_count = verify_collection(
        collection,
        chunks,
    )

    print("\n========== EMBEDDING SUMMARY ==========")

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Vector dimensions: {EMBEDDING_DIMENSION}")
    print(f"Input chunks: {len(chunks)}")
    print(f"Previously stored: {len(existing)}")
    print(f"Remaining embedded: {len(missing)}")
    print(f"Verified records: {verified_count}")
    print(f"Collection: {COLLECTION_NAME}")

    print("\nEmbedding pipeline completed successfully!")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(
            f"\nERROR: {error}",
            file=sys.stderr
        )

        sys.exit(1)
