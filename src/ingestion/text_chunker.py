
import json
import re
import unicodedata
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# --------------------------------------------------
# 2. TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """Normalize whitespace while preserving paragraph boundaries."""

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\u00a0", " ")
    text = text.replace("\u00ad", "")

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# 3. FIND NATURAL CHUNK BOUNDARIES
# --------------------------------------------------

def find_preferred_end(text, start, hard_end):

    min_end = start + int((hard_end - start) * 0.65)

    candidates = []

    # Paragraph boundary
    index = text.rfind("\n\n", min_end, hard_end)

    if index >= min_end:
        candidates.append(index + 2)

    # Sentence boundaries: ., !, ?
    segment = text[min_end:hard_end]

    for match in re.finditer(
        r"""[.!?]["'’”)}\]]*\s+""",
        segment
    ):
        candidates.append(min_end + match.end())

    # Line break
    index = text.rfind("\n", min_end, hard_end)

    if index >= min_end:
        candidates.append(index + 1)

    # Word boundary
    index = text.rfind(" ", min_end, hard_end)

    if index >= min_end:
        candidates.append(index + 1)

    # Never exceed the configured chunk boundary.
    valid_candidates = [
        end for end in candidates
        if start < end <= hard_end
    ]

    return max(valid_candidates) if valid_candidates else hard_end


# --------------------------------------------------
# 4. SPLIT TEXT INTO CHUNKS
# --------------------------------------------------

def split_text(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        hard_end = min(start + chunk_size, len(text))

        if hard_end == len(text):
            end = hard_end
        else:
            end = find_preferred_end(
                text,
                start,
                hard_end
            )

        chunk = text[start:end].strip()

        if chunk:

            if len(chunk) > chunk_size:
                raise AssertionError(
                    "Chunk exceeded configured maximum length."
                )

            chunks.append(chunk)

        if end >= len(text):
            break

        # Preserve overlapping context.
        next_start = max(start + 1, end - overlap)

        while next_start < end and text[next_start].isspace():
            next_start += 1

        start = next_start

    return chunks


# --------------------------------------------------
# 5. CREATE DOCUMENT CHUNKS
# --------------------------------------------------

def create_document_chunks(document):

    required_fields = (
        "document_id",
        "source_file",
        "file_type"
    )

    missing_fields = [
        field for field in required_fields
        if not document.get(field)
    ]

    if missing_fields:
        raise ValueError(
            f"Document missing required fields: {missing_fields}"
        )

    file_type = document["file_type"].lower()

    if file_type not in {"pdf", "docx"}:
        raise ValueError(
            f"Unsupported file type: {file_type}"
        )

    # Keep PDF pages separate for source traceability.
    if (
        file_type == "pdf"
        and isinstance(document.get("pages"), list)
        and document["pages"]
    ):

        text_units = []

        for page in document["pages"]:

            if not isinstance(page, dict) or "text" not in page:
                raise ValueError(
                    f"Malformed PDF page in {document['source_file']}"
                )

            text_units.append(
                (page.get("text", ""), page.get("page_number"))
            )

    else:

        text_units = [
            (document.get("content", ""), None)
        ]

    chunks = []
    chunk_index = 0

    for text, page_number in text_units:

        text_chunks = split_text(text)

        for chunk_text in text_chunks:

            chunk_index += 1

            chunks.append({
                "chunk_id": (
                    f"{document['document_id']}_{chunk_index:04d}"
                ),
                "document_id": document["document_id"],
                "source_file": document["source_file"],
                "file_type": file_type,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "content": chunk_text
            })

    return chunks


# --------------------------------------------------
# 6. MAIN CHUNKING PIPELINE
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    all_chunks = []

    total_documents = 0
    blank_pdf_pages = 0

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as source:

        for line_number, line in enumerate(source, start=1):

            if not line.strip():
                continue

            try:
                document = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            total_documents += 1

            if document.get("extraction_status") == "failed":

                print(
                    f"Skipping failed document: "
                    f"{document.get('source_file', 'unknown')}"
                )

                continue

            if document.get("file_type") == "pdf":

                blank_pdf_pages += sum(
                    not clean_text(page.get("text", ""))
                    for page in document.get("pages", [])
                    if isinstance(page, dict)
                )

            document_chunks = create_document_chunks(document)

            all_chunks.extend(document_chunks)

    # --------------------------------------------------
    # 7. VALIDATE CHUNKS
    # --------------------------------------------------

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    invalid_chunks = [
        chunk for chunk in all_chunks
        if not chunk["content"]
        or len(chunk["content"]) > CHUNK_SIZE
    ]

    if invalid_chunks:
        raise ValueError(
            f"Found {len(invalid_chunks)} invalid chunks."
        )

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    # --------------------------------------------------
    # 8. SAVE JSONL OUTPUT
    # --------------------------------------------------

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output:

        for chunk in all_chunks:

            output.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    # --------------------------------------------------
    # 9. SUMMARY
    # --------------------------------------------------

    print("\n========== CHUNKING SUMMARY ==========")

    print(f"Documents processed: {total_documents}")
    print(f"Total chunks created: {len(all_chunks)}")
    print(f"Chunk size: {CHUNK_SIZE} characters")
    print(f"Chunk overlap: {CHUNK_OVERLAP} characters")
    print(f"Blank PDF pages skipped: {blank_pdf_pages}")
    print(f"Invalid chunks: {len(invalid_chunks)}")
    print(f"Unique chunk IDs: {len(set(chunk_ids))}")

    print(f"\nOutput saved to: {OUTPUT_FILE}")

    print("\nChunking completed successfully!")


if __name__ == "__main__":
    main()
