
import json
import hashlib
from pathlib import Path

from pypdf import PdfReader
from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "hr_policies"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "documents.jsonl"

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


# --------------------------------------------------
# 2. DOCUMENT ID
# --------------------------------------------------

def generate_document_id(file_path):
    """Generate a stable ID based on the relative file path."""

    relative_path = file_path.relative_to(INPUT_DIR)

    return hashlib.sha256(
        str(relative_path).encode("utf-8")
    ).hexdigest()[:16]


# --------------------------------------------------
# 3. PDF TEXT EXTRACTION
# --------------------------------------------------

def extract_pdf(file_path):
    """Extract text from each PDF page."""

    reader = PdfReader(str(file_path))

    pages = []
    warnings = []

    for page_number, page in enumerate(reader.pages, start=1):

        try:
            text = page.extract_text() or ""

            if not text.strip():
                warnings.append(
                    f"Page {page_number} has no extractable text."
                )

            pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

        except Exception as error:

            warnings.append(
                f"Page {page_number} extraction error: {error}"
            )

            pages.append({
                "page_number": page_number,
                "text": ""
            })

    full_text = "\n\n".join(
        page["text"] for page in pages
    )

    return full_text, pages, warnings


# --------------------------------------------------
# 4. DOCX TEXT EXTRACTION
# --------------------------------------------------

def extract_docx(file_path):
    """Extract paragraphs and tables from a DOCX file."""

    document = Document(str(file_path))

    content_blocks = []

    # Preserve paragraph and table order.
    for block in document.element.body.iterchildren():

        if isinstance(block, CT_P):

            paragraph = Paragraph(block, document)
            text = paragraph.text.strip()

            if text:
                content_blocks.append(text)

        elif isinstance(block, CT_Tbl):

            table = Table(block, document)

            for row in table.rows:

                cells = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                row_text = " | ".join(cells)

                if row_text.strip():
                    content_blocks.append(row_text)

    full_text = "\n\n".join(content_blocks)

    warnings = []

    if not full_text.strip():
        warnings.append(
            "DOCX contains no extractable text."
        )

    return full_text, warnings


# --------------------------------------------------
# 5. PROCESS ONE DOCUMENT
# --------------------------------------------------

def process_document(file_path):

    extension = file_path.suffix.lower()

    result = {
        "document_id": generate_document_id(file_path),
        "source_file": file_path.name,
        "file_path": str(file_path.relative_to(INPUT_DIR)),
        "file_type": extension.replace(".", ""),
        "content": "",
        "page_count": None,
        "pages": [],
        "extraction_status": "success",
        "warnings": []
    }

    try:

        if extension == ".pdf":

            text, pages, warnings = extract_pdf(file_path)

            result["content"] = text
            result["pages"] = pages
            result["page_count"] = len(pages)
            result["warnings"].extend(warnings)

        elif extension == ".docx":

            text, warnings = extract_docx(file_path)

            result["content"] = text
            result["warnings"].extend(warnings)

        if not result["content"].strip():

            result["extraction_status"] = "empty"

        elif result["warnings"]:

            result["extraction_status"] = "warning"

    except Exception as error:

        result["extraction_status"] = "failed"

        result["warnings"].append(
            f"Document extraction failed: {error}"
        )

    return result


# --------------------------------------------------
# 6. MAIN INGESTION PIPELINE
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"HR policy directory not found: {INPUT_DIR}"
        )

    files = sorted(
        file_path
        for file_path in INPUT_DIR.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:

        print("No PDF or DOCX files found.")
        return

    results = []

    for file_path in files:

        print(f"\nProcessing: {file_path.name}")

        result = process_document(file_path)

        results.append(result)

        print(
            f"Status: {result['extraction_status']} | "
            f"Characters: {len(result['content'])}"
        )

    # Save JSONL output.
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output:

        for result in results:

            output.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    # --------------------------------------------------
    # 7. EXTRACTION SUMMARY
    # --------------------------------------------------

    successful = sum(
        r["extraction_status"] == "success"
        for r in results
    )

    warnings = sum(
        r["extraction_status"] == "warning"
        for r in results
    )

    empty = sum(
        r["extraction_status"] == "empty"
        for r in results
    )

    failed = sum(
        r["extraction_status"] == "failed"
        for r in results
    )

    pdf_count = sum(
        r["file_type"] == "pdf"
        for r in results
    )

    docx_count = sum(
        r["file_type"] == "docx"
        for r in results
    )

    print("\n========== INGESTION SUMMARY ==========")

    print(f"Total documents: {len(results)}")
    print(f"PDF documents: {pdf_count}")
    print(f"DOCX documents: {docx_count}")
    print(f"Successful: {successful}")
    print(f"Warnings: {warnings}")
    print(f"Empty: {empty}")
    print(f"Failed: {failed}")

    print(f"\nOutput file: {OUTPUT_FILE}")

    # --------------------------------------------------
    # 8. PRINT WARNINGS
    # --------------------------------------------------

    print("\n========== EXTRACTION WARNINGS ==========")

    for result in results:

        if result["warnings"]:

            print(f"\n{result['source_file']}")

            for warning in result["warnings"]:

                print(f" - {warning}")


if __name__ == "__main__":
    main()
