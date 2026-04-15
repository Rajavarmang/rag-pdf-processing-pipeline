"""
day2_document_loader.py
========================
Nunnari Academy — RAG Bootcamp Day 2
Exercises 1-5: Load PDFs, Split, Attach Metadata, Filter, Test

PDFs used:
  1. LEAF-1_1_.pdf              → Project Report Template  (source_type: "notes")
  2. abc_id_user_guide.pdf      → ABC ID Step-by-Step Guide (source_type: "paper")
"""

from datetime import date
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ──────────────────────────────────────────────────────────────────────────────
# Exercise 1 — Load PDFs
# ──────────────────────────────────────────────────────────────────────────────

def load_pdfs(pdf_configs: list[dict]) -> list:
    """
    Load multiple PDF files using PyPDFLoader.

    Args:
        pdf_configs: List of dicts, each with keys:
                     'path'        – path to the PDF file
                     'source_type' – label such as 'textbook', 'paper', 'notes'
                     'upload_date' – ISO date string, e.g. '2025-07-15'

    Returns:
        List of (document, config) tuples for downstream processing.
    """
    all_docs = []
    for cfg in pdf_configs:
        loader = PyPDFLoader(cfg["path"])
        docs = loader.load()
        print(f"  Loaded '{cfg['path']}' → {len(docs)} page(s)")
        for doc in docs:
            all_docs.append((doc, cfg))
    return all_docs


# ──────────────────────────────────────────────────────────────────────────────
# Exercise 2 — Split into Chunks
# ──────────────────────────────────────────────────────────────────────────────

def split_documents(doc_cfg_pairs: list) -> list:
    """
    Split loaded documents into chunks using RecursiveCharacterTextSplitter.

    Args:
        doc_cfg_pairs: Output from load_pdfs().

    Returns:
        List of (chunk, config, original_page_number) tuples.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    split_pairs = []
    for doc, cfg in doc_cfg_pairs:
        # PyPDF uses 0-based page index; convert to 1-based
        page_number = doc.metadata.get("page", 0) + 1
        chunks = splitter.split_documents([doc])
        for chunk in chunks:
            split_pairs.append((chunk, cfg, page_number))

    print(f"  Total chunks after splitting: {len(split_pairs)}")
    return split_pairs


# ──────────────────────────────────────────────────────────────────────────────
# Exercise 3 — Attach Metadata
# ──────────────────────────────────────────────────────────────────────────────

def attach_metadata(split_pairs: list) -> list:
    """
    Enrich each chunk's metadata with: filename, page_number,
    upload_date, and source_type.

    Args:
        split_pairs: Output from split_documents().

    Returns:
        List of LangChain Document objects with enriched metadata.
    """
    enriched = []
    for chunk, cfg, page_number in split_pairs:
        chunk.metadata["filename"]    = cfg["path"].split("/")[-1]
        chunk.metadata["page_number"] = page_number
        chunk.metadata["upload_date"] = cfg["upload_date"]
        chunk.metadata["source_type"] = cfg["source_type"]
        enriched.append(chunk)

    print(f"  Metadata attached to {len(enriched)} chunk(s).")
    return enriched


# ──────────────────────────────────────────────────────────────────────────────
# Exercise 4 — Filter Function
# ──────────────────────────────────────────────────────────────────────────────

def filter_chunks(chunks: list, **filters) -> list:
    """
    Return only the chunks whose metadata matches ALL provided key-value pairs.

    Args:
        chunks:    List of Document objects with metadata.
        **filters: Arbitrary metadata key-value pairs to match.

    Returns:
        Filtered list of Document objects.

    Example:
        filter_chunks(chunks, filename="abc_id_user_guide.pdf", page_number=3)
    """
    if not filters:
        return chunks  # no filters → return everything

    result = []
    for chunk in chunks:
        if all(chunk.metadata.get(key) == value for key, value in filters.items()):
            result.append(chunk)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Exercise 5 — Test Block
# ──────────────────────────────────────────────────────────────────────────────

def run_tests(chunks: list):
    """Run a series of filter tests and print results."""

    DIVIDER = "─" * 60

    print("\n" + DIVIDER)
    print("TEST 1 — All chunks from 'LEAF-1_1_.pdf'")
    print(DIVIDER)
    result = filter_chunks(chunks, filename="LEAF-1_1_.pdf")
    print(f"  Matched {len(result)} chunk(s)")
    for i, c in enumerate(result[:2], 1):
        print(f"  [{i}] page={c.metadata['page_number']} | "
              f"type={c.metadata['source_type']} | "
              f"preview={c.page_content[:80].strip()!r}")

    print("\n" + DIVIDER)
    print("TEST 2 — All chunks from 'abc_id_user_guide.pdf'")
    print(DIVIDER)
    result = filter_chunks(chunks, filename="abc_id_user_guide.pdf")
    print(f"  Matched {len(result)} chunk(s)")
    for i, c in enumerate(result[:2], 1):
        print(f"  [{i}] page={c.metadata['page_number']} | "
              f"preview={c.page_content[:80].strip()!r}")

    print("\n" + DIVIDER)
    print("TEST 3 — Chunks from page 3 of 'abc_id_user_guide.pdf'")
    print(DIVIDER)
    result = filter_chunks(chunks, filename="abc_id_user_guide.pdf", page_number=3)
    print(f"  Matched {len(result)} chunk(s)")
    for i, c in enumerate(result[:2], 1):
        print(f"  [{i}] page={c.metadata['page_number']} | "
              f"preview={c.page_content[:80].strip()!r}")

    print("\n" + DIVIDER)
    print("TEST 4 — All chunks with source_type='notes'")
    print(DIVIDER)
    result = filter_chunks(chunks, source_type="notes")
    print(f"  Matched {len(result)} chunk(s)")

    print("\n" + DIVIDER)
    print("TEST 5 — All chunks with source_type='paper'")
    print(DIVIDER)
    result = filter_chunks(chunks, source_type="paper")
    print(f"  Matched {len(result)} chunk(s)")

    print("\n" + DIVIDER)
    print("TEST 6 — No filter (should return ALL chunks)")
    print(DIVIDER)
    result = filter_chunks(chunks)
    print(f"  Matched {len(result)} chunk(s)  ← total in collection")

    print("\n" + DIVIDER)
    print("TEST 7 — Non-existent page (should return 0 chunks)")
    print(DIVIDER)
    result = filter_chunks(chunks, filename="LEAF-1_1_.pdf", page_number=999)
    print(f"  Matched {len(result)} chunk(s)")

    print()


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── Configuration — your 2 real PDF files ────────────────────────────────
    PDF_CONFIGS = [
        {
            "path":        "LEAF-1_1_.pdf",
            "source_type": "notes",
            "upload_date": str(date.today()),
        },
        {
            "path":        "abc_id_user_guide.pdf",
            "source_type": "paper",
            "upload_date": str(date.today()),
        },
    ]

    print("=" * 60)
    print("  Nunnari Academy — RAG Bootcamp Day 2")
    print("=" * 60)

    # Exercise 1
    print("\n[Exercise 1] Loading PDFs …")
    raw_docs = load_pdfs(PDF_CONFIGS)

    # Exercise 2
    print("\n[Exercise 2] Splitting into chunks …")
    split_pairs = split_documents(raw_docs)

    # Exercise 3
    print("\n[Exercise 3] Attaching metadata …")
    chunks = attach_metadata(split_pairs)

    # Exercises 4 & 5
    print("\n[Exercises 4 & 5] Running filter tests …")
    run_tests(chunks)

    # ── Quick metadata preview ────────────────────────────────────────────────
    print("=" * 60)
    print("  Sample chunk metadata (first 3 chunks)")
    print("=" * 60)
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\nChunk #{i}")
        print(f"  filename    : {chunk.metadata['filename']}")
        print(f"  page_number : {chunk.metadata['page_number']}")
        print(f"  upload_date : {chunk.metadata['upload_date']}")
        print(f"  source_type : {chunk.metadata['source_type']}")
        print(f"  text preview: {chunk.page_content[:100].strip()!r}")
    print()
