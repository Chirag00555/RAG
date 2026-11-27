from pypdf import PdfReader

PDF_PATH = "docs/jefp107.pdf"
CHUNK_SIZE = 1200
OVERLAP = 200


def split_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split text into overlapping pieces, preferably at a word boundary."""
    if overlap >= chunk_size:
        raise ValueError("OVERLAP must be smaller than CHUNK_SIZE")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # If there is more text, look for a nearby space so we do not cut a word.
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start:
                end = space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Move forward, keeping some of the previous text as overlap.
        start = max(end - overlap, start + 1)

    return chunks


reader = PdfReader(PDF_PATH)
all_chunks = []

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    page_chunks = split_into_chunks(page_text)

    for chunk_number, chunk_text in enumerate(page_chunks, start=1):
        all_chunks.append({
            "page": page_number,
            "chunk": chunk_number,
            "text": chunk_text,
        })

print(f"Created {len(all_chunks)} chunks from {len(reader.pages)} pages.\n")

for item in all_chunks:
    print(f"--- Page {item['page']}, Chunk {item['chunk']} ---")
    print(item["text"])
    print()