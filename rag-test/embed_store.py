import os
import re
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader



PDF_PATH = "docs/jefp107.pdf"
CHUNK_SIZE = 1200
OVERLAP = 200


def split_into_chunks(text, max_chars=1400):
    """Join wrapped PDF lines into paragraphs, then group paragraphs."""
    raw_paragraphs = re.split(r"\n\s*\n", text)

    paragraphs = []
    for paragraph in raw_paragraphs:
        # A single paragraph may be wrapped across several PDF lines.
        paragraph = re.sub(r"\s*\n\s*", " ", paragraph).strip()
        if paragraph:
            paragraphs.append(paragraph)

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if current_chunk and len(current_chunk) + len(paragraph) + 1 > max_chars:
            chunks.append(current_chunk)
            current_chunk = ""

        if current_chunk:
            current_chunk += "\n" + paragraph
        else:
            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# Read the PDF and create chunks, preserving page numbers.
reader = PdfReader(PDF_PATH)
documents = []
metadatas = []
ids = []

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""
    page_chunks = split_into_chunks(page_text)

    for chunk_number, chunk_text in enumerate(page_chunks, start=1):
        documents.append(chunk_text)
        metadatas.append({
            "source": "jefp107.pdf",
            "page": page_number,
            "chunk": chunk_number,
        })
        ids.append(f"page-{page_number}-chunk-{chunk_number}")

        print(f"\n--- Page {page_number}, Chunk {chunk_number} ---")
        print(chunk_text)

if not documents:
    raise RuntimeError("No text was extracted from the PDF.")

print(f"Creating embeddings for {len(documents)} chunks...")

# Ask OpenAI to convert each text chunk into a vector.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedding_model.encode(documents).tolist()

# Save the text, vectors, and page information on this computer.
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_or_create_collection(name="english_story")

# Remove old copies of these IDs so rerunning the script updates them.
existing = collection.get(ids=ids)
if existing["ids"]:
    collection.delete(ids=existing["ids"])

collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=embeddings,
)

print(f"Saved {len(documents)} chunks in the local ./chroma_db folder.")