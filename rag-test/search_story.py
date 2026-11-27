import chromadb
from sentence_transformers import SentenceTransformer

# Use the same embedding model used when storing the chunks.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Open the local vector database.
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_collection(name="english_story")

while True:
    question = input("\nAsk a question about the story (or type 'quit'): ")

    if question.lower() == "quit":
        break

    # Convert the question into a vector using the same model.
    question_embedding = embedding_model.encode([question]).tolist()

    # Find the 3 most similar story chunks.
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    print("\nRelevant passages:")
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(
            f"\nPage {metadata['page']} "
            f"(distance: {distance:.3f})"
        )
        print(text)