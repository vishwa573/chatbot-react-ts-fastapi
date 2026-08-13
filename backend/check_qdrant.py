from qdrant_client import QdrantClient

qdrant = QdrantClient(path="./qdrant_db")

COLLECTION_NAME = "chat_documents"

results, _ = qdrant.scroll(
    collection_name=COLLECTION_NAME,
    scroll_filter=None,
    limit=1000,
    with_payload=True,
    with_vectors=False,
)

for point in results:
    payload = point.payload or {}
    text = payload.get("text", "")

    if "Mohamad Abou Ali" in text:
        print("\nFOUND!")
        print("ID:", point.id)
        print("Filename:", payload.get("filename"))
        print("Chunk index:", payload.get("chunk_index"))
        print("Chunk type:", payload.get("chunk_type"))
        print("Section:", payload.get("section_title"))
        print("TEXT:")
        print(text)