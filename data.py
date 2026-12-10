import uuid
from datasets import load_dataset
from qdrant_client import models
from sentence_transformers import SentenceTransformer
import torch

from chunking import german_legal_splitter
from collection import COLLECTION_NAME, ensure_collection_exists, get_qdrant_client
from config import get_dense_model

import queue
import threading

BATCH_SIZE = 128
BUFFER_SIZE = 1024  # Number of chunks to hold in memory before encoding and uploading
ENCODE_BATCH_SIZE = (
    64  # Number of chunks to encode in a single batch for GPU/MPS efficiency
)
UPLOAD_WORKERS = (
    2  # Number of background threads for Qdrant uploads and BM25 calculation
)


def get_existing_doknrs(client, collection_name: str) -> set[str]:
    """Fetches all unique 'doknr' values already present in the Qdrant collection."""
    existing_doknrs = set()
    next_offset = None

    while True:
        records, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=None,
            limit=10000,
            offset=next_offset,
            with_payload=["doknr"],  # Fetch only 'doknr' to minimize network overhead
            with_vectors=False,
        )
        for record in records:
            if record.payload and "doknr" in record.payload:
                existing_doknrs.add(record.payload["doknr"])

        if next_offset is None:
            break

    return existing_doknrs


def upload_worker(task_queue: queue.Queue, client, collection_name: str):
    """Background worker that consumes point batches from the queue and uploads them to Qdrant."""
    while True:
        batch_points = task_queue.get()
        if batch_points is None:  # Shutdown signal
            task_queue.task_done()
            break
        try:
            client.upload_points(
                collection_name=collection_name,
                points=batch_points,
                batch_size=BATCH_SIZE,
                parallel=1,  # Parallelism is already handled by multiple worker threads
                wait=False,  # Do not block waiting for disk indexing before the next batch
            )
        finally:
            task_queue.task_done()


def build_points(
    chunks: list[str],
    dense_vectors: list[list[float]],
    docs: list[dict],
    chunk_indices: list[int],
) -> list[models.PointStruct]:
    """Builds a list of Qdrant PointStruct objects from encoded vectors and metadata."""
    batch_points = []
    for chunk, dense_vector, current_doc, chunk_idx in zip(
        chunks, dense_vectors, docs, chunk_indices
    ):
        point_id = uuid.uuid5(
            uuid.NAMESPACE_DNS, f"{current_doc['doknr']}_{chunk_idx}"
        ).hex

        point = models.PointStruct(
            id=point_id,
            vector={
                # Semantic dense vector representation
                "dense": dense_vector,
                # Lexical sparse vector computed automatically via FastEmbed BM25
                "sparse": models.Document(
                    text=chunk,
                    model="Qdrant/bm25",
                ),
            },
            payload={
                # Core text passed to the LLM during RAG generation
                "text": chunk,
                # Legal hierarchy and citation metadata
                "doc_id": current_doc["id"],
                "chunk_index": chunk_idx,
                "book_code": current_doc["book_code"],
                "kurzue": current_doc["kurzue"],
                "amtabk": current_doc["amtabk"],
                "section": current_doc["section"],
                "title": current_doc["title"],
                # Identifiers for reconstructing source URLs and neighboring sections
                "book_slug": current_doc["book_slug"],
                "slug": current_doc["slug"],
                "doknr": current_doc["doknr"],
                "order": current_doc["order"],
                # Timestamps for tracking legal version validity
                "created_date": current_doc["created_date"],
                "updated_date": current_doc["updated_date"],
            },
        )
        batch_points.append(point)
    return batch_points


def main():
    # At first connect to the Qdrant client and ensure the collection exists or create a new one
    client = get_qdrant_client()
    ensure_collection_exists(client)
    # Load a subset of the German legal dataset from Hugging Face
    ds = load_dataset("openlegaldata/laws-germany", "dump-20260520")
    dense_model = get_dense_model()

    # Limit queue size to 4 batches to prevent OOM if Qdrant upload is slower than GPU encoding
    upload_queue = queue.Queue(maxsize=4)
    workers = []
    for _ in range(UPLOAD_WORKERS):
        t = threading.Thread(
            target=upload_worker,
            args=(upload_queue, client, COLLECTION_NAME),
            daemon=True,
        )
        t.start()
        workers.append(t)

    chunks = []
    docs = []
    chunk_indices = []
    total_uploaded = 0

    existing_doknrs = get_existing_doknrs(client, COLLECTION_NAME)
    print(f"Found {len(existing_doknrs)} already indexed documents. Skipping them...")

    batches_count = 0

    for doc in ds["train"]:
        # Skip documents that have already been indexed based on their 'doknr'
        if doc.get("doknr") in existing_doknrs:
            continue

        # Skip repealed or empty legal sections (e.g., "(weggefallen)" with "-" content)
        content = (doc.get("markdown_content") or "").strip()
        title = (doc.get("title") or "").strip()
        if not content or content == "-" or title in ["(weggefallen)"]:
            continue
        # Skip documents that are just table of contents or index sections
        if doc.get("section") in ["Inhaltsübersicht", "Inhaltsverzeichnis"]:
            continue

        # Split legal document into token-aware chunks with contextual header
        doc_chunks = german_legal_splitter(doc)

        # Append each chunk along with its corresponding document and local chunk index
        for idx, chunk in enumerate(doc_chunks):
            chunks.append(chunk)
            docs.append(doc)
            chunk_indices.append(idx)

        if len(chunks) >= BUFFER_SIZE:
            # Batch-encode chunks for better GPU/MPS throughput
            dense_vectors = dense_model.encode(
                chunks,
                batch_size=ENCODE_BATCH_SIZE,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            batch_points = build_points(chunks, dense_vectors, docs, chunk_indices)

            # Enqueue batch for background upload and immediately continue encoding
            upload_queue.put(batch_points)
            total_uploaded += len(batch_points)

            print(f"Uploading {len(batch_points)} points to '{COLLECTION_NAME}'...")

            # Reset buffers for the next batch
            chunks = []
            docs = []
            chunk_indices = []

            batches_count += 1
            # Increment batch counter and clear GPU/MPS cache every 20 batches to prevent memory issues
            if batches_count > 10:
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                batches_count = 0

    # Process any remaining chunks after the main loop finishes
    if chunks:
        dense_vectors = dense_model.encode(
            chunks,
            batch_size=ENCODE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        batch_points = build_points(chunks, dense_vectors, docs, chunk_indices)
        upload_queue.put(batch_points)
        total_uploaded += len(batch_points)

    # Wait until all background workers finish uploading queued batches
    upload_queue.join()
    for _ in range(UPLOAD_WORKERS):
        upload_queue.put(None)
    for t in workers:
        t.join()

    print(f"Successfully uploaded {total_uploaded} points to '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    print("Initializing Qdrant data upload...")
    main()
