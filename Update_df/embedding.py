import os
import chromadb
import pandas as pd

# ── DATA INGESTION SETUP ────────────────────────────────────────────────────
# Resolve cross-platform system file paths to safely load the primary book dataset
target_path = os.path.join(os.getcwd(), "data")
file_path = os.path.join(target_path, "books.csv")
books = pd.read_csv(file_path)


def initialize_vector_db(batch_size: int = 2000) -> chromadb.Collection:
    """
    Builds and persists the vector DB using ChromaDB's default embedding function.
    Run this once standalone, then comment out the call at the bottom.
    """
    # Initialize a local disk-backed persistent storage engine for vectors.
    # Spins up an on-disk SQLite metadata catalog along with an HNSW index directory structure.
    client = chromadb.PersistentClient(path="../chroma_db")
    collection = client.get_or_create_collection(name="books_vector")

    # Idempotency Guard: Verifies if vector assets have already been stored on-disk.
    # This prevents running heavy mathematical re-indexing steps on an existing database.
    if collection.count() > 0:
        print(f"Already populated ({collection.count()} books). Skipping.")
        return collection

    print("Embedding books for the first time...")

    # Data Type Normalization: Explicitly cast indices to standard native 64-bit integers
    # to maintain strict data schema consistency inside the document database layer.
    books["isbn13"] = books["isbn13"].astype(int)

    # Extract data columns into flat Python array sequences for sequential chunk batching
    description_list = books["tagged_description"].tolist()
    metadata = [{"isbn13": int(isbn)} for isbn in books["isbn13"].tolist()]
    ids = books["isbn13"].astype(str).tolist()

    # ── BATCH INFERENCE AND ADDITION LOOP ────────────────────────────────────
    # Step through data lists using a sliding stride window size equal to `batch_size`.
    # Batching text data avoids saturating client payload limits and prevents high-memory runtime allocation crashes.
    for i in range(0, len(description_list), batch_size):
        # Slice, convert, and commit chunk intervals to the persistent collection.
        # This call implicitly handles vectorization via ChromaDB's default embedding function
        # (ONNX MiniLM-L6-v2) before indexing document entries.
        collection.add(
            documents=description_list[i: i + batch_size],
            metadatas=metadata[i: i + batch_size],
            ids=ids[i: i + batch_size],
        )
        print(f"  {min(i + batch_size, len(description_list))}/{len(description_list)} books embedded...")

    print("Done.")
    return collection


def get_vector_db() -> chromadb.Collection:
    """
    Connects to the existing persisted collection.
    Call initialize_vector_db() first if DB doesn't exist yet.
    """
    # Connect directly to the existing local directory database.
    # Reads established HNSW index binaries back into memory for immediate, low-latency similarity queries.
    client = chromadb.PersistentClient(path="../chroma_db")
    return client.get_collection(name="books_vector")

# ── Run once to build DB, then comment out ──────────────────────────────────
# initialize_vector_db()