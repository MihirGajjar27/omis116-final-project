import os
import uuid
from typing import Iterable, Set
from lib import helpers
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "chunks_2025")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "chunks")
TARGET_YEAR = int(os.getenv("TARGET_YEAR", "2025"))
EMBEDDING_DIM = 384
MONGO_BATCH_SIZE = int(os.getenv("MONGO_BATCH_SIZE", "128"))
QDRANT_UPSERT_BATCH = int(os.getenv("QDRANT_UPSERT_BATCH", "128"))


def embed_text(text):
    project_root = Path(__file__).resolve().parents[1]
    best_dir = project_root / "artifacts" / "train_run_mlx_v2" / "best_model"
    model_path = best_dir / "model.onnx"

    if not hasattr(embed_text, "_tokenizer"):
        embed_text._tokenizer = AutoTokenizer.from_pretrained(str(best_dir), local_files_only=True)
        available = ort.get_available_providers()
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if "CoreMLExecutionProvider" in available else ["CPUExecutionProvider"]
        embed_text._session = ort.InferenceSession(str(model_path), providers=providers)

    encoded = embed_text._tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        max_length=128,
    )
    feeds = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    if "token_type_ids" in encoded:
        feeds["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)

    _, pooler_output = embed_text._session.run(["last_hidden_state", "pooler_output"], feeds)
    vector = pooler_output[0].astype(np.float32)
    vector /= np.linalg.norm(vector) + 1e-12

    if vector.shape[0] != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-d embedding, got {vector.shape[0]}.")
    return vector.tolist()


def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def ensure_qdrant_collection(client):
    if not client.collection_exists(QDRANT_COLLECTION):
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM,
                distance=models.Distance.COSINE,
            ),
        )
        print(f"created coll {QDRANT_COLLECTION}")
    else:
        print(f"using existing coll {QDRANT_COLLECTION}")

    ensure_payload_indexes(client)


def ensure_payload_indexes(client):
    indexes = [
        ("year", models.PayloadSchemaType.INTEGER),
        ("chunk_id", models.PayloadSchemaType.KEYWORD),
    ]
    for field_name, field_schema in indexes:
        try:
            client.create_payload_index(
                collection_name=QDRANT_COLLECTION,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )
        except UnexpectedResponse as e:
            exit(-1)


def parse_year(value):
    try:
        return int(value)
    except Exception:
        return None


def point_id_for_chunk(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"omis116:{chunk_id}"))


def load_existing_chunk_ids(client):
    def scroll_chunk_ids(scroll_filter, filter_year_locally):
        found: Set[str] = set()
        offset = None
        while True:
            records, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=scroll_filter,
                limit=1000,
                offset=offset,
                with_payload=["chunk_id", "year"],
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                if filter_year_locally and parse_year(payload.get("year")) != TARGET_YEAR:
                    continue
                chunk_id = str(payload.get("chunk_id", "")).strip()
                if chunk_id:
                    found.add(chunk_id)
            if offset is None:
                break
        return found

    existing = set()
    year_filter = models.Filter(
        must=[models.FieldCondition(key="year", match=models.MatchValue(value=TARGET_YEAR))]
    )
    try:
        existing = scroll_chunk_ids(scroll_filter=year_filter)
    except UnexpectedResponse as e:
        content = (getattr(e, "content", b"") or b"").decode("utf-8", "ignore")
        if "Index required but not found" in content and "year" in content:
            print("warning: qdrant year index not ready; falling back to unfiltered dedupe scan")
            existing = scroll_chunk_ids(scroll_filter=None, filter_year_locally=True)
        else:
            raise
    return existing


def iter_mongo_chunks(chunks):
    cursor = chunks.find({"year": TARGET_YEAR, "text": {"$type": "string", "$ne": ""}}, {"chunk_id": 1, "text": 1, "fp": 1, "year": 1}, no_cursor_timeout=True ).batch_size(MONGO_BATCH_SIZE)
    try:
        for doc in cursor:
            yield doc
    finally:
        cursor.close()


def flush_points(client, points):
    if points:
        client.upsert(collection_name=QDRANT_COLLECTION, points=points, wait=True)


def main():
    db = helpers.get_mongodb()
    chunks = db[MONGO_COLLECTION]
    client = get_qdrant_client()

    ensure_qdrant_collection(client)
    existing_chunk_ids = load_existing_chunk_ids(client)
    print(f"existing 2026 chunk_ids in qdrant {len(existing_chunk_ids)}")

    scanned = 0
    queued = 0
    inserted = 0
    skipped_duplicate = 0
    skipped_invalid = 0
    embed_errors = 0
    points_batch: list[models.PointStruct] = []

    for doc in iter_mongo_chunks(chunks):
        scanned += 1

        chunk_id = str(doc.get("chunk_id", "")).strip()
        text = doc.get("text", "")
        fp = str(doc.get("fp", "")).strip()

        if not chunk_id or not text or not fp:
            skipped_invalid += 1
            continue

        if chunk_id in existing_chunk_ids:
            skipped_duplicate += 1
            continue

        try:
            embedding = embed_text(text)
        except Exception as e:
            embed_errors += 1
            print(f"embed_error chunk_id={chunk_id} error={e}")
            continue

        points_batch.append(
            models.PointStruct(
                id=point_id_for_chunk(chunk_id),
                vector=embedding,
                payload={
                    "chunk_id": chunk_id,
                    "year": TARGET_YEAR,
                    "fp": fp,
                    "text": text,
                },
            )
        )
        existing_chunk_ids.add(chunk_id)
        queued += 1

        if len(points_batch) >= QDRANT_UPSERT_BATCH:
            flush_points(client, points_batch)
            inserted += len(points_batch)
            points_batch = []

        if scanned % 100 == 0:
            print(
                f"progress scanned {scanned} queued {queued} inserted {inserted} "
                f"skipped duplicate {skipped_duplicate} skipped invalid {skipped_invalid} "
                f"embed errors={embed_errors}"
            )

    if points_batch:
        flush_points(client, points_batch)
        inserted += len(points_batch)

    print("done :)")

if __name__ == "__main__":
    main()
