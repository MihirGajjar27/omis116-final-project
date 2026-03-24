import os
from pathlib import Path
from contextlib import asynccontextmanager
import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Query
from qdrant_client import QdrantClient
from transformers import AutoTokenizer

# this iss the config to connect to qdrant and storee embeedded chunsk
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = "chunks_2025"
EMBEDDING_DIM = 384
MAX_LENGTH = 128

tokenizer = None
session = None
qdrant = None

# firstt we need to load the model
def load_model():
    global tokenizer, session
    project_root = Path(__file__).resolve().parents[1]
    best_dir = project_root / "artifacts" / "train_run_mlx_v2" / "best_model"
    model_path = best_dir / "model.onnx"
    tokenizer = AutoTokenizer.from_pretrained(str(best_dir), local_files_only=True)
    available = ort.get_available_providers()
    # in case gpu training doesn't work on my mac we should fallback to cpu
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if "CoreMLExecutionProvider" in available else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(model_path), providers=providers)


# qdrant has a std timeout so i dfined a func to disable it
def disable_qdrant_http_timeout(client: QdrantClient) -> None:
    try:
        remote = getattr(client, "_client", None)
        sync_apis = getattr(remote, "http", None)
        api_client = getattr(sync_apis, "client", None)
        http_client = getattr(api_client, "_client", None)
        if http_client is not None:
            http_client.timeout = httpx.Timeout(None)
    except Exception as e:
        print(f"couldn't disble timeout {e}")


# to embed the text we call this function and it outputss the ndim vector
def embed_text(text: str) -> list[float]:
    encoded = tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LENGTH)
    feeds = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
    }
    if "token_type_ids" in encoded:
        feeds["token_type_ids"] = encoded["token_type_ids"].astype(np.int64)
    _, pooler_output = session.run(["last_hidden_state", "pooler_output"], feeds)
    vector = pooler_output[0].astype(np.float32)
    vector /= np.linalg.norm(vector) + 1e-12
    if vector.shape[0] != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-d embedding, got {vector.shape[0]}")
    return vector.tolist()


def extract_points(result):
    if result is None:
        return []
    if isinstance(result, dict):
        if "points" in result:
            return result.get("points") or []
        if "result" in result:
            return extract_points(result.get("result"))
    if hasattr(result, "points"):
        return extract_points(getattr(result, "points"))
    if hasattr(result, "result"):
        return extract_points(getattr(result, "result"))
    if isinstance(result, list):
        return result
    return []

# thiss is for concurrency, better thorughput
@asynccontextmanager
async def lifespan(_: FastAPI):
    global qdrant
    load_model()
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    disable_qdrant_http_timeout(qdrant)
    yield


app = FastAPI(title="OMIS116 Retrieval API", lifespan=lifespan)


# query endpoint used
@app.get("/query")
def query_chunks(q: str = Query(..., min_length=1), limit: int = Query(10, ge=1, le=50)):
    try:
        vector = embed_text(q)
        result = qdrant.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            timeout=None,
        )
        points = extract_points(result)
        out = []
        for p in points:
            payload = p.get("payload", {}) if isinstance(p, dict) else (getattr(p, "payload", {}) or {})
            score = p.get("score") if isinstance(p, dict) else getattr(p, "score", None)
            out.append(
                {
                    "score": float(score) if score is not None else None,
                    "chunk_id": payload.get("chunk_id"),
                    "fp": payload.get("fp"),
                    "text": payload.get("text"),
                    "year": payload.get("year"),
                }
            )
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
