import csv
import json
import math
import os
import random
import re
import time
import traceback

import numpy as np
from pymongo import MongoClient
from tqdm.auto import tqdm

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_embedding_models.embedding import EmbeddingModel, pool
from mlx_embedding_models.registry import registry as embed_registry

# Config stuff
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DB = 'omis116'
MONGODB_COLLECTION = 'chunks'

TRAIN_DISTILL_FIELD = 'distill_v3'
TRAIN_STUDENT_MODEL = 'bge-small'
TRAIN_OUTPUT_DIR = '../artifacts/train_run_mlx_v2'

TRAIN_END_YEAR = 2023
VAL_YEAR = 2024

TRAIN_EPOCHS = 1
TRAIN_BATCH_SIZE = 16
TRAIN_LEARNING_RATE = float(3e-5)
TRAIN_WEIGHT_DECAY = 0.01
TRAIN_WARMUP_RATIO = 0.1
TRAIN_MAX_SEQ_LENGTH = 128
TRAIN_TEMPERATURE = 0.05
TRAIN_SYMMETRIC_LOSS = 1
TRAIN_MAX_GRAD_NORM = 1.0

TRAIN_MAX_TRAIN_EXAMPLES = 500000
TRAIN_MAX_VAL_EXAMPLES = 1024

TRAIN_LOG_EVERY_STEPS = 25
TRAIN_SIM_STATS_EVERY_STEPS = 100
TRAIN_EVAL_EVERY_STEPS = 100
TRAIN_EVAL_EVERY_EXAMPLES = 0
TRAIN_LOSS_EARLY_STOPPING = True
TRAIN_LOSS_EARLY_STOPPING_PATIENCE = 20
TRAIN_LOSS_EARLY_STOPPING_MIN_DELTA = float(1e-4)
TRAIN_MIN_LOSS_BEFORE_EARLY_STOP = 0.1
TRAIN_VAL_OVER_TRAIN_STOP_RATIO = float("3.s0")
TRAIN_SEED = 42
TRAIN_DEBUG_LOG_EVERY_ANCHORS = 2000
TRAIN_DEBUG_LOG_BATCH_PIPELINE = True
TRAIN_TQDM = True
TRAIN_VAL_BATCH_SIZE = 16
TRAIN_VAL_MAX_BATCHES = 0
TRAIN_PRIMARY_METRIC = 'val_mrr_at_10'
TRAIN_EARLY_STOPPING = True
TRAIN_EARLY_STOPPING_PATIENCE = 20
TRAIN_EARLY_STOPPING_MIN_DELTA = float('1e-4')

MONGO_CURSOR_BATCH_SIZE = 256

TRAIN_FREEZE_EMBEDDINGS = True
TRAIN_FREEZE_FIRST_N_LAYERS = 4
TRAIN_MODEL_DTYPE = 'bfloat16'

TRAIN_REQUIRE_MLX = True
TRAIN_REQUIRE_GPU = True
TRAIN_PREFLIGHT_ONLY = False
TRAIN_MAX_IN_MEMORY_CHUNKS = 10000


class PairBatch:
    def __init__(self, queries, positives):
        self.queries = queries
        self.positives = positives

# for loggging
def logStep(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


# get the iso time
def nowIso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensureDir(path):
    os.makedirs(path, exist_ok=True)


def setSeed(seed):
    random.seed(seed)
    np.random.seed(seed)


# helps get mongodb coll
def getColllection():
    client = MongoClient(MONGODB_URI)
    return client[MONGODB_DB][MONGODB_COLLECTION]


def nestedGet(d, keys, default=None):
    cur = d
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def cleanTxt(text):
    if not text:
        return ""
    return " ".join(str(text).replace("\x00", " ").split()).strip()

# i noticed that mlx deprecated the metal.clear_cache so i used mx.clear_cache insteasd
def clearCache(mx):
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()


def anchorChunkSize():
    return max(1, min(MONGO_CURSOR_BATCH_SIZE, TRAIN_MAX_IN_MEMORY_CHUNKS))


def makeAnchorFiltre(split):
    base = {
        "status": "ok",
        "text": {"$exists": True, "$type": "string", "$ne": ""},
        f"{TRAIN_DISTILL_FIELD}.pseudo_query": {"$exists": True, "$type": "string", "$ne": ""},
        f"{TRAIN_DISTILL_FIELD}.teacher_pos_chunk_id": {"$exists": True, "$type": "string", "$ne": ""},
    }


    if split == "train":
        base["year"] = {"$lte": TRAIN_END_YEAR}
    elif split == "val":
        base["year"] = VAL_YEAR
    else:
        raise ValueError(f"not supported asplit: {split}")

    return base


def countAnchors(collection, split):
    t0 = time.time()
    logStep(f"Counting {split} anchors..")
    n = int(collection.count_documents(makeAnchorFiltre(split)))
    logStep(f"Counted {split} anchors: {n:,} (elapsed={time.time() - t0:.1f}s)")
    return n


def iterAnchorDocs(collection, split, max_examples):
    projection = {
        "_id": 1,
        "chunk_id": 1,
        "year": 1,
        TRAIN_DISTILL_FIELD: 1,
    }

    cursor = collection.find(
        makeAnchorFiltre(split),
        projection=projection,
        no_cursor_timeout=True,
    ).batch_size(anchorChunkSize())

    emitted = 0
    try:
        logStep(
            f"opening {split} anchor cursor "
            f"(cursor_batch_size {anchorChunkSize()}, max_examples {max_examples})"
        )
        for doc in cursor:
            if max_examples > 0 and emitted >= max_examples:
                break
            emitted += 1
            if TRAIN_DEBUG_LOG_EVERY_ANCHORS > 0 and emitted % TRAIN_DEBUG_LOG_EVERY_ANCHORS == 0:
                logStep(f"{split} cursor progress: yielded {emitted:,} anchors")
            yield doc
    finally:
        cursor.close()
        logStep(f"Closed {split} anchor cursor after yielding {emitted:,} anchors")


# builds up the pairs
def buildPairs_fromAnchors(collection, anchors):
    if not anchors:
        return PairBatch([], [])
    t0 = time.time()

    needed_chunk_ids = set()
    parsed_rows = []

    for doc in anchors:
        d = doc.get(TRAIN_DISTILL_FIELD, {})
        query = cleanTxt(d.get("pseudo_query"))
        pos_id = cleanTxt(d.get("teacher_pos_chunk_id"))
        if not query or not pos_id:
            continue

        needed_chunk_ids.add(pos_id)
        parsed_rows.append((query, pos_id))

    if not parsed_rows:
        if TRAIN_DEBUG_LOG_BATCH_PIPELINE:
            logStep(
                f"Pair build skipped: anchors={len(anchors):,} "
                f"valid_rows=0 elapsed={time.time() - t0:.2f}s"
            )
        return PairBatch([], [])

    text_by_chunk = {}
    if needed_chunk_ids:
        docs = collection.find(
            {"chunk_id": {"$in": list(needed_chunk_ids)}},
            {"_id": 0, "chunk_id": 1, "text": 1},
        )
        for d in docs:
            chunk_id = cleanTxt(d.get("chunk_id"))
            text = cleanTxt(d.get("text"))
            if chunk_id and text:
                text_by_chunk[chunk_id] = text

    queries, positives = [], []
    for query, pos_id in parsed_rows:
        pos_text = text_by_chunk.get(pos_id, "")
        if not pos_text:
            continue
        queries.append(query)
        positives.append(pos_text)

    out = PairBatch(queries, positives)
    if TRAIN_DEBUG_LOG_BATCH_PIPELINE:
        logStep(
            f"Pair build: anchors={len(anchors):,} parsed={len(parsed_rows):,} "
            f"resolved_text_ids={len(text_by_chunk):,} pairs={len(out.queries):,} "
            f"elapsed={time.time() - t0:.2f}s"
        )
    return out


def iterPairBatches(
    collection,
    split,
    max_examples,
    batch_size,
):
    logStep(
        f"Starting {split} pair pipeline "
        f"(batch_size={batch_size}, max_examples={max_examples}, "
        f"anchor_chunk={anchorChunkSize()})"
    )
    anchors_buffer = []
    pair_buffer_q = []
    pair_buffer_p = []

    for anchor in iterAnchorDocs(collection, split=split, max_examples=max_examples):
        anchors_buffer.append(anchor)
        if len(anchors_buffer) < anchorChunkSize():
            continue

        t = buildPairs_fromAnchors(collection, anchors_buffer)
        anchors_buffer = []

        pair_buffer_q.extend(t.queries)
        pair_buffer_p.extend(t.positives)
        if len(pair_buffer_q) > TRAIN_MAX_IN_MEMORY_CHUNKS:
            raise RuntimeError(
                "In-memory pair buffer exceeded TRAIN_MAX_IN_MEMORY_CHUNKS. "
                f"buffer={len(pair_buffer_q)} cap={TRAIN_MAX_IN_MEMORY_CHUNKS}. "
                "Reduce TRAIN_BATCH_SIZE or MONGO_CURSOR_BATCH_SIZE."
            )

        while len(pair_buffer_q) >= batch_size:
            yield PairBatch(
                queries=pair_buffer_q[:batch_size],
                positives=pair_buffer_p[:batch_size],
            )
            pair_buffer_q = pair_buffer_q[batch_size:]
            pair_buffer_p = pair_buffer_p[batch_size:]

    if anchors_buffer:
        t = buildPairs_fromAnchors(collection, anchors_buffer)
        pair_buffer_q.extend(t.queries)
        pair_buffer_p.extend(t.positives)
        if len(pair_buffer_q) > TRAIN_MAX_IN_MEMORY_CHUNKS:
            raise RuntimeError(
                "In-memory pair buffer exceeded TRAIN_MAX_IN_MEMORY_CHUNKS. "
                f"buffer={len(pair_buffer_q)} cap={TRAIN_MAX_IN_MEMORY_CHUNKS}. "
                "Reduce TRAIN_BATCH_SIZE or MONGO_CURSOR_BATCH_SIZE."
            )

    while len(pair_buffer_q) >= batch_size:
        yield PairBatch(
            queries=pair_buffer_q[:batch_size],
            positives=pair_buffer_p[:batch_size],
        )
        pair_buffer_q = pair_buffer_q[batch_size:]
        pair_buffer_p = pair_buffer_p[batch_size:]
    logStep(f"Finished {split} pair pipeline")


def isQuantized_checkpointName(model_name):
    return bool(re.search(r"-(?:[468])bit\b", model_name.strip().lower()))


def loadEmbedingWrapper(EmbeddingModel, registry):
    model_name = TRAIN_STUDENT_MODEL.strip()
    if isQuantized_checkpointName(model_name):
        raise ValueError("Quantized so not best to train we need to switch to bf16 or 32 i think")

    if model_name in registry:
        return EmbeddingModel.from_registry(model_name)

    return EmbeddingModel.from_pretrained(model_name)


# this function helps instnatiate the model
def initMlxAndModel():
    # I prefer gpu I read up on mlx docs its much faster than cpu training
    try:
        mx.set_default_device(mx.gpu)
    except Exception as e:
        if TRAIN_REQUIRE_GPU:
            raise RuntimeError(f"couldn't set mlx device to the gpu error -- {e}")

    wrapper = loadEmbedingWrapper(EmbeddingModel, embed_registry)
    requested_dtype = TRAIN_MODEL_DTYPE
    if requested_dtype in {"float8", "fp8"}:
        fp8_dtype = None
        for attr in ("float8_e4m3fn", "float8_e5m2", "float8"):
            if hasattr(mx, attr):
                fp8_dtype = getattr(mx, attr)
                break
        if fp8_dtype is not None:
            try:
                wrapper.model.set_dtype(fp8_dtype)
                logStep(f"Applied requested model dtype: {requested_dtype}")
            except Exception as e:
                logStep(f"Could not set model dtype={requested_dtype}: {e}. Falling back to float16.")
                try:
                    wrapper.model.set_dtype(mx.float16)
                except Exception:
                    pass
        else:
            logStep(
                f"Requested TRAIN_MODEL_DTYPE={requested_dtype}, but FP8 dtype is unavailable in this MLX build. "
                "Falling back to float16."
            )
            try:
                wrapper.model.set_dtype(mx.float16)
            except Exception:
                pass
    elif requested_dtype == "float16":
        try:
            wrapper.model.set_dtype(mx.float16)
        except Exception:
            pass
    elif requested_dtype == "float32":
        try:
            wrapper.model.set_dtype(mx.float32)
        except Exception:
            pass
    elif requested_dtype in {"bfloat16", "bf16"}:
        try:
            wrapper.model.set_dtype(mx.bfloat16)
        except Exception:
            pass

    return mx, nn, optim, pool, wrapper


# Runs applyFreezing logic.
def applyFreezing(wrapper):
    model = wrapper.model
    logStep(
        f"Applying freezing: freeze_embeddings={TRAIN_FREEZE_EMBEDDINGS} "
        f"freeze_first_n_layers={TRAIN_FREEZE_FIRST_N_LAYERS}"
    )
    # sometimes the mlx embeddings models classes don't call the Module.__init__ which means freeze will fail
    # as no grad is missing so set these attribtues explicitly below
    if hasattr(model, "apply_to_modules"):
        model.apply_to_modules(
            lambda _, m: (
                setattr(m, "_no_grad", getattr(m, "_no_grad", set())),
                setattr(m, "_training", getattr(m, "_training", True)),
            )
        )

    if TRAIN_FREEZE_EMBEDDINGS and hasattr(model, "embeddings"):
        model.embeddings.freeze()

    if TRAIN_FREEZE_FIRST_N_LAYERS > 0 and hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
        freeze_n = min(TRAIN_FREEZE_FIRST_N_LAYERS, len(model.encoder.layers))
        for i in range(freeze_n):
            model.encoder.layers[i].freeze()
    logStep("Freezing complete.")


# Runs tokenizeBatch logic.
def tokenizeBatch(
    mx,
    tokenizer,
    texts,
    max_length,
    mask_dtype=None,
):
    tok = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
    )

    batch = {
        "input_ids": mx.array(np.asarray(tok["input_ids"], dtype=np.int32)),
        "attention_mask": mx.array(
            np.asarray(tok["attention_mask"], dtype=np.float32)
        ),
    }

    if "token_type_ids" in tok:
        batch["token_type_ids"] = mx.array(np.asarray(tok["token_type_ids"], dtype=np.int32))

    if mask_dtype is not None:
        batch["attention_mask"] = batch["attention_mask"].astype(mask_dtype)

    return batch


# Runs encodeTexts logic.
def encodeTexts(mx, pool_fn, wrapper, texts, max_length):
    model_dtype = wrapper.model.embeddings.word_embeddings.weight.dtype
    batch = tokenizeBatch(
        mx,
        wrapper.tokenizer,
        texts,
        max_length=max_length,
        mask_dtype=model_dtype,
    )
    hidden, pooled = wrapper.model(**batch)
    embs = pool_fn(
        wrapper.pooling_strategy,
        wrapper.normalize,
        hidden,
        pooled,
        mask=batch.get("attention_mask"),
        apply_ln=wrapper.apply_ln,
    )
    return embs


# compute the in batch contrastive loss and i use fp32 in calculations
# i read this on a medium blog that higher fp leads to slightly higher accuracy but it comes at the cost of training time
def contrastiveInbatchLoss(mx, q, p, temperature, symmetric):
    qf = q.astype(mx.float32)
    pf = p.astype(mx.float32)
    logits = mx.matmul(qf, mx.transpose(pf)) / max(temperature, 1e-6)
    batch_size = int(qf.shape[0])
    eye = mx.eye(batch_size, dtype=mx.float32)

    row_log_probs = logits - mx.logsumexp(logits, axis=1, keepdims=True)
    row_loss = -mx.mean(mx.sum(eye * row_log_probs, axis=1))
    if not symmetric:
        return row_loss, logits

    col_log_probs = logits - mx.logsumexp(logits, axis=0, keepdims=True)
    col_loss = -mx.mean(mx.sum(eye * col_log_probs, axis=0))
    return 0.5 * (row_loss + col_loss), logits


# to calculate the similarity stats for each batch again in fp32
def batchSimilarityStats(mx, q, p):
    qf = q.astype(mx.float32)
    pf = p.astype(mx.float32)
    scores = mx.matmul(qf, mx.transpose(pf))
    mx.eval(scores)
    score_np = np.asarray(scores)
    batch_size = score_np.shape[0]
    if batch_size == 0:
        return 0.0, 0.0, 0.0
    pos = np.diag(score_np)
    if batch_size == 1:
        neg = np.zeros_like(pos)
    else:
        neg = (score_np.sum(axis=1) - pos) / float(batch_size - 1)
    pos_mean = float(np.mean(pos))
    neg_mean = float(np.mean(neg))
    return pos_mean, neg_mean, pos_mean - neg_mean


def evaluateVal(
    mx,
    pool_fn,
    wrapper,
    collection,
    epoch,
    expected_batches,
    max_batches = 0,
):
    wrapper.model.eval()

    total_queries = 0
    total_weighted_loss = 0.0
    total_loss_queries = 0
    all_ranks = []
    recall_1_hits = 0
    recall_5_hits = 0
    recall_10_hits = 0
    mrr10_sum = 0.0
    ndcg10_sum = 0.0
    seen_batches = 0
    finite_loss_batches = 0
    non_finite_loss_batches = 0

    val_iter = iterPairBatches(
        collection,
        split="val",
        max_examples=TRAIN_MAX_VAL_EXAMPLES,
        batch_size=TRAIN_VAL_BATCH_SIZE,
    )
    if TRAIN_TQDM:
        val_iter = tqdm(
            val_iter,
            total=max(1, expected_batches),
            desc=f"val e{epoch}",
            leave=False,
            dynamic_ncols=True,
            colour="red",
        )

    for i, batch in enumerate(val_iter):
        q = encodeTexts(mx, pool_fn, wrapper, batch.queries, TRAIN_MAX_SEQ_LENGTH)
        p = encodeTexts(mx, pool_fn, wrapper, batch.positives, TRAIN_MAX_SEQ_LENGTH)
        loss, logits = contrastiveInbatchLoss(
            mx,
            q,
            p,
            temperature=TRAIN_TEMPERATURE,
            symmetric=TRAIN_SYMMETRIC_LOSS,
        )
        mx.eval(loss, logits)
        batch_size = int(logits.shape[0])
        if batch_size == 0:
            continue

        score_np = np.asarray(logits)
        ranking = np.argsort(-score_np, axis=1)
        target_indices = np.arange(batch_size).reshape(-1, 1)
        ranks = np.argmax(ranking == target_indices, axis=1) + 1

        loss_f = float(loss.item())
        if np.isfinite(loss_f):
            total_weighted_loss += loss_f * batch_size
            total_loss_queries += batch_size
            finite_loss_batches += 1
        else:
            non_finite_loss_batches += 1
        total_queries += batch_size
        seen_batches += 1
        all_ranks.extend(ranks.tolist())
        recall_1_hits += int(np.sum(ranks <= 1))
        recall_5_hits += int(np.sum(ranks <= 5))
        recall_10_hits += int(np.sum(ranks <= 10))
        mrr10_sum += float(np.sum(np.where(ranks <= 10, 1.0 / ranks, 0.0)))
        ndcg10_sum += float(np.sum(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)))

        if TRAIN_TQDM and hasattr(val_iter, "set_postfix"):
            val_iter.set_postfix(
                loss=(
                    f"{(total_weighted_loss / max(1, total_loss_queries)):.4f}"
                    if total_loss_queries > 0
                    else "nan"
                ),
                r10=f"{(recall_10_hits / max(1, total_queries)):.4f}",
                mrr10=f"{(mrr10_sum / max(1, total_queries)):.4f}",
            )

        if max_batches > 0 and (i + 1) >= max_batches:
            break

        clearCache(mx)

    if TRAIN_TQDM and hasattr(val_iter, "close"):
        val_iter.close()

    if total_queries == 0:
        return {
            "val_loss": 0.0,
            "val_recall_at_1": 0.0,
            "val_recall_at_5": 0.0,
            "val_recall_at_10": 0.0,
            "val_mrr_at_10": 0.0,
            "val_ndcg_at_10": 0.0,
            "val_median_rank": 0.0,
            "val_mean_rank": 0.0,
            "val_queries": 0.0,
            "val_batches": 0.0,
            "val_finite_loss_batches": 0.0,
            "val_non_finite_loss_batches": 0.0,
            "val_loss_queries": 0.0,
        }

    return {
        "val_loss": (total_weighted_loss / total_loss_queries) if total_loss_queries > 0 else float("nan"),
        "val_recall_at_1": recall_1_hits / total_queries,
        "val_recall_at_5": recall_5_hits / total_queries,
        "val_recall_at_10": recall_10_hits / total_queries,
        "val_mrr_at_10": mrr10_sum / total_queries,
        "val_ndcg_at_10": ndcg10_sum / total_queries,
        "val_median_rank": float(np.median(np.asarray(all_ranks))),
        "val_mean_rank": float(np.mean(np.asarray(all_ranks))),
        "val_queries": float(total_queries),
        "val_batches": float(seen_batches),
        "val_finite_loss_batches": float(finite_loss_batches),
        "val_non_finite_loss_batches": float(non_finite_loss_batches),
        "val_loss_queries": float(total_loss_queries),
    }


def linearWarmup_decayLr(step, total_steps, base_lr, warmup_ratio):
    if total_steps <= 0:
        return base_lr

    warmup_steps = max(1, int(total_steps * max(0.0, min(1.0, warmup_ratio))))

    if step < warmup_steps:
        return base_lr * (float(step + 1) / float(warmup_steps))

    denom = max(1, total_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(denom)
    return base_lr * max(0.0, 1.0 - progress)


def saveJson(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# for logging since i save to csv to make the charts later
def appendCsv(path, row, headers):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def appendJsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def saveCheckpiont(
    wrapper,
    out_dir,
    epoch,
    global_step,
    is_best,
    best_metric_name,
    best_metric_value,
):
    ckpt_dir = os.path.join(out_dir, "best_model" if is_best else f"checkpoint_epoch_{epoch}")
    ensureDir(ckpt_dir)

    # MLX-native weights
    wrapper.model.save_weights(os.path.join(ckpt_dir, "model_weights.safetensors"))

    # Tokenizer + metadata for restore.
    wrapper.tokenizer.save_pretrained(ckpt_dir)
    saveJson(
        os.path.join(ckpt_dir, "training_meta.json"),
        {
            "base_student_model": TRAIN_STUDENT_MODEL,
            "distill_field": TRAIN_DISTILL_FIELD,
            "max_seq_length": TRAIN_MAX_SEQ_LENGTH,
            "saved_at": nowIso(),
            "epoch": epoch,
            "global_step": global_step,
            "best_metric_name": best_metric_name,
            "best_metric_value": best_metric_value,
        },
    )


# Runs runTrain logic.
def runTrain():
    missngEnv = [k for k, v in [("MONGODB_URI", MONGODB_URI)] if not v]
    setSeed(TRAIN_SEED)
    ensureDir(TRAIN_OUTPUT_DIR)

    logStep("STARTING TRAINING :))")
    logStep(f"mongo -- {MONGODB_URI}")
    logStep(f"db -- {MONGODB_DB}")
    logStep(f"db.col -- {MONGODB_COLLECTION}")
    logStep(f"the field to dsistill{TRAIN_DISTILL_FIELD}")
    logStep(f"studnet model -- {TRAIN_STUDENT_MODEL}")
    logStep(f"ouput directory -- {TRAIN_OUTPUT_DIR}")
    logStep(f"model data type -- {TRAIN_MODEL_DTYPE}")

    mx, nn, optim, pool_fn, wrapper = initMlxAndModel()
    collection = getColllection()

    test_emb = encodeTexts(mx, pool_fn, wrapper, ["hello world"], TRAIN_MAX_SEQ_LENGTH)
    mx.eval(test_emb)
    if TRAIN_PREFLIGHT_ONLY:
        logStep("TRAIN_PREFLIGHT_ONLY=1, exiting after preflight.")
        return

    applyFreezing(wrapper)

    train_count = countAnchors(collection, "train")
    val_count = countAnchors(collection, "val")

    effective_train_examples = min(train_count, TRAIN_MAX_TRAIN_EXAMPLES) if TRAIN_MAX_TRAIN_EXAMPLES > 0 else train_count
    effective_val_examples = min(val_count, TRAIN_MAX_VAL_EXAMPLES) if TRAIN_MAX_VAL_EXAMPLES > 0 else val_count
    steps_per_epoch = max(1, effective_train_examples // max(1, TRAIN_BATCH_SIZE))
    val_expected_steps = max(1, effective_val_examples // max(1, TRAIN_VAL_BATCH_SIZE))
    total_steps = max(1, steps_per_epoch * max(1, TRAIN_EPOCHS))

    # i decided to use AdamW as an optimizer since it improved the models generalization
    # capabilities by decoupling weight decay reg. right from the gradient update step.
    optimizer = optim.AdamW(
        learning_rate=TRAIN_LEARNING_RATE,
        weight_decay=TRAIN_WEIGHT_DECAY,
    )

    config_out = {
        "mongodb_uri": MONGODB_URI,
        "mongodb_db": MONGODB_DB,
        "mongodb_collection": MONGODB_COLLECTION,
        "distill_field": TRAIN_DISTILL_FIELD,
        "student_model": TRAIN_STUDENT_MODEL,
        "output_dir": TRAIN_OUTPUT_DIR,
        "train_end_year": TRAIN_END_YEAR,
        "val_year": VAL_YEAR,
        "epochs_max": TRAIN_EPOCHS,
        "batch_size_train": TRAIN_BATCH_SIZE,
        "batch_size_val": TRAIN_VAL_BATCH_SIZE,
        "learning_rate": TRAIN_LEARNING_RATE,
        "weight_decay": TRAIN_WEIGHT_DECAY,
        "warmup_ratio": TRAIN_WARMUP_RATIO,
        "max_seq_length": TRAIN_MAX_SEQ_LENGTH,
        "temperature": TRAIN_TEMPERATURE,
        "symmetric_loss": TRAIN_SYMMETRIC_LOSS,
        "max_grad_norm": TRAIN_MAX_GRAD_NORM,
        "seed": TRAIN_SEED,
        "max_train_examples": TRAIN_MAX_TRAIN_EXAMPLES,
        "max_val_examples": TRAIN_MAX_VAL_EXAMPLES,
        "val_max_batches": TRAIN_VAL_MAX_BATCHES,
        "eval_every_steps": TRAIN_EVAL_EVERY_STEPS,
        "eval_every_examples": TRAIN_EVAL_EVERY_EXAMPLES,
        "loss_early_stopping_enabled": TRAIN_LOSS_EARLY_STOPPING,
        "loss_early_stopping_patience": TRAIN_LOSS_EARLY_STOPPING_PATIENCE,
        "loss_early_stopping_min_delta": TRAIN_LOSS_EARLY_STOPPING_MIN_DELTA,
        "min_loss_before_early_stop": TRAIN_MIN_LOSS_BEFORE_EARLY_STOP,
        "val_over_train_stop_ratio": TRAIN_VAL_OVER_TRAIN_STOP_RATIO,
        "sim_stats_every_steps": TRAIN_SIM_STATS_EVERY_STEPS,
        "requested_model_dtype": TRAIN_MODEL_DTYPE,
        "require_gpu": TRAIN_REQUIRE_GPU,
        "max_in_memory_chunks": TRAIN_MAX_IN_MEMORY_CHUNKS,
        "effective_embedding_dtype": str(test_emb.dtype),
        "primary_metric": TRAIN_PRIMARY_METRIC,
        "early_stopping_enabled": TRAIN_EARLY_STOPPING,
        "early_stopping_patience": TRAIN_EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": TRAIN_EARLY_STOPPING_MIN_DELTA,
        "freeze_embeddings": TRAIN_FREEZE_EMBEDDINGS,
        "freeze_first_n_layers": TRAIN_FREEZE_FIRST_N_LAYERS,
    }
    saveJson(os.path.join(TRAIN_OUTPUT_DIR, "config.json"), config_out)

    step_csv = os.path.join(TRAIN_OUTPUT_DIR, "train_step_metrics.csv")
    eval_csv = os.path.join(TRAIN_OUTPUT_DIR, "val_step_metrics.csv")
    eval_csv_dedicated = os.path.join(TRAIN_OUTPUT_DIR, "val_eval_metrics.csv")
    epoch_csv = os.path.join(TRAIN_OUTPUT_DIR, "train_epoch_metrics.csv")
    events_jsonl = os.path.join(TRAIN_OUTPUT_DIR, "events.jsonl")
    step_headers = [
        "timestamp",
        "epoch",
        "batch_index_in_epoch",
        "step_in_epoch",
        "global_step",
        "loss",
        "avg_train_loss",
        "lr",
        "grad_norm",
        "is_finite",
        "finite_train_steps",
        "skipped_non_finite_total",
        "batch_pos_sim_mean",
        "batch_neg_sim_mean",
        "batch_sim_gap",
        "temperature",
    ]
    eval_headers = [
        "timestamp",
        "epoch",
        "step_in_epoch",
        "global_step",
        "global_examples_seen",
        "eval_trigger",
        "val_loss",
        "val_recall_at_1",
        "val_recall_at_5",
        "val_recall_at_10",
        "val_mrr_at_10",
        "val_ndcg_at_10",
        "val_median_rank",
        "val_mean_rank",
        "val_queries",
        "val_batches",
        "val_finite_loss_batches",
        "val_non_finite_loss_batches",
        "val_loss_queries",
        "primary_metric_name",
        "primary_metric_value",
        "best_primary_metric",
        "improved",
        "evals_without_improvement",
    ]

    def train_loss_fn(batch):
        q = encodeTexts(mx, pool_fn, wrapper, batch.queries, TRAIN_MAX_SEQ_LENGTH)
        p = encodeTexts(mx, pool_fn, wrapper, batch.positives, TRAIN_MAX_SEQ_LENGTH)
        loss, _ = contrastiveInbatchLoss(
            mx, q,p,
            temperature=TRAIN_TEMPERATURE,
            symmetric=TRAIN_SYMMETRIC_LOSS,
        )
        return loss

    loss_and_grad = nn.value_and_grad(wrapper.model, train_loss_fn)
    best_primary_metric = -math.inf
    global_step = 0
    global_examples_seen = 0
    next_eval_at_examples = TRAIN_EVAL_EVERY_EXAMPLES if TRAIN_EVAL_EVERY_EXAMPLES > 0 else None
    evals_without_improvement = 0
    should_stop = False
    last_eval_step = -1
    latest_val_metrics = None
    best_finite_train_loss = math.inf
    finite_losses_since_improvement = 0

    for epoch in range(1, TRAIN_EPOCHS + 1):
        if should_stop:
            break

        wrapper.model.train()
        logStep(f"Starting epoch {epoch}/{TRAIN_EPOCHS}...")

        epoch_loss_sum = 0.0
        epoch_steps = 0
        epoch_finite_steps = 0
        epoch_batches_seen = 0
        epoch_skipped_non_finite = 0
        epoch_start = time.time()
        train_iter = iterPairBatches(
            collection,
            split="train",
            max_examples=TRAIN_MAX_TRAIN_EXAMPLES,
            batch_size=TRAIN_BATCH_SIZE,
        )
        if TRAIN_TQDM:
            train_iter = tqdm(
                train_iter,
                total=max(1, steps_per_epoch),
                desc=f"train e{epoch}/{TRAIN_EPOCHS}",
                leave=True,
                dynamic_ncols=True,
                colour="red",
            )

        for batch in train_iter:
            epoch_batches_seen += 1
            lr = linearWarmup_decayLr(global_step, total_steps, TRAIN_LEARNING_RATE, TRAIN_WARMUP_RATIO)
            optimizer.learning_rate = lr
            loss, grads = loss_and_grad(batch)
            if TRAIN_MAX_GRAD_NORM > 0:
                grads, grad_norm = optim.clip_grad_norm(grads, TRAIN_MAX_GRAD_NORM)
            else:
                grad_norm = mx.array(0.0)

            mx.eval(loss, grad_norm)
            loss_f = float(loss.item())
            grad_norm_f = float(grad_norm.item())
            is_finite = np.isfinite(loss_f) and np.isfinite(grad_norm_f)
            if not is_finite:
                epoch_skipped_non_finite += 1
            else:
                optimizer.update(wrapper.model, grads)
                mx.eval(wrapper.model.parameters(), optimizer.state)
                epoch_loss_sum += loss_f
                epoch_finite_steps += 1

            epoch_steps += 1
            global_step += 1
            global_examples_seen += len(batch.queries)
            pos_sim_mean, neg_sim_mean, sim_gap = float("nan"), float("nan"), float("nan")
            do_sim_stats = TRAIN_SIM_STATS_EVERY_STEPS > 0 and global_step % TRAIN_SIM_STATS_EVERY_STEPS == 0
            if is_finite and do_sim_stats:
                q_dbg = encodeTexts(mx, pool_fn, wrapper, batch.queries, TRAIN_MAX_SEQ_LENGTH)
                p_dbg = encodeTexts(mx, pool_fn, wrapper, batch.positives, TRAIN_MAX_SEQ_LENGTH)
                pos_sim_mean, neg_sim_mean, sim_gap = batchSimilarityStats(mx, q_dbg, p_dbg)

            avg_recent = epoch_loss_sum / max(1, epoch_finite_steps)
            appendCsv(
                step_csv,
                {
                    "timestamp": nowIso(),
                    "epoch": epoch,
                    "batch_index_in_epoch": epoch_batches_seen,
                    "step_in_epoch": epoch_steps,
                    "global_step": global_step,
                    "loss": loss_f,
                    "avg_train_loss": avg_recent,
                    "lr": lr,
                    "grad_norm": grad_norm_f,
                    "is_finite": int(is_finite),
                    "finite_train_steps": epoch_finite_steps,
                    "skipped_non_finite_total": epoch_skipped_non_finite,
                    "batch_pos_sim_mean": pos_sim_mean,
                    "batch_neg_sim_mean": neg_sim_mean,
                    "batch_sim_gap": sim_gap,
                    "temperature": TRAIN_TEMPERATURE,
                },
                headers=step_headers,
            )

            if not is_finite:
                appendJsonl(
                    events_jsonl,
                    {
                        "timestamp": nowIso(),
                        "event": "non_finite_batch",
                        "epoch": epoch,
                        "step_in_epoch": epoch_steps,
                        "global_step": global_step,
                        "loss": loss_f,
                        "grad_norm": grad_norm_f,
                        "skipped_non_finite_total": epoch_skipped_non_finite,
                    },
                )
                if epoch_skipped_non_finite <= 10 or epoch_skipped_non_finite % 50 == 0:
                    logStep(
                        "Skipping non-finite batch: "
                        f"epoch={epoch} step={epoch_steps} global_step={global_step} "
                        f"loss={loss_f} grad_norm={grad_norm_f}"
                    )

            do_train_log = global_step % TRAIN_LOG_EVERY_STEPS == 0
            do_eval_steps = TRAIN_EVAL_EVERY_STEPS > 0 and global_step % TRAIN_EVAL_EVERY_STEPS == 0
            do_eval_examples = next_eval_at_examples is not None and global_examples_seen >= next_eval_at_examples
            do_eval = do_eval_steps or do_eval_examples
            non_finite_ratio = (epoch_skipped_non_finite / max(1, epoch_steps))
            if is_finite:
                if loss_f < (best_finite_train_loss - TRAIN_LOSS_EARLY_STOPPING_MIN_DELTA):
                    best_finite_train_loss = loss_f
                    finite_losses_since_improvement = 0
                else:
                    finite_losses_since_improvement += 1
            if do_train_log:
                logStep(
                    f"epoch={epoch} step={epoch_steps} global_step={global_step} "
                    f"loss={loss_f:.6f} avg_loss={avg_recent:.6f} lr={lr:.2e} "
                    f"grad_norm={grad_norm_f:.4f} sim_gap={sim_gap:.4f}"
                )
            if (
                TRAIN_LOSS_EARLY_STOPPING
                and np.isfinite(avg_recent)
                and avg_recent <= TRAIN_MIN_LOSS_BEFORE_EARLY_STOP
                and finite_losses_since_improvement >= TRAIN_LOSS_EARLY_STOPPING_PATIENCE
            ):
                should_stop = True
                appendJsonl(
                    events_jsonl,
                    {
                        "timestamp": nowIso(),
                        "event": "finite_loss_plateau_stop",
                        "epoch": epoch,
                        "step_in_epoch": epoch_steps,
                        "global_step": global_step,
                        "best_finite_train_loss": best_finite_train_loss,
                        "finite_losses_since_improvement": finite_losses_since_improvement,
                        "patience": TRAIN_LOSS_EARLY_STOPPING_PATIENCE,
                    },
                )
                logStep(
                    "Stopping on finite-loss plateau: "
                    f"no improvement in last {TRAIN_LOSS_EARLY_STOPPING_PATIENCE} finite losses "
                    f"(best={best_finite_train_loss:.6f}) at epoch={epoch} step={epoch_steps} "
                    f"after train_loss reached threshold {TRAIN_MIN_LOSS_BEFORE_EARLY_STOP:.4f}"
                )
                break

            if do_eval:
                eval_trigger = "examples" if do_eval_examples and not do_eval_steps else ("both" if do_eval_examples and do_eval_steps else "steps")
                val_metrics = evaluateVal(
                    mx,
                    pool_fn,
                    wrapper,
                    collection,
                    epoch=epoch,
                    expected_batches=val_expected_steps,
                    max_batches=TRAIN_VAL_MAX_BATCHES,
                )
                latest_val_metrics = val_metrics
                last_eval_step = global_step
                primary_value = float(val_metrics.get(TRAIN_PRIMARY_METRIC, float("nan")))
                improved = np.isfinite(primary_value) and (
                    primary_value > (best_primary_metric + TRAIN_EARLY_STOPPING_MIN_DELTA)
                )
                if improved:
                    best_primary_metric = primary_value
                    evals_without_improvement = 0
                    saveCheckpiont(
                        wrapper,
                        TRAIN_OUTPUT_DIR,
                        epoch,
                        global_step,
                        is_best=True,
                        best_metric_name=TRAIN_PRIMARY_METRIC,
                        best_metric_value=best_primary_metric,
                    )
                else:
                    evals_without_improvement += 1

                appendCsv(
                    eval_csv,
                    {
                        "timestamp": nowIso(),
                        "epoch": epoch,
                        "step_in_epoch": epoch_steps,
                        "global_step": global_step,
                        "global_examples_seen": global_examples_seen,
                        "eval_trigger": eval_trigger,
                        "val_loss": val_metrics["val_loss"],
                        "val_recall_at_1": val_metrics["val_recall_at_1"],
                        "val_recall_at_5": val_metrics["val_recall_at_5"],
                        "val_recall_at_10": val_metrics["val_recall_at_10"],
                        "val_mrr_at_10": val_metrics["val_mrr_at_10"],
                        "val_ndcg_at_10": val_metrics["val_ndcg_at_10"],
                        "val_median_rank": val_metrics["val_median_rank"],
                        "val_mean_rank": val_metrics["val_mean_rank"],
                        "val_queries": val_metrics["val_queries"],
                        "val_batches": val_metrics["val_batches"],
                        "val_finite_loss_batches": val_metrics["val_finite_loss_batches"],
                        "val_non_finite_loss_batches": val_metrics["val_non_finite_loss_batches"],
                        "val_loss_queries": val_metrics["val_loss_queries"],
                        "primary_metric_name": TRAIN_PRIMARY_METRIC,
                        "primary_metric_value": primary_value,
                        "best_primary_metric": best_primary_metric,
                        "improved": int(improved),
                        "evals_without_improvement": evals_without_improvement,
                    },
                    headers=eval_headers,
                )
                appendCsv(
                    eval_csv_dedicated,
                    {
                        "timestamp": nowIso(),
                        "epoch": epoch,
                        "step_in_epoch": epoch_steps,
                        "global_step": global_step,
                        "global_examples_seen": global_examples_seen,
                        "eval_trigger": eval_trigger,
                        "val_loss": val_metrics["val_loss"],
                        "val_recall_at_1": val_metrics["val_recall_at_1"],
                        "val_recall_at_5": val_metrics["val_recall_at_5"],
                        "val_recall_at_10": val_metrics["val_recall_at_10"],
                        "val_mrr_at_10": val_metrics["val_mrr_at_10"],
                        "val_ndcg_at_10": val_metrics["val_ndcg_at_10"],
                        "val_median_rank": val_metrics["val_median_rank"],
                        "val_mean_rank": val_metrics["val_mean_rank"],
                        "val_queries": val_metrics["val_queries"],
                        "val_batches": val_metrics["val_batches"],
                        "val_finite_loss_batches": val_metrics["val_finite_loss_batches"],
                        "val_non_finite_loss_batches": val_metrics["val_non_finite_loss_batches"],
                        "val_loss_queries": val_metrics["val_loss_queries"],
                        "primary_metric_name": TRAIN_PRIMARY_METRIC,
                        "primary_metric_value": primary_value,
                        "best_primary_metric": best_primary_metric,
                        "improved": int(improved),
                        "evals_without_improvement": evals_without_improvement,
                    },
                    headers=eval_headers,
                )
                appendJsonl(
                    events_jsonl,
                    {
                        "timestamp": nowIso(),
                        "event": "step_eval",
                        "epoch": epoch,
                        "step_in_epoch": epoch_steps,
                        "global_step": global_step,
                        "global_examples_seen": global_examples_seen,
                        "eval_trigger": eval_trigger,
                        **val_metrics,
                        "primary_metric_name": TRAIN_PRIMARY_METRIC,
                        "primary_metric_value": primary_value,
                        "best_primary_metric": best_primary_metric,
                        "improved": bool(improved),
                        "evals_without_improvement": evals_without_improvement,
                    },
                )
                logStep(
                    f"eval epoch={epoch} step={epoch_steps} global_step={global_step} "
                    f"examples={global_examples_seen} trigger={eval_trigger} "
                    f"val_loss={val_metrics['val_loss']:.6f} r@1={val_metrics['val_recall_at_1']:.4f} "
                    f"r@5={val_metrics['val_recall_at_5']:.4f} r@10={val_metrics['val_recall_at_10']:.4f} "
                    f"mrr@10={val_metrics['val_mrr_at_10']:.4f} ndcg@10={val_metrics['val_ndcg_at_10']:.4f} "
                    f"median_rank={val_metrics['val_median_rank']:.2f} mean_rank={val_metrics['val_mean_rank']:.2f} "
                    f"{TRAIN_PRIMARY_METRIC}={primary_value:.6f} best={best_primary_metric:.6f} "
                    f"patience_counter={evals_without_improvement}/{TRAIN_EARLY_STOPPING_PATIENCE}"
                )
                val_loss_f = float(val_metrics["val_loss"])
                if (
                    np.isfinite(val_loss_f)
                    and np.isfinite(avg_recent)
                    and avg_recent > 0.0
                    and val_loss_f > (TRAIN_VAL_OVER_TRAIN_STOP_RATIO * avg_recent)
                ):
                    should_stop = True
                    logStep(
                        f"Stopping on val/train guard: val_loss={val_loss_f:.6f} > "
                        f"{TRAIN_VAL_OVER_TRAIN_STOP_RATIO:.2f} * train_loss={avg_recent:.6f}"
                    )
                    break
                early_stop_gate = np.isfinite(avg_recent) and (avg_recent <= TRAIN_MIN_LOSS_BEFORE_EARLY_STOP)
                if (
                    TRAIN_EARLY_STOPPING
                    and early_stop_gate
                    and evals_without_improvement >= TRAIN_EARLY_STOPPING_PATIENCE
                ):
                    should_stop = True
                    logStep(
                        f"Early stopping triggered at global_step={global_step} "
                        f"after {evals_without_improvement} eval(s) without improvement."
                    )
                    break
                if next_eval_at_examples is not None:
                    while next_eval_at_examples <= global_examples_seen:
                        next_eval_at_examples += TRAIN_EVAL_EVERY_EXAMPLES

            if TRAIN_TQDM and hasattr(train_iter, "set_postfix"):
                avg = epoch_loss_sum / max(1, epoch_finite_steps)
                train_iter.set_postfix(
                    loss=f"{avg:.4f}",
                    lr=f"{lr:.2e}",
                    skip=epoch_skipped_non_finite,
                )

            clearCache(mx)

            if epoch_steps >= steps_per_epoch:
                break

        if TRAIN_TQDM and hasattr(train_iter, "close"):
            train_iter.close()

        if global_step > 0 and last_eval_step != global_step:
            val_metrics = evaluateVal(
                mx, pool_fn,
                wrapper,
                collection,
                epoch=epoch,
                expected_batches=val_expected_steps,
                max_batches=TRAIN_VAL_MAX_BATCHES,
            )
            latest_val_metrics = val_metrics
            last_eval_step = global_step
            primary_value = float(val_metrics.get(TRAIN_PRIMARY_METRIC, float("nan")))
            improved = np.isfinite(primary_value) and (
                primary_value > (best_primary_metric + TRAIN_EARLY_STOPPING_MIN_DELTA)
            )
            if improved:
                best_primary_metric = primary_value
                evals_without_improvement = 0
                saveCheckpiont(
                    wrapper,
                    TRAIN_OUTPUT_DIR,
                    epoch, global_step,
                    is_best=True,
                    best_metric_name=TRAIN_PRIMARY_METRIC,
                    best_metric_value=best_primary_metric,
                )
            else:
                evals_without_improvement += 1

            appendCsv(
                eval_csv,
                {
                    "timestamp": nowIso(),
                    "epoch": epoch,
                    "step_in_epoch": epoch_steps,
                    "global_step": global_step,
                    "global_examples_seen": global_examples_seen,
                    "eval_trigger": "epoch_end",
                    "val_loss": val_metrics["val_loss"],
                    "val_recall_at_1": val_metrics["val_recall_at_1"],
                    "val_recall_at_5": val_metrics["val_recall_at_5"],
                    "val_recall_at_10": val_metrics["val_recall_at_10"],
                    "val_mrr_at_10": val_metrics["val_mrr_at_10"],
                    "val_ndcg_at_10": val_metrics["val_ndcg_at_10"],
                    "val_median_rank": val_metrics["val_median_rank"],
                    "val_mean_rank": val_metrics["val_mean_rank"],
                    "val_queries": val_metrics["val_queries"],
                    "val_batches": val_metrics["val_batches"],
                    "val_finite_loss_batches": val_metrics["val_finite_loss_batches"],
                    "val_non_finite_loss_batches": val_metrics["val_non_finite_loss_batches"],
                    "val_loss_queries": val_metrics["val_loss_queries"],
                    "primary_metric_name": TRAIN_PRIMARY_METRIC,
                    "primary_metric_value": primary_value,
                    "best_primary_metric": best_primary_metric,
                    "improved": int(improved),
                    "evals_without_improvement": evals_without_improvement,
                },
                headers=eval_headers,
            )
            appendCsv(
                eval_csv_dedicated,
                {
                    "timestamp": nowIso(),
                    "epoch": epoch,
                    "step_in_epoch": epoch_steps,
                    "global_step": global_step,
                    "global_examples_seen": global_examples_seen,
                    "eval_trigger": "epoch_end",
                    "val_loss": val_metrics["val_loss"],
                    "val_recall_at_1": val_metrics["val_recall_at_1"],
                    "val_recall_at_5": val_metrics["val_recall_at_5"],
                    "val_recall_at_10": val_metrics["val_recall_at_10"],
                    "val_mrr_at_10": val_metrics["val_mrr_at_10"],
                    "val_ndcg_at_10": val_metrics["val_ndcg_at_10"],
                    "val_median_rank": val_metrics["val_median_rank"],
                    "val_mean_rank": val_metrics["val_mean_rank"],
                    "val_queries": val_metrics["val_queries"],
                    "val_batches": val_metrics["val_batches"],
                    "val_finite_loss_batches": val_metrics["val_finite_loss_batches"],
                    "val_non_finite_loss_batches": val_metrics["val_non_finite_loss_batches"],
                    "val_loss_queries": val_metrics["val_loss_queries"],
                    "primary_metric_name": TRAIN_PRIMARY_METRIC,
                    "primary_metric_value": primary_value,
                    "best_primary_metric": best_primary_metric,
                    "improved": int(improved),
                    "evals_without_improvement": evals_without_improvement,
                },
                headers=eval_headers,
            )
            appendJsonl(
                events_jsonl,
                {
                    "timestamp": nowIso(),
                    "event": "epoch_boundary_eval",
                    "epoch": epoch,
                    "step_in_epoch": epoch_steps,
                    "global_step": global_step,
                    "global_examples_seen": global_examples_seen,
                    "eval_trigger": "epoch_end",
                    **val_metrics,
                    "primary_metric_name": TRAIN_PRIMARY_METRIC,
                    "primary_metric_value": primary_value,
                    "best_primary_metric": best_primary_metric,
                    "improved": bool(improved),
                    "evals_without_improvement": evals_without_improvement,
                },
            )

            epoch_train_loss_so_far = (epoch_loss_sum / max(1, epoch_finite_steps))
            val_loss_f = float(val_metrics["val_loss"])
            if (
                np.isfinite(val_loss_f)
                and np.isfinite(epoch_train_loss_so_far)
                and epoch_train_loss_so_far > 0.0
                and val_loss_f > (TRAIN_VAL_OVER_TRAIN_STOP_RATIO * epoch_train_loss_so_far)
            ):
                should_stop = True
                logStep(
                    f"Stopping on val/train guard at epoch boundary: val_loss={val_loss_f:.6f} > "
                    f"{TRAIN_VAL_OVER_TRAIN_STOP_RATIO:.2f} * train_loss={epoch_train_loss_so_far:.6f}"
                )
            elif (
                TRAIN_EARLY_STOPPING
                and np.isfinite(epoch_train_loss_so_far)
                and epoch_train_loss_so_far <= TRAIN_MIN_LOSS_BEFORE_EARLY_STOP
                and evals_without_improvement >= TRAIN_EARLY_STOPPING_PATIENCE
            ):
                should_stop = True
                logStep(
                    f"Early stopping triggered at epoch boundary global_step={global_step} "
                    f"after {evals_without_improvement} eval(s) without improvement."
                )

        train_loss_avg = (epoch_loss_sum / epoch_finite_steps) if epoch_finite_steps > 0 else float("nan")
        epoch_elapsed = time.time() - epoch_start
        metrics_for_epoch = latest_val_metrics or {
            "val_loss": 0.0,
            "val_recall_at_1": 0.0,
            "val_recall_at_5": 0.0,
            "val_recall_at_10": 0.0,
            "val_mrr_at_10": 0.0,
            "val_ndcg_at_10": 0.0,
            "val_median_rank": 0.0,
            "val_mean_rank": 0.0,
            "val_batches": 0.0,
            "val_finite_loss_batches": 0.0,
            "val_non_finite_loss_batches": 0.0,
            "val_loss_queries": 0.0,
        }

        appendCsv(
            epoch_csv,
            {
                "timestamp": nowIso(),
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": train_loss_avg,
                "val_loss": metrics_for_epoch["val_loss"],
                "val_recall_at_1": metrics_for_epoch["val_recall_at_1"],
                "val_recall_at_5": metrics_for_epoch["val_recall_at_5"],
                "val_recall_at_10": metrics_for_epoch["val_recall_at_10"],
                "val_mrr_at_10": metrics_for_epoch["val_mrr_at_10"],
                "val_ndcg_at_10": metrics_for_epoch["val_ndcg_at_10"],
                "val_median_rank": metrics_for_epoch["val_median_rank"],
                "val_mean_rank": metrics_for_epoch["val_mean_rank"],
                "train_steps": epoch_steps,
                "finite_train_steps": epoch_finite_steps,
                "skipped_non_finite_batches": epoch_skipped_non_finite,
                "non_finite_ratio": (epoch_skipped_non_finite / max(1, epoch_steps)),
                "val_batches": metrics_for_epoch["val_batches"],
                "val_finite_loss_batches": metrics_for_epoch["val_finite_loss_batches"],
                "val_non_finite_loss_batches": metrics_for_epoch["val_non_finite_loss_batches"],
                "epoch_seconds": round(epoch_elapsed, 2),
            },
            headers=[
                "timestamp",
                "epoch",
                "global_step",
                "train_loss",
                "val_loss",
                "val_recall_at_1",
                "val_recall_at_5",
                "val_recall_at_10",
                "val_mrr_at_10",
                "val_ndcg_at_10",
                "val_median_rank",
                "val_mean_rank",
                "train_steps",
                "finite_train_steps",
                "skipped_non_finite_batches",
                "non_finite_ratio",
                "val_batches",
                "val_finite_loss_batches",
                "val_non_finite_loss_batches",
                "epoch_seconds",
            ],
        )

        saveCheckpiont(
            wrapper,
            TRAIN_OUTPUT_DIR,
            epoch,
            global_step,
            is_best=False,
            best_metric_name=TRAIN_PRIMARY_METRIC,
            best_metric_value=best_primary_metric if np.isfinite(best_primary_metric) else -math.inf,
        )
        epoch_primary_value = float(metrics_for_epoch.get(TRAIN_PRIMARY_METRIC, float("nan")))
        if np.isfinite(epoch_primary_value) and np.isfinite(best_primary_metric) and epoch_primary_value >= best_primary_metric:
            saveCheckpiont(
                wrapper,
                TRAIN_OUTPUT_DIR,
                epoch,
                global_step,
                is_best=True,
                best_metric_name=TRAIN_PRIMARY_METRIC,
                best_metric_value=best_primary_metric,
            )

        logStep(
            f"epoch={epoch} done train_loss={train_loss_avg:.6f} "
            f"val_loss={metrics_for_epoch['val_loss']:.6f} "
            f"r@1={metrics_for_epoch['val_recall_at_1']:.4f} "
            f"r@5={metrics_for_epoch['val_recall_at_5']:.4f} "
            f"r@10={metrics_for_epoch['val_recall_at_10']:.4f} "
            f"mrr@10={metrics_for_epoch['val_mrr_at_10']:.4f} "
            f"ndcg@10={metrics_for_epoch['val_ndcg_at_10']:.4f} "
            f"median_rank={metrics_for_epoch['val_median_rank']:.2f} "
            f"mean_rank={metrics_for_epoch['val_mean_rank']:.2f} "
            f"best_{TRAIN_PRIMARY_METRIC}={best_primary_metric:.6f}"
        )

    logStep("Training complete.")


if __name__ == "__main__":
    try:
        runTrain()
    except Exception:
        exit(-1)
