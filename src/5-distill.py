import os
import re
import json
import math
import time
import random
import traceback
import numpy as np
from bson import ObjectId
from pymongo import MongoClient, UpdateOne
from sklearn.metrics.pairwise import cosine_similarity

#this is the config
MONGODB_URI = os.getenv('MONGODB_URI')
MONGODB_DB = os.getenv('MONGODB_DB')
MONGODB_COLLECTION = os.getenv('MONGODB_COLLECTION')

DISTILL_SAMPLE_SIZE = 500000
DISTILL_RANDOM_SEED = 42
DISTILL_START_YEAR = 1993
DISTILL_END_YEAR = 2024
DISTILL_BATCH_SIZE = 64
DISTILL_FLUSH_EVERY = 1000
DISTILL_PER_YEAR_FLOOR = 1000
DISTILL_PER_FILING_CAP = 15
DISTILL_PER_CIK_YEAR_CAP = 300
DISTILL_CANDIDATE_POOL_MAX = 256
DISTILL_NEGATIVE_COUNT = 3
DISTILL_MODEL = 'bg-base'
DISTILL_MODEL_DTYPE = 'float16'
DISTILL_VERSION = 3
DISTILL_DOC_MAX_CHARS = 1000
DISTILL_QUERY_MAX_CHARS = 300
DISTILL_WORKDIR = '../data/distill_v3'
DISTILL_REQUIRE_MLX = True
DISTILL_ALLOW_FALLBACK = False
DISTILL_PREFLIGHT_ONLY = False

random.seed(DISTILL_RANDOM_SEED)
np.random.seed(DISTILL_RANDOM_SEED)
MODEL_ALIASES = {'bgs-base': 'bge-base', }


# this is a helper i defined so that we can log any issues with a timesptam
def logStep(msg):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}', flush=True)


# Just to ensure I don't ovewhelm mongo with excessive connections i like to keep the single mongo client and pass it to functions/files
def get_db():
    client = MongoClient(MONGODB_URI)
    return client[MONGODB_DB]


# This one takes the database we imported and returns back the collection
def getChunksColllection():
    db = get_db()
    return db[MONGODB_COLLECTION]


# so that we can get the utc time :)
def get_utc_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# helper so that we can make a directory
def make_dir(path):
    os.makedirs(path, exist_ok=True)


# Thsi helper makes loading in a json payload a bit easier
def load_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, 'r') as f:
        return json.load(f)


# This one helps me write json objects to files
def save_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


# To help clean up text and whitespace and any null bytes we may get
def scrub_text(text):
    if not text:
        return ''
    text = text.replace('\x00', ' ')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# Helper to turn values into a string
def to_text(value):
    if value is None:
        return ''
    return str(value)


# Runs trim_text logic.
def trim_text(text, max_chars=600):
    text = scrub_text(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].strip()


# Runs get_first_sentence logic.
def get_first_sentence(text, max_chars=240):
    text = scrub_text(text)
    if not text:
        return ''
    parts = re.split(r'(?<=[\.!?])\s+', text)
    sentence = parts[0].strip() if parts else text[:max_chars].strip()
    if len(sentence) > max_chars:
        sentence = sentence[:max_chars].strip()
    return sentence


# Runs find_section_name logic.
def find_section_name(text):
    text = scrub_text(text)
    head = text[:1200]
    patterns = [
        r'item\s+1a\.?\s+risk\s+factors',
        r'item\s+7\.?\s+management[’\'\s]+s\s+discussion',
        r'liquidity\s+and\s+capital\s+resources',
        r'revenue\s+recognition',
        r'legal\s+proceedings',
        r'business',
        r'properties',
        r'market\s+for\s+registrant',
        r'selected\s+financial\s+data',
        r'controls\s+and\s+procedures',
        r'quantitative\s+and\s+qualitative\s+disclosures\s+about\s+market\s+risk'
    ]
    lower = head.lower()
    for p in patterns:
        m = re.search(p, lower)
        if m:
            return m.group(0).title()
    return ''


# Runs build_query_from_doc logic.
def build_query_from_doc(doc):
    cname = to_text(doc.get('cname')).strip()
    year = to_text(doc.get('year')).strip()
    form_type = to_text(doc.get('form_type')).strip()
    text = to_text(doc.get('text'))

    section = find_section_name(text)
    lead = get_first_sentence(text, max_chars=180)

    if section and cname and year:
        query = f'{cname} {section} {year}'
        strategy = 'company_section_year'
    elif cname and year and form_type:
        query = f'{cname} {form_type} {year} {lead}'
        strategy = 'company_form_year_lead'
    elif cname and lead:
        query = f'{cname} {lead}'
        strategy = 'company_lead'
    else:
        query = lead if lead else trim_text(text, max_chars=180)
        strategy = 'lead_only'

    query = scrub_text(query)
    if len(query) > DISTILL_QUERY_MAX_CHARS:
        query = query[:DISTILL_QUERY_MAX_CHARS].strip()
    return query, strategy, section


# Runs normalize_vector_rows logic.
def normalize_vector_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


# Runs index logic just for faster queries
def ensure_collection_indexes(collection):
    logStep('Ensuring helpful indexes exist...')
    try:
        collection.create_index([('year', 1), ('status', 1)])
        collection.create_index([('year', 1), ('status', 1), ('cik', 1)])
        collection.create_index([('year', 1), ('status', 1), ('fp', 1)])
        collection.create_index([('chunk_id', 1)], sparse=True)
        logStep('Indexes checked/created.')
    except Exception as e:
        logStep(f'Warning: could not create indexes: {e}')


def load_teacher_embedder(model_name):
    requested_model_name = model_name.strip()
    resolved_model_name = MODEL_ALIASES.get(requested_model_name, requested_model_name)
    if resolved_model_name != requested_model_name:
        logStep(f'Alias detected: {requested_model_name} -> {resolved_model_name}')
    logStep(f'Loading teacher model: requested={requested_model_name} resolved={resolved_model_name}')

    try:
        import mlx.core as mx
        from mlx_embedding_models.embedding import EmbeddingModel
        from mlx_embedding_models.registry import registry as embed_registry
        logStep('Trying MLX embedding backend...')
        try:
            mx.set_default_device(mx.gpu)
            logStep(f'MLX default device set to GPU: {mx.default_device()}')
        except Exception as e:
            logStep(f'Could not set MLX default device to GPU: {e}. Continuing on {mx.default_device()}')

        if resolved_model_name in embed_registry:
            model = EmbeddingModel.from_registry(resolved_model_name)
            source = 'registry'
        else:
            model = EmbeddingModel.from_pretrained(resolved_model_name)
            source = 'from_pretrained'

        model_handle = getattr(model, 'model', model)
        mask_dtype = None
        if DISTILL_MODEL_DTYPE in {'float16', 'fp16'}:
            try:
                model_handle.set_dtype(mx.float16)
                logStep('Applied MLX model dtype: float16')
                mask_dtype = mx.float16
            except Exception as e:
                logStep(f'Could not set MLX model dtype=float16: {e}')
        elif DISTILL_MODEL_DTYPE in {'bfloat16', 'bf16'}:
            try:
                model_handle.set_dtype(mx.bfloat16)
                logStep('Applied MLX model dtype: bfloat16')
                mask_dtype = mx.bfloat16
            except Exception as e:
                logStep(f'Could not set MLX model dtype=bfloat16: {e}')
        elif DISTILL_MODEL_DTYPE in {'float32', 'fp32'}:
            try:
                model_handle.set_dtype(mx.float32)
                logStep('Applied MLX model dtype: float32')
                mask_dtype = mx.float32
            except Exception as e:
                logStep(f'Could not set MLX model dtype=float32: {e}')
        else:
            logStep(f'Unknown DISTILL_MODEL_DTYPE={DISTILL_MODEL_DTYPE}; leaving model dtype unchanged.')

        # MLX attention kernels can require mask dtype to promote to output dtype (e.g., fp16 path).
        if mask_dtype is not None and hasattr(model, '_construct_batch'):
            original_construct_batch = model._construct_batch

            # Runs construct_batch_with_dtype logic.
            def construct_batch_with_dtype(batch):
                tensor_batch = original_construct_batch(batch)
                if 'attention_mask' in tensor_batch:
                    tensor_batch['attention_mask'] = tensor_batch['attention_mask'].astype(mask_dtype)
                return tensor_batch

            model._construct_batch = construct_batch_with_dtype
            logStep('Patched MLX embedder to cast attention_mask to model dtype.')

        if hasattr(model, 'tokenizer') and not hasattr(model.tokenizer, 'batch_encode_plus'):
            # Runs batch_encode_plus_proxy logic.
            def batch_encode_plus_proxy(texts, **kwargs):
                return model.tokenizer(texts, **kwargs)
            model.tokenizer.batch_encode_plus = batch_encode_plus_proxy

        logStep(f'Teacher model loaded with MLX backend via {source}.')

        # Runs encode logic.
        def encode(texts, batch_size=64):
            try:
                vectors = model.encode(texts, batch_size=batch_size)
                return np.array(vectors, dtype=np.float32)
            except ValueError as e:
                msg = str(e)
                if 'Mask type must promote to output type' not in msg:
                    raise
                logStep(f'MLX encode mask dtype mismatch detected: {msg}')
                # Last-resort recovery: switch model to bf16 and retry once.
                try:
                    model_handle.set_dtype(mx.bfloat16)
                    logStep('Retrying encode with model dtype set to bfloat16.')
                    vectors = model.encode(texts, batch_size=batch_size)
                    return np.array(vectors, dtype=np.float32)
                except Exception:
                    raise

        return encode, 'mlx_gpu', resolved_model_name
    except Exception as e:
        logStep(f'MLX backend unavailable or failed to load: {e}')
        if DISTILL_REQUIRE_MLX and not DISTILL_ALLOW_FALLBACK:
            raise Exception('MLX backend is required but failed to load. Install/configure mlx_embedding_models or set DISTILL_ALLOW_FALLBACK=1.')

    if not DISTILL_ALLOW_FALLBACK:
        raise Exception('Fallback backend is disabled. Set DISTILL_ALLOW_FALLBACK=1 if you want sentence-transformers fallback.')

    model = SentenceTransformer(resolved_model_name)
    def encode(texts, batch_size=64):
        vectors = model.encode(
            texts, batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=False,
            convert_to_numpy=True
        )
        return np.array(vectors, dtype=np.float32)

    return encode, 'sentence_transformers', resolved_model_name


def count_rows_by_year(collection):
    counts = {}
    logStep('Counting eligible chunks by year...')
    for year in range(DISTILL_START_YEAR, DISTILL_END_YEAR + 1):
        query = {
            'year': year,
            'text': {'$exists': True, '$type': 'string', '$ne': ''},
            'status': 'ok'
        }
        n = collection.count_documents(query)
        counts[year] = n
        logStep(f'Year {year}: {n:,} eligible docs')
    return counts


def build_targets_by_year(year_counts, total_target):
    years = list(range(DISTILL_START_YEAR, DISTILL_END_YEAR + 1))
    positive_years = [y for y in years if year_counts.get(y, 0) > 0]
    targets = {}

    if not positive_years:
        return targets

    floor_total = DISTILL_PER_YEAR_FLOOR * len(positive_years)
    if floor_total >= total_target:
        even = max(1, total_target // len(positive_years))
        rem = total_target - even * len(positive_years)
        for i, year in enumerate(positive_years):
            targets[year] = even + (1 if i < rem else 0)
        return targets

    for year in positive_years:
        targets[year] = DISTILL_PER_YEAR_FLOOR

    remaining = total_target - floor_total
    total_count = sum(year_counts.get(y, 0) for y in positive_years)
    if total_count <= 0:
        return targets

    remainders = []
    allocated_extra = 0
    for year in positive_years:
        raw_extra = remaining * (year_counts.get(year, 0) / total_count)
        extra = int(math.floor(raw_extra))
        targets[year] += extra
        allocated_extra += extra
        remainders.append((raw_extra - extra, year))

    rem = remaining - allocated_extra
    remainders.sort(reverse=True)
    for i in range(rem):
        targets[remainders[i][1]] += 1

    return targets


# given a single year we basically gather a random sample
def sample_rows_for_year(collection, year, target_n, excluded_chunk_ids=None):
    if target_n <= 0:
        return []
    if excluded_chunk_ids is None:
        excluded_chunk_ids = set()

    logStep(f'Sampling year {year}... target={target_n:,}')

    selected = []
    filing_counts = {}
    cik_year_counts = {}
    seen_chunk_ids = set(excluded_chunk_ids)
    total_raw = 0

    for attempt in range(1, 8):
        if len(selected) >= target_n:
            break

        remaining = target_n - len(selected)
        sample_size = max(5000, min(remaining * (4 + attempt), max(remaining, 5000) * 8))
        pipeline = [
            {
                '$match': {
                    'year': year,
                    'text': {'$exists': True, '$type': 'string', '$ne': ''},
                    'status': 'ok'
                }
            },
            {'$sample': {'size': sample_size}},
            {
                '$project': {
                    '_id': 1,
                    'chunk_id': 1,
                    'chunk_index': 1,
                    'cik': 1,
                    'zcik': 1,
                    'cname': 1,
                    'year': 1,
                    'quarter': 1,
                    'date_filed': 1,
                    'fp': 1,
                    'form_type': 1,
                    'text': 1,
                    'status': 1
                }
            }
        ]

        raw_docs = list(collection.aggregate(pipeline, allowDiskUse=True, maxTimeMS=600000))
        if not raw_docs:
            logStep(f'Year {year}: no sampled docs returned (attempt={attempt})')
            continue
        total_raw += len(raw_docs)
        random.shuffle(raw_docs)

        for doc in raw_docs:
            chunk_id = to_text(doc.get('chunk_id'))
            if chunk_id in seen_chunk_ids:
                continue

            fp = to_text(doc.get('fp'))
            cik = to_text(doc.get('cik'))
            filing_key = fp if fp else f'{cik}:{year}'
            cik_year_key = f'{cik}:{year}'

            if filing_counts.get(filing_key, 0) >= DISTILL_PER_FILING_CAP:
                continue
            if cik_year_counts.get(cik_year_key, 0) >= DISTILL_PER_CIK_YEAR_CAP:
                continue

            selected.append(doc)
            seen_chunk_ids.add(chunk_id)
            filing_counts[filing_key] = filing_counts.get(filing_key, 0) + 1
            cik_year_counts[cik_year_key] = cik_year_counts.get(cik_year_key, 0) + 1

            if len(selected) >= target_n:
                break

    logStep(f'Year {year}: sampled={len(selected):,} from raw_pool={total_raw:,}')
    return selected


# Runs load_sampled_rows logic.
def load_sampled_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# Runs build_or_extend_sampel_file logic.
def build_or_extend_sampel_file(collection, sample_path, state_path):
    state = load_json(state_path, {})
    existing_rows = load_sampled_rows(sample_path)
    existing_n = len(existing_rows)
    target_n = DISTILL_SAMPLE_SIZE

    if existing_n > 0:
        logStep(f'Found existing sample file with {existing_n:,} rows: {sample_path}')
        if existing_n >= target_n:
            state['sample_built'] = True
            state['sample_rows'] = existing_n
            save_json(state_path, state)
            logStep(f'Using existing sample file as-is (target={target_n:,}).')
            return
        logStep(f'Existing sample is smaller than target ({existing_n:,} < {target_n:,}); extending sample.')

    year_counts = count_rows_by_year(collection)
    targets = build_targets_by_year(year_counts, target_n)

    existing_chunk_ids = set(to_text(r.get('chunk_id')) for r in existing_rows if to_text(r.get('chunk_id')))
    existing_by_year = {}
    for r in existing_rows:
        y = int(r.get('year', 0) or 0)
        existing_by_year[y] = existing_by_year.get(y, 0) + 1

    append_targets = {}
    for year, target in targets.items():
        append_targets[year] = max(0, int(target) - int(existing_by_year.get(year, 0)))

    total_written = existing_n
    mode = 'a' if existing_n > 0 else 'w'
    with open(sample_path, mode) as f:
        logStep('Sampling representative chunks by year...')
        for year in sorted(append_targets.keys()):
            docs = sample_rows_for_year(
                collection,
                year,
                append_targets[year],
                excluded_chunk_ids=existing_chunk_ids
            )
            for doc in docs:
                query, strategy, section = build_query_from_doc(doc)
                row = {
                    '_id': str(doc['_id']),
                    'chunk_id': to_text(doc.get('chunk_id')),
                    'chunk_index': int(doc.get('chunk_index', 0) or 0),
                    'cik': to_text(doc.get('cik')),
                    'zcik': to_text(doc.get('zcik')),
                    'cname': to_text(doc.get('cname')),
                    'year': int(doc.get('year')),
                    'quarter': to_text(doc.get('quarter')),
                    'date_filed': to_text(doc.get('date_filed')),
                    'fp': to_text(doc.get('fp')),
                    'form_type': to_text(doc.get('form_type')),
                    'text': trim_text(doc.get('text', ''), max_chars=DISTILL_DOC_MAX_CHARS),
                    'pseudo_query': query,
                    'query_strategy': strategy,
                    'detected_section': section
                }
                f.write(json.dumps(row) + '\n')
                total_written += 1
                chunk_id = to_text(doc.get('chunk_id'))
                if chunk_id:
                    existing_chunk_ids.add(chunk_id)
            logStep(f'Year {year}: cumulative sampled rows={total_written:,}')

    state['sample_built'] = True
    state['sample_rows'] = total_written
    # If sample grew, keep processed_rows within previous completed boundary.
    state['processed_rows'] = min(int(state.get('processed_rows', 0) or 0), total_written)
    save_json(state_path, state)
    logStep(f'Total sampled chunks written: {total_written:,}')


# Runs count_file_lines logic.
def count_file_lines(path):
    n = 0
    with open(path, 'r') as f:
        for line in f:
            n += 1
    return n


# basially take a loop at the number of dimensions of the embedding
def peek_vector_dim(encode, sample_path):
    with open(sample_path, 'r') as f:
        first = json.loads(next(f))
    vec = encode([first['pseudo_query']], batch_size=1)
    return int(vec.shape[1])


def create_vector_memmaps(base_dir, n_rows, dim):
    query_path = os.path.join(base_dir, 'query_vectors.f32.memmap')
    doc_path = os.path.join(base_dir, 'doc_vectors.f32.memmap')
    query_mm = np.memmap(query_path, dtype='float32', mode='w+', shape=(n_rows, dim))
    doc_mm = np.memmap(doc_path, dtype='float32', mode='w+', shape=(n_rows, dim))
    return query_mm, doc_mm


def open_vector_memmaps(base_dir, n_rows, dim):
    query_path = os.path.join(base_dir, 'query_vectors.f32.memmap')
    doc_path = os.path.join(base_dir, 'doc_vectors.f32.memmap')
    query_mm = np.memmap(query_path, dtype='float32', mode='r+', shape=(n_rows, dim))
    doc_mm = np.memmap(doc_path, dtype='float32', mode='r+', shape=(n_rows, dim))
    return query_mm, doc_mm


def ensureVectorMemmaps(base_dir, n_rows, dim):
    query_path = os.path.join(base_dir, 'query_vectors.f32.memmap')
    doc_path = os.path.join(base_dir, 'doc_vectors.f32.memmap')
    bytes_per_row = int(dim) * 4
    expected_bytes = int(n_rows) * bytes_per_row

    if not (os.path.exists(query_path) and os.path.exists(doc_path)):
        return create_vector_memmaps(base_dir, n_rows, dim)

    query_bytes = os.path.getsize(query_path)
    doc_bytes = os.path.getsize(doc_path)
    if query_bytes == expected_bytes and doc_bytes == expected_bytes:
        return open_vector_memmaps(base_dir, n_rows, dim)

    old_query_rows = query_bytes // bytes_per_row
    old_doc_rows = doc_bytes // bytes_per_row
    old_rows = min(old_query_rows, old_doc_rows, n_rows)
    logStep(
        f'Resizing memmaps for new sample size: '
        f'old_rows={min(old_query_rows, old_doc_rows):,} new_rows={n_rows:,} copy_rows={old_rows:,}'
    )

    old_q = np.memmap(query_path, dtype='float32', mode='r', shape=(old_query_rows, dim))
    old_d = np.memmap(doc_path, dtype='float32', mode='r', shape=(old_doc_rows, dim))

    tmp_query_path = query_path + '.tmp'
    tmp_doc_path = doc_path + '.tmp'
    new_q = np.memmap(tmp_query_path, dtype='float32', mode='w+', shape=(n_rows, dim))
    new_d = np.memmap(tmp_doc_path, dtype='float32', mode='w+', shape=(n_rows, dim))
    if old_rows > 0:
        new_q[:old_rows] = old_q[:old_rows]
        new_d[:old_rows] = old_d[:old_rows]
    new_q.flush()
    new_d.flush()
    del old_q, old_d, new_q, new_d

    os.replace(tmp_query_path, query_path)
    os.replace(tmp_doc_path, doc_path)
    return open_vector_memmaps(base_dir, n_rows, dim)


def build_lookup_indeces(sampled_rows):
    by_fp = {}
    by_cik = {}
    by_cik_year = {}
    by_year = {}

    for idx, row in enumerate(sampled_rows):
        fp = to_text(row.get('fp'))
        cik = to_text(row.get('cik'))
        year = int(row.get('year'))

        if fp not in by_fp:
            by_fp[fp] = []
        by_fp[fp].append(idx)

        if cik not in by_cik:
            by_cik[cik] = []
        by_cik[cik].append(idx)

        key = f'{cik}:{year}'
        if key not in by_cik_year:
            by_cik_year[key] = []
        by_cik_year[key].append(idx)

        if year not in by_year:
            by_year[year] = []
        by_year[year].append(idx)

    for fp in by_fp:
        by_fp[fp] = sorted(by_fp[fp], key=lambda i: int(sampled_rows[i].get('chunk_index', 0)))

    return {
        'by_fp': by_fp,
        'by_cik': by_cik,
        'by_cik_year': by_cik_year,
        'by_year': by_year
    }


# Runs build_candidate_rows logic.
def build_candidate_rows(anchor_idx, sampled_rows, indexes):
    row = sampled_rows[anchor_idx]
    cik = to_text(row.get('cik'))
    fp = to_text(row.get('fp'))
    year = int(row.get('year'))

    pool = []
    used = set()

    def add_many(items):
        for item in items:
            if item == anchor_idx:
                continue
            if item in used:
                continue
            used.add(item)
            pool.append(item)
            if len(pool) >= DISTILL_CANDIDATE_POOL_MAX:
                return

    add_many(indexes['by_fp'].get(fp, []))
    if len(pool) >= DISTILL_CANDIDATE_POOL_MAX:
        return pool, 'same_filing'

    for y in [year, year - 1, year + 1, year - 2, year + 2]:
        add_many(indexes['by_cik_year'].get(f'{cik}:{y}', []))
        if len(pool) >= DISTILL_CANDIDATE_POOL_MAX:
            return pool, 'same_cik_year_band'

    add_many(indexes['by_cik'].get(cik, []))
    if len(pool) >= DISTILL_CANDIDATE_POOL_MAX:
        return pool, 'same_cik'

    year_pool = indexes['by_year'].get(year, [])
    if year_pool:
        shuffled = year_pool[:]
        random.shuffle(shuffled)
        add_many(shuffled)

    return pool, 'same_filing_same_cik_same_year_fallback'


# Runs choose_positive_row logic.
def choose_positive_row(anchor_idx, sampled_rows, candidate_indices, doc_mm, query_mm):
    anchor = sampled_rows[anchor_idx]
    anchor_fp = to_text(anchor.get('fp'))
    anchor_cik = to_text(anchor.get('cik'))
    anchor_year = int(anchor.get('year'))
    anchor_chunk_index = int(anchor.get('chunk_index', 0))

    if not candidate_indices:
        return None

    q = np.asarray(query_mm[anchor_idx]).reshape(1, -1)
    cand_vecs = np.asarray(doc_mm[candidate_indices])
    sims = cosine_similarity(q, cand_vecs)[0]

    scored = []
    for i, cand_idx in enumerate(candidate_indices):
        cand = sampled_rows[cand_idx]
        sim = float(sims[i])
        bonus = 0.0
        if to_text(cand.get('fp')) == anchor_fp:
            bonus += 0.08
        if to_text(cand.get('cik')) == anchor_cik:
            bonus += 0.05
        if abs(int(cand.get('year')) - anchor_year) <= 1:
            bonus += 0.03
        if abs(int(cand.get('chunk_index', 0)) - anchor_chunk_index) <= 2:
            bonus += 0.08
        scored.append((sim + bonus, sim, cand_idx))

    scored.sort(reverse=True, key=lambda x: x[0])
    for score, raw_sim, cand_idx in scored:
        if to_text(sampled_rows[cand_idx].get('chunk_id')) == to_text(anchor.get('chunk_id')):
            continue
        if raw_sim < 0.30:
            continue
        return {'idx': cand_idx, 'score': float(score), 'raw_sim': float(raw_sim)}

    return None


# we need hard negatives (i read this in a research paper it improves model retieval accuracy)
# since it forces the model to actually learn
def chooseNegtiveRows(anchor_idx, positive_idx, sampled_rows, candidate_indices, doc_mm, query_mm):
    if not candidate_indices:
        return []

    anchor = sampled_rows[anchor_idx]
    anchor_fp = to_text(anchor.get('fp'))
    anchor_cik = to_text(anchor.get('cik'))

    q = np.asarray(query_mm[anchor_idx]).reshape(1, -1)
    cand_vecs = np.asarray(doc_mm[candidate_indices])
    sims = cosine_similarity(q, cand_vecs)[0]

    scored = []
    for i, cand_idx in enumerate(candidate_indices):
        if cand_idx == anchor_idx or cand_idx == positive_idx:
            continue
        cand = sampled_rows[cand_idx]
        sim = float(sims[i])
        hardness = 0.0
        if to_text(cand.get('cik')) == anchor_cik and to_text(cand.get('fp')) != anchor_fp:
            hardness += 0.08
        if to_text(cand.get('fp')) == anchor_fp:
            hardness += 0.04
        if 0.20 <= sim <= 0.90:
            hardness += 0.03
        scored.append((sim + hardness, sim, cand_idx))

    scored.sort(reverse=True, key=lambda x: x[0])

    chosen = []
    used = set()
    for score, raw_sim, cand_idx in scored:
        if cand_idx in used:
            continue
        used.add(cand_idx)
        chosen.append({'idx': cand_idx, 'score': float(score), 'raw_sim': float(raw_sim)})
        if len(chosen) >= DISTILL_NEGATIVE_COUNT:
            break

    return chosen


def build_distill_update(row, backend, teacher_model_name, embed_dim, candidate_pool_name, positive_row, positive_choice, negative_rows, negative_choices):
    obj = {
        'sampled': True,
        'split': 'train',
        'teacher_model': teacher_model_name,
        'teacher_backend': backend,
        'teacher_embedding_dim': int(embed_dim),
        'pseudo_query': row['pseudo_query'],
        'query_strategy': row['query_strategy'],
        'detected_section': row['detected_section'],
        'candidate_pool': candidate_pool_name,
        'distill_version': DISTILL_VERSION,
        'distilled_at': get_utc_iso(),
        'negative_count': len(negative_rows)
    }

    if positive_row:
        obj['teacher_pos_chunk_id'] = to_text(positive_row.get('chunk_id'))
        obj['teacher_pos_doc_id'] = to_text(positive_row.get('_id'))
        obj['teacher_pos_score'] = float(positive_choice['score'])
        obj['teacher_pos_raw_sim'] = float(positive_choice['raw_sim'])
    else:
        obj['teacher_pos_chunk_id'] = ''
        obj['teacher_pos_doc_id'] = ''
        obj['teacher_pos_score'] = None
        obj['teacher_pos_raw_sim'] = None

    obj['teacher_neg_chunk_ids'] = [to_text(x.get('chunk_id')) for x in negative_rows]
    obj['teacher_neg_doc_ids'] = [to_text(x.get('_id')) for x in negative_rows]
    obj['teacher_neg_scores'] = [float(x['score']) for x in negative_choices]
    obj['teacher_neg_raw_sims'] = [float(x['raw_sim']) for x in negative_choices]

    return UpdateOne({'_id': ObjectId(row['_id'])}, {'$set': {'distill_v3': obj}}, upsert=False)


def flush_updates_to_mongo(collection, state_path, updates, up_to_row, with_positive):
    if not updates:
        return
    logStep(f'Writing {len(updates):,} Mongo updates...')
    result = collection.bulk_write(updates, ordered=False)
    logStep(f'Mongo write complete. matched={getattr(result, "matched_count", 0):,} modified={getattr(result, "modified_count", 0):,}')
    state = load_json(state_path, {})
    state['processed_rows'] = up_to_row
    state['with_positive'] = with_positive
    save_json(state_path, state)


def processDistilChunk(sampled_rows, indexes, query_mm, doc_mm, start_idx, end_idx, backend, teacher_model_name, dim):
    updates = []
    with_positive = 0

    for anchor_idx in range(start_idx, end_idx):
        row = sampled_rows[anchor_idx]
        candidate_indices, pool_name = build_candidate_rows(anchor_idx, sampled_rows, indexes)
        positive_choice = choose_positive_row(anchor_idx, sampled_rows, candidate_indices, doc_mm, query_mm)

        positive_row = None
        positive_idx = None
        if positive_choice:
            positive_idx = positive_choice['idx']
            positive_row = sampled_rows[positive_idx]
            with_positive += 1

        negative_choices = chooseNegtiveRows(anchor_idx, positive_idx, sampled_rows, candidate_indices, doc_mm, query_mm)
        negative_rows = [sampled_rows[x['idx']] for x in negative_choices]

        updates.append(build_distill_update(
            row=row,
            backend=backend,
            teacher_model_name=teacher_model_name,
            embed_dim=dim,
            candidate_pool_name=pool_name,
            positive_row=positive_row,
            positive_choice=positive_choice,
            negative_rows=negative_rows,
            negative_choices=negative_choices
        ))

    return updates, with_positive


def run_distill():
    missing_env = [k for k, v in [('MONGODB_URI', MONGODB_URI), ('MONGODB_DB', MONGODB_DB), ('MONGODB_COLLECTION', MONGODB_COLLECTION)] if not v]
    if missing_env:
        raise Exception(f'Missing required environment variables: {", ".join(missing_env)}')
    logStep('Running MLX preflight check...')
    encode, backend, resolved_model_name = load_teacher_embedder(DISTILL_MODEL)
    test_vec = encode(['hello world'], batch_size=1)
    logStep(f'Preflight OK. backend={backend} shape={test_vec.shape}')
    if DISTILL_PREFLIGHT_ONLY:
        logStep('DISTILL_PREFLIGHT_ONLY=1 so exiting before traversal.')
        return

    started = time.time()
    logStep('Starting 5-distill.py...')
    logStep(f'MongoDB URI: {MONGODB_URI}')
    logStep(f'Database: {MONGODB_DB}')
    logStep(f'Collection: {MONGODB_COLLECTION}')
    logStep(f'Distill sample size: {DISTILL_SAMPLE_SIZE:,}')
    logStep(f'Year range: {DISTILL_START_YEAR} - {DISTILL_END_YEAR}')
    logStep(f'Teacher model: requested={DISTILL_MODEL} resolved={resolved_model_name}')
    logStep(f'Teacher dtype preference: {DISTILL_MODEL_DTYPE}')
    logStep(f'Workdir: {DISTILL_WORKDIR}')

    make_dir(DISTILL_WORKDIR)
    collection = getChunksColllection()
    ensure_collection_indexes(collection)

    state_path = os.path.join(DISTILL_WORKDIR, 'state.json')
    sample_path = os.path.join(DISTILL_WORKDIR, 'sample.jsonl')

    build_or_extend_sampel_file(collection, sample_path, state_path)

    sampled_rows = load_sampled_rows(sample_path)

    n_rows = len(sampled_rows)
    logStep(f'Sample rows loaded: {n_rows:,}')

    state = load_json(state_path, {})
    if 'embedding_dim' not in state:
        dim = int(encode([sampled_rows[0]['pseudo_query']], batch_size=1).shape[1])
        state['embedding_dim'] = dim
        save_json(state_path, state)
    else:
        dim = int(state['embedding_dim'])

    logStep(f'Embedding dimension: {dim}')

    query_mm, doc_mm = ensureVectorMemmaps(DISTILL_WORKDIR, n_rows, dim)

    indexes = build_lookup_indeces(sampled_rows)

    processed_rows = int(state.get('processed_rows', 0))
    if processed_rows > n_rows:
        logStep(f'processed_rows ({processed_rows:,}) exceeds sample rows ({n_rows:,}); clamping.')
        processed_rows = n_rows
        state['processed_rows'] = processed_rows
        save_json(state_path, state)
    total_with_positive = int(state.get('with_positive', 0))

    logStep(f'Resuming from row index {processed_rows:,}')

    for start_idx in range(processed_rows, n_rows, DISTILL_FLUSH_EVERY):
        end_idx = min(start_idx + DISTILL_FLUSH_EVERY, n_rows)
        logStep(f'Processing rows {start_idx:,} to {end_idx - 1:,}...')

        batch_queries = [sampled_rows[i]['pseudo_query'] for i in range(start_idx, end_idx)]
        batch_docs = [sampled_rows[i]['text'] for i in range(start_idx, end_idx)]

        q_vecs = normalize_vector_rows(encode(batch_queries, batch_size=DISTILL_BATCH_SIZE))
        d_vecs = normalize_vector_rows(encode(batch_docs, batch_size=DISTILL_BATCH_SIZE))

        query_mm[start_idx:end_idx] = q_vecs
        doc_mm[start_idx:end_idx] = d_vecs
        query_mm.flush()
        doc_mm.flush()

        updates, local_with_positive = processDistilChunk(
            sampled_rows=sampled_rows,
            indexes=indexes,
            query_mm=query_mm,
            doc_mm=doc_mm,
            start_idx=start_idx,
            end_idx=end_idx,
            backend=backend,
            teacher_model_name=resolved_model_name,
            dim=dim
        )

        total_with_positive += local_with_positive
        flush_updates_to_mongo(collection, state_path, updates, end_idx, total_with_positive)
        logStep(f'Finished chunk ending at row {end_idx:,}; positives so far={total_with_positive:,}')

    elapsed = time.time() - started
    logStep('Done.')
    logStep(f'Elapsed seconds: {elapsed:,.2f}')
    logStep(f'Elapsed hours: {elapsed / 3600:,.2f}')




if __name__ == '__main__':
    run_distill()
