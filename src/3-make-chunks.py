import hashlib
from pymongo import UpdateOne
from lib import helpers

# config for chunk size and chaar overlap between teh chunks
CHUNK_SIZE = 2000
OVERLAP = 300
MIN_CHUNK_LEN = 500

# to create the chunk ids (helps us get uuid)
def make_chunk_id(fp, chunk_index, start_char, end_char):
    s = fp + "|" + str(chunk_index) + "|" + str(start_char) + "|" + str(end_char)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

# to split up the 10ks into the chunks fbased on the config
def chunk_text(text):
    chunks = []

    if not text:
        return chunks

    n = len(text)
    start = 0
    chunk_index = 0

    while start < n:
        end = start + CHUNK_SIZE
        if end > n:
            end = n

        chunk = text[start:end].strip()

        if len(chunk) >= MIN_CHUNK_LEN:
            chunks.append({
                "chunk_index": chunk_index,
                "start_char": start,
                "end_char": end,
                "text": chunk
            })
            chunk_index += 1

        if end >= n:
            break

        start = end - OVERLAP
        if start < 0:
            start = 0

    return chunks


# to go ahea d and go through the mongodb text filings
def process_filings_text():
    database = helpers.get_mongodb()
    filings_text = database["filings_text"]
    chunks = database["chunks"]

    chunks.create_index("chunk_id", unique=True)
    chunks.create_index("fp")
    chunks.create_index("cik")
    chunks.create_index("year")
    filings_text.create_index("chunked")

    agg = []
    filings_done = 0
    chunks_written = 0

    cursor = filings_text.find(
        {"status": "ok", "chunked": {"$ne": True}},
        {
            "_id": 1,
            "fp": 1,
            "cik": 1,
            "cname": 1,
            "date_filed": 1,
            "http_status": 1,
            "quarter": 1,
            "status": 1,
            "text": 1,
            "text_len": 1,
            "url": 1,
            "year": 1,
            "zcik": 1
        }
    ).batch_size(100)

    for filing in cursor:
        try:
            text = filing.get("text")
            if not text:
                filings_text.update_one(
                    {"_id": filing["_id"]},
                    {"$set": {"chunked": True, "chunk_count": 0}}
                )
                filings_done += 1
                continue

            filing_chunks = chunk_text(text)
            filing_ops = []

            for chunk in filing_chunks:
                chunk_doc = {
                    "chunk_id": make_chunk_id(
                        filing["fp"],
                        chunk["chunk_index"],
                        chunk["start_char"],
                        chunk["end_char"]
                    ),
                    "fp": filing.get("fp"),
                    "cik": filing.get("cik"),
                    "cname": filing.get("cname"),
                    "date_filed": filing.get("date_filed"),
                    "http_status": filing.get("http_status"),
                    "quarter": filing.get("quarter"),
                    "status": filing.get("status"),
                    "url": filing.get("url"),
                    "year": filing.get("year"),
                    "zcik": filing.get("zcik"),
                    "source_text_len": filing.get("text_len"),
                    "chunk_index": chunk["chunk_index"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "chunk_len": len(chunk["text"]),
                    "text": chunk["text"]
                }

                filing_ops.append(
                    UpdateOne(
                        filter={"chunk_id": chunk_doc["chunk_id"]},
                        update={"$set": chunk_doc},
                        upsert=True
                    )
                )

            if filing_ops:
                chunks.bulk_write(filing_ops, ordered=False)

            filings_text.update_one(
                {"_id": filing["_id"]},
                {"$set": {"chunked": True, "chunk_count": len(filing_chunks)}}
            )

            filings_done += 1
            chunks_written += len(filing_chunks)

            if filings_done % 100 == 0:
                print(f"filings_done={filings_done} chunks_written={chunks_written}")

        except Exception as e:
            print(f"ERROR:\n\nFile:\n/src/3-make-chunks.py\nFunction:\nprocess_filings_text()\nError:\n{e}")
            continue

    print(f"done\nfilings_done={filings_done}\nchunks_written={chunks_written}")


if __name__ == "__main__":
    process_filings_text()