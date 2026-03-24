import time
from pymongo import UpdateOne
from lib import helpers

CHUNK_READ_BATCH = 1000
CHUNK_WRITE_BATCH = 500
PROGRESS_LOG_EVERY = 10000


# So this funceetion basically takes in the text and chunks through removing any null bytes that are there or whitspaces
def scrub_chunk_text(text):
    try:
        if not text:
            return ""
        text = text.replace("\x00", " ")
        return " ".join(text.split()).strip()
    except Exception:
        return ""


# if we have a chunk record thats marked as okay then it streams it
def stream_ready_chunks(chunks):
    chunk_cursor = None
    try:
        chunk_cursor = chunks.find({"status": "ok"}, {"_id": 1, "text": 1}, no_cursor_timeout=True).batch_size(CHUNK_READ_BATCH)
        for chunk_doc in chunk_cursor:
            yield chunk_doc
    except Exception as error:
        print(f"ERROR:\n\nFile:\n/src/4-clean.py\nFunction:\nstream_ready_chunks()\nError:\n{error}")
    finally:
        try:
            if chunk_cursor:
                chunk_cursor.close()
        except Exception:
            pass


# this one cleans mongodb text and writes if there are any changes to the mongodb in batches
def clean_chunk_text_in_db():
    try:
        db = helpers.get_mongodb()
        chunks = db["chunks"]
        scanned = 0
        updated = 0
        changed = 0
        write_ops = []
        started_at = time.time()

        for chunk_doc in stream_ready_chunks(chunks):
            try:
                scanned += 1
                original_text = chunk_doc.get("text", "")
                cleaned_text = scrub_chunk_text(original_text)
                if cleaned_text != original_text:
                    changed += 1
                    write_ops.append(UpdateOne({"_id": chunk_doc["_id"]}, {"$set": {"text": cleaned_text}}))
                if len(write_ops) >= CHUNK_WRITE_BATCH:
                    result = chunks.bulk_write(write_ops, ordered=False)
                    updated += result.modified_count
                    write_ops = []
                if scanned % PROGRESS_LOG_EVERY == 0:
                    print("progress:", "scanned =", scanned, "changed =", changed, "updated =", updated, "elapsed_sec =", round(time.time() - started_at, 2))
            except Exception as error:
                print(f"ERROR:\n\nFile:\n/src/4-clean.py\nFunction:\nclean_chunk_text_in_db()\nError:\n{error}")
                continue

        if write_ops:
            result = chunks.bulk_write(write_ops, ordered=False)
            updated += result.modified_count

        print("done")
        print("scanned", scanned)
        print("changed", changed)
        print("updated", updated)
        print("elapsed_sec", round(time.time() - started_at, 2))
    except Exception as error:
        print(f"ERROR:\n\nFile:\n/src/4-clean.py\nFunction:\nclean_chunk_text_in_db()\nError:\n{error}")


if __name__ == "__main__":
    clean_chunk_text_in_db()
