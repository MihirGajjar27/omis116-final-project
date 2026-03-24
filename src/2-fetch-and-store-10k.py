import asyncio
import aiohttp
import re
import time
import ssl
import certifi
from bs4 import BeautifulSoup
from lib import helpers

# config stuff for edgarr
BASE = "https://www.sec.gov/Archives/"
RPS = 10
CONCURRENCY = 20

# this is hte func that extracts the raw data from the tenkdoc.
def extract_10k_payload(raw):
    if not raw:
        return None
    for m in re.finditer(r"<DOCUMENT>(.*?)</DOCUMENT>", raw, flags=re.I | re.S):
        block = m.group(1)
        mtype = re.search(r"<TYPE>([^\n<]*)", block, flags=re.I)
        if not mtype:
            continue
        if (mtype.group(1) or "").strip().upper() != "10-K":
            continue
        mtext = re.search(r"<TEXT>(.*?)</TEXT>", block, flags=re.I | re.S)
        if mtext:
            return mtext.group(1).strip()
        mtext2 = re.search(r"<TEXT>(.*)", block, flags=re.I | re.S)
        if mtext2:
            return mtext2.group(1).strip()
    return None


def normalize(s):
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return "\n".join([line.rstrip() for line in s.split("\n")]).strip()

# converts html to txt since edgar 10k is in xml format which can be read in as html
def html_to_text(payload):
    if not payload:
        return ""
    s = payload.strip()
    looks_html = ("<html" in s.lower()) or ("<body" in s.lower()) or ("<ix:" in s.lower()) or ("</div" in s.lower())
    if not looks_html:
        return normalize(s)

    try:
        soup = BeautifulSoup(s, "lxml")
    except Exception:
        soup = BeautifulSoup(s, "html.parser")

    for t in soup(["script", "style"]):
        t.decompose()

    for div in soup.find_all("div"):
        style = div.get("style") or ""
        if "display:none" in style.replace(" ", "").lower():
            div.decompose()

    for tag in soup.find_all(True):
        name = (tag.name or "").lower()
        if name in ["ix:header", "ix:hidden"]:
            tag.decompose()

    for t in soup.find_all("table"):
        t.decompose()

    return normalize(soup.get_text("\n"))


async def rate_wait(state):
    async with state["lock"]:
        now = time.monotonic()
        gap = (state["last"] + (1.0 / RPS)) - now
        if gap > 0:
            await asyncio.sleep(gap)
        state["last"] = time.monotonic()


async def fetch_text(session, url, headers, rate_state):
    await rate_wait(rate_state)
    async with session.get(url, headers=headers) as r:
        b = await r.read()
        try:
            return r.status, b.decode("utf-8")
        except Exception:
            return r.status, b.decode("latin-1", errors="ignore")


def get_stored_fp_set(out_col):
    s = set()
    for d in out_col.find({}, {"_id": 0, "fp": 1}).batch_size(5000):
        fp = d.get("fp")
        if fp:
            s.add(fp)
    return s


# herei save to mongo temporarily
def save_doc(out_col, fp, out_doc):
    out_col.update_one({"fp": fp}, {"$setOnInsert": out_doc}, upsert=True)


async def worker(q, session, headers, rate_state, out, stats):
    while True:
        doc = await q.get()
        if doc is None:
            q.task_done()
            return

        try:
            fp = doc.get("fp")
            if not fp:
                stats["skipped"] += 1
                q.task_done()
                continue

            url = BASE + fp.lstrip("/")
            status, raw = await fetch_text(session, url, headers, rate_state)

            payload = extract_10k_payload(raw) if status == 200 else None
            clean = html_to_text(payload) if payload else ""

            out_doc = {
                "fp": fp,
                "zcik": doc.get("zcik"),
                "cik": doc.get("cik"),
                "cname": doc.get("cname"),
                "date_filed": doc.get("date_filed"),
                "year": doc.get("year"),
                "quarter": doc.get("quarter"),
                "url": url,
                "http_status": status,
                "status": "ok" if (status == 200 and len(clean) >= 2000) else ("warn_short" if status == 200 else "error"),
                "text": clean,
                "text_len": len(clean),
            }

            await asyncio.to_thread(save_doc, out, fp, out_doc)

            if out_doc["status"] == "ok":
                stats["ok"] += 1
            elif out_doc["status"] == "warn_short":
                stats["warn_short"] += 1
            else:
                stats["error"] += 1

        except Exception as e:
            stats["error"] += 1
            if stats["error"] % 50 == 0:
                print("worker error:", repr(e))

        done = stats["ok"] + stats["warn_short"] + stats["error"] + stats["skipped"]
        if done % 200 == 0:
            print("progress", done, dict(stats))

        q.task_done()


async def heartbeat(stats):
    while True:
        await asyncio.sleep(10)
        done = stats["ok"] + stats["warn_short"] + stats["error"] + stats["skipped"]
        print("heartbeat", done, dict(stats))


# we basically streamm the indexes from edgarapi and get only 10ks
def produce_missing_docs(idx_col, stored_set, loop, q):
    for d in idx_col.find({"form_type": "10-K"}, {"_id": 0}).batch_size(200):
        fp = d.get("fp")
        if not fp or fp in stored_set:
            continue
        asyncio.run_coroutine_threadsafe(q.put(d), loop).result()

    for _ in range(CONCURRENCY):
        asyncio.run_coroutine_threadsafe(q.put(None), loop).result()


async def main():
    db = helpers.get_mongodb()
    idx = db["indexes"]
    out = db["filings_text"]
    out.create_index("fp", unique=True)

    print("loading stored fps...")
    stored = await asyncio.to_thread(get_stored_fp_set, out)
    print("stored count:", len(stored))

    headers = helpers.get_sec_headers()
    headers["Connection"] = "close"

    rate_state = {"last": 0.0, "lock": asyncio.Lock()}
    q = asyncio.Queue(maxsize=CONCURRENCY * 3)
    stats = {"ok": 0, "warn_short": 0, "error": 0, "skipped": 0}

    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_ctx)

    timeout = aiohttp.ClientTimeout(total=90)  # make hangs actually end

    loop = asyncio.get_running_loop()

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        workers = [asyncio.create_task(worker(q, session, headers, rate_state, out, stats)) for _ in range(CONCURRENCY)]
        hb = asyncio.create_task(heartbeat(stats))

        producer = asyncio.to_thread(produce_missing_docs, idx, stored, loop, q)

        await producer
        await q.join()

        for w in workers:
            await w

        hb.cancel()

    print("done", dict(stats))


if __name__ == "__main__":
    asyncio.run(main())