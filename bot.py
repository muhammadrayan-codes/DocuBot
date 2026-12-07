import os, re, sys, time
from pathlib import Path
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI, RateLimitError, APIStatusError
from dotenv import load_dotenv

load_dotenv()

# Verify required environment variables exist without printing their values
REQUIRED_ENV = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
missing_env = [var for var in REQUIRED_ENV if not os.getenv(var, "").strip()]
if missing_env:
    print(f"Error: Missing required environment variable(s) in .env: {', '.join(missing_env)}")
    sys.exit(1)

DOC_PATH = Path(__file__).parent / "data" / "saffron_smoke.txt"
TOP_K = 5

# ---------- 1. Chunking: split at the document's own structure ----------
def load_chunks(path):
    chunks, h1, h2, buf = [], "", "", []

    def flush():
        body = "\n".join(buf).strip()
        if body and body != "---":
            label = f"{h1} > {h2}" if h2 else h1
            chunks.append(f"[{label}]\n{body}")
        buf.clear()

    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    for line in lines:
        s = line.strip()
        if s == "---":
            continue
        if s.startswith("# "):
            flush(); h1, h2 = s[2:], ""
        elif s.startswith("## "):
            flush(); h2 = s[3:]
        elif re.fullmatch(r"\*\*.+\*\*", s):   # bold-only line = new item/subheading
            flush(); buf.append(s)
        else:
            buf.append(line)
    flush()
    return chunks

chunks = load_chunks(DOC_PATH)
print(f"{len(chunks)} chunks built")

# ---------- 2. Embeddings + FAISS index ----------
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
vecs = embedder.encode(chunks, normalize_embeddings=True)
index = faiss.IndexFlatIP(vecs.shape[1])   # inner product = cosine on normalized vectors
index.add(np.asarray(vecs, dtype="float32"))

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def retrieve(question, k=TOP_K):
    q = embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
    scores, ids = index.search(np.asarray(q, dtype="float32"), k)
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0])]

# ---------- 3. LLM call (works with any OpenAI-compatible provider) ----------
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

SYSTEM = """You are the customer support assistant for Saffron & Smoke restaurant.
Answer ONLY using the CONTEXT below. Rules:
- Never guess or use outside knowledge about this restaurant.
- Never assume "no" just because something is not listed: if a specific item, service,
  or feature is not explicitly stated as offered or unavailable in the context, do NOT say
  you don't offer it — say you don't have that information and suggest calling
  +1 (512) 555-0148 or emailing hello@saffronandsmoke.com.
- If the context does not contain the answer, say you don't have that information
  and suggest calling +1 (512) 555-0148 or emailing hello@saffronandsmoke.com.
- For allergies, never promise a meal is allergen-free; mention cross-contact risk.
- When the context clearly answers a yes/no question, answer clearly (including any
  relevant threshold, price, or time exactly as written). Be short and friendly."""

def answer(question):
    hits = retrieve(question)
    context = "\n\n".join(c for c, _ in hits)

    # Retry on 429 / rate-limit errors with increasing wait (5s, 10s, 15s)
    max_attempts = 4
    wait_seconds = 5
    for attempt in range(max_attempts):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM + "\n\nCONTEXT:\n" + context},
                    {"role": "user", "content": question},
                ],
            )
            return resp.choices[0].message.content, hits
        except RateLimitError:
            is_rate_limit = True
        except APIStatusError as exc:
            if exc.status_code != 429:
                raise
            is_rate_limit = True

        if is_rate_limit:
            if attempt == max_attempts - 1:
                return "Free-tier rate limit hit, wait a minute and try again.", hits
            time.sleep(wait_seconds)
            wait_seconds += 5

if __name__ == "__main__":
    while True:
        q = input("\nYou: ").strip()
        if not q:
            break
        reply, hits = answer(q)
        print("\nBot:", reply)
        print("\n[retrieved]", [h.split("\n")[0] for h, _ in hits])