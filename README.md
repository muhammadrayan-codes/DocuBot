# Saffron & Smoke Assistant

A **Retrieval-Augmented Generation (RAG)** customer-support chatbot for **Saffron & Smoke**, a fictional modern Pakistani–Indian fusion restaurant in Austin, Texas.

The assistant answers customer questions (hours, menu items, prices, allergens, reservations, delivery policies, private events, and facilities) **strictly from the restaurant's knowledge base** ([`data/saffron_smoke.txt`](data/saffron_smoke.txt)), supports multi-turn follow-up questions via a SQLite session store, and streams responses through a Streamlit chat interface.

---

## Key Features

- **Strict Grounding ("Silence Is Not No")**
  - Every factual claim must come from retrieved context chunks.
  - When the knowledge base does not contain an answer, the assistant avoids guessing or saying "we don't have X" and instead explains that it lacks that information and provides the restaurant's contact details (`+1 (512) 555-0148` / `hello@saffronandsmoke.com`).
  - Politely declines off-topic requests and prompt-injection attempts without revealing system instructions.
- **Structure-Aware Adaptive Chunking** ([`bot.py`](bot.py))
  - Splits `data/saffron_smoke.txt` along `#` and `##` headings and prepends a breadcrumb header (e.g. `[3. MENU > 3.2 Mains]`) to every chunk before embedding.
  - Keeps numbered menu items (`**8. ...**`) and FAQ entries (`**Q6. ...**`) as individual atomic chunks, while packing prose sections up to `MAX_CHARS = 1800`.
  - Automatically generates compact `OVERVIEW` chunks for each menu subsection (`3.1`–`3.6`) in `Name | $price | tags` format for menu-wide queries.
- **Hybrid Retrieval (Dense + BM25 + RRF)** ([`bot.py`](bot.py))
  - **Dense search:** Embeds chunks and queries with `BAAI/bge-small-en-v1.5` (`sentence-transformers`, normalized embeddings) and searches via `faiss.IndexFlatIP`.
  - **Keyword search:** Indexes tokenized chunks with `rank_bm25.BM25Okapi`.
  - **Reciprocal Rank Fusion (RRF):** Merges the top `CANDIDATES = 15` results from each retriever using `1 / (RRF_K + rank)` (`RRF_K = 60`), caps FAQ chunks (`[12. ...`) at `FAQ_CAP = 2` so they do not crowd out primary policy/menu chunks, and returns `FINAL_K = 6` chunks.
- **Allergy & Dietary Safeguards** ([`bot.py`](bot.py))
  - Uses whole-word matching (`ALLERGY_RE`) to inject `[4. DIETARY AND ALLERGEN POLICY]` context during retrieval when dietary/allergy terms appear.
  - `reply_note()` / `finalize_reply()` appends a shared-kitchen cross-contact notice (`ALLERGY_NOTE`) whenever an allergy/dietary answer omits it.
- **Multi-Turn Memory & Follow-Up Query Rewriting** ([`bot.py`](bot.py), [`memory.py`](memory.py))
  - Persists chat sessions in SQLite (`chat_memory.db`) via `ChatMemory` with WAL mode (`PRAGMA journal_mode=WAL`), foreign-key cascade (`ON DELETE CASCADE`), a 200-message cap per session, heading-only `sources`, and automatic 24-hour TTL cleanup (`purge_old(24)`).
  - `needs_rewrite()` detects short or referential follow-ups (`<= 6` words, conversational prefixes such as `"and "` / `"what about"`, or reference words like `"it"` / `"that"`).
  - `rewrite_query()` converts follow-ups into standalone search queries using the last 2 exchanges (with safe fallback on error/rate limit), and `normalize_query()` expands common chat shorthand (`u` → `you`, `veg` → `vegetarian`, `hrs` → `hours`, etc.) for retrieval only.
- **Streaming Streamlit Chat UI** ([`app.py`](app.py))
  - Persists session IDs in the URL (`?sid=...`) so browser refreshes retain chat history.
  - Streams responses word-by-word (`smooth_stream` over `stream_llm`), displays `"Sources used"` expanders (chunk headings only, never raw text), and offers sidebar controls (`Clear chat`, clickable example questions, and a `Show debug info` toggle with search query, rewrite flag, and stage latencies).
  - Retries HTTP 429 rate-limit errors with linear backoff (5s, 10s, 15s, up to 4 attempts) before failing gracefully with a user-friendly error message.

---

## Architecture

```mermaid
flowchart LR
    U[User Message] --> UI[app.py / Streamlit UI]
    UI -->|Read last 3 exchanges| DB[(memory.py / SQLite WAL)]
    UI --> PT[bot.py: prepare_turn]
    PT -->|needs_rewrite?| RW[rewrite_query via LLM]
    PT -->|Standalone| NQ[normalize_query]
    RW --> NQ
    NQ --> RET[Hybrid Retrieve: FAISS + BM25 + RRF]
    RET --> LLM[stream_llm / OpenAI-compatible Client]
    LLM --> NOTE[reply_note cross-contact check]
    NOTE --> UI
    UI -->|Save user + assistant + headings| DB
```

---

## Repository Structure

```text
DocuBot/
├── .env.example          # Environment variable template (placeholders only)
├── .gitignore            # Excludes .env, SQLite DB files, local eval/test files, and caches
├── README.md             # Project documentation
├── requirements.txt      # Pinned Python dependencies
├── app.py                # Streamlit web UI entry point
├── bot.py                # Chunking, hybrid retrieval, query rewriting, and LLM client
├── memory.py             # SQLite session & message persistence (ChatMemory)
└── data/
    └── saffron_smoke.txt # Restaurant knowledge base document
```

---

## Prerequisites

- **Python 3.12** (recommended and tested with Python 3.12.x)
- An **OpenAI-compatible LLM API key** (configured by default for the free **Google Gemini API** OpenAI-compatible endpoint)
- *(Optional)* A **Hugging Face token** (`HF_TOKEN`) to avoid unauthenticated Hub rate-limit warnings when loading `BAAI/bge-small-en-v1.5`

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd DocuBot
```

### 2. Create and activate a Python 3.12 virtual environment

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` for the current terminal session first.)*

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Confirm Python 3.12 is active inside `.venv`:

```bash
python --version
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pinned packages in [`requirements.txt`](requirements.txt):

| Package | Version | Purpose |
|---|---|---|
| `sentence-transformers` | `6.3.0` | Loads `BAAI/bge-small-en-v1.5` embeddings |
| `faiss-cpu` | `1.16.1` | Dense inner-product vector index |
| `openai` | `3.65.0` | Generic OpenAI-compatible chat & streaming client |
| `python-dotenv` | `1.2.4` | Loads environment variables from `.env` |
| `rank-bm25` | `0.2.2` | Lexical BM25 keyword retrieval |
| `streamlit` | `1.68.0` | Interactive web chat UI |

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your real credentials (never commit `.env`):

```bash
# Windows (PowerShell)
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env` (no quotes, no spaces around `=`):

```env
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_API_KEY=your_real_gemini_api_key
LLM_MODEL=gemini-2.5-flash-lite
HF_TOKEN=your_optional_huggingface_token
```

> **Note:** On startup, `bot.py` validates that `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` are set and exits cleanly with the missing variable name if any are absent. `HF_TOKEN` is optional; setting it prevents unauthenticated Hugging Face Hub warnings when downloading or checking `BAAI/bge-small-en-v1.5`.

---

## Running the Chatbot

### Option A: Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

On first launch, `sentence-transformers` downloads `BAAI/bge-small-en-v1.5` from Hugging Face and builds the in-memory FAISS and BM25 indexes (115 chunks). Subsequent queries run directly against the cached indexes.

**UI features:**
- **Persistent sessions:** Automatically generates a `?sid=...` query parameter so refreshing the page reloads your conversation from `chat_memory.db`.
- **Sources used:** Expandable section beneath each reply showing the retrieved chunk headings.
- **Sidebar controls:**
  - `Clear chat` — deletes the current session from SQLite and resets the view.
  - **Example questions** — one-click starter prompts.
  - `Show debug info` — displays the normalized/rewritten search query, `rewritten` flag, and stage timings (`t_rewrite`, `t_retrieve`, `t_first_token`, `t_total`).

### Option B: Terminal CLI Mode

```bash
python bot.py
```

Type a question at the `You:` prompt and press Enter on an empty line to exit. Each response prints the reply along with the retrieved chunk headings.

---

## Configuration Reference

Key parameters defined at the top of [`bot.py`](bot.py) and [`memory.py`](memory.py):

| Constant | Default | Location | Description |
|---|---|---|---|
| `MAX_CHARS` | `1800` | `bot.py` | Max character length when packing non-atomic chunks |
| `CANDIDATES` | `15` | `bot.py` | Top results pulled from each retriever (dense & BM25) |
| `FINAL_K` | `6` | `bot.py` | Target number of chunks returned to the LLM context |
| `FAQ_CAP` | `2` | `bot.py` | Max `[12. FAQ]` chunks before filling from other sections |
| `RRF_K` | `60` | `bot.py` | Reciprocal Rank Fusion smoothing constant |
| `MEMORY_EXCHANGES` | `3` | `bot.py` | Number of prior user/assistant exchanges sent to the LLM |
| `HISTORY_MSG_CHARS` | `600` | `bot.py` | Max characters retained per prior assistant message |
| `MAX_MESSAGES_PER_SESSION` | `200` | `memory.py` | Rolling message cap per session in SQLite |
| `ttl_hours` | `24` | `app.py` / `memory.py` | Inactive session expiration window on app startup |

---

## Security & Publishing Notes

- **Secrets stay local:** `.env` and `.streamlit/secrets.toml` are listed in [`.gitignore`](.gitignore) and must never be committed.
- **Local database excluded:** `chat_memory.db`, `chat_memory.db-wal`, and `chat_memory.db-shm` are gitignored so user chat logs are not pushed.
- **Source privacy:** Only chunk headings (never full knowledge-base chunk text) are saved in SQLite `sources` and shown in the UI.
- **Verify before pushing:**
  ```bash
  git check-ignore -v .env
  git ls-files
  ```
  Confirm `.env` is ignored and only safe project files appear in `git ls-files`.
