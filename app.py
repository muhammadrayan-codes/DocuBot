import re
import time
from uuid import uuid4
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
st.set_page_config(
    page_title="Saffron & Smoke",
    page_icon="🔥",
    layout="centered",
    initial_sidebar_state="collapsed",
)

from bot import MEMORY_EXCHANGES, prepare_turn, reply_note, stream_llm
from memory import ChatMemory

WELCOME_QUESTIONS = (
    "What are your opening hours?",
    "Which mains are vegetarian?",
    "Can I book a table online?",
)

SIDEBAR_QUESTIONS = (
    "What are your opening hours?",
    "Which mains are vegetarian?",
    "Can I book a table online?",
    "Do you deliver?",
)

STREAM_PIECE_RE = re.compile(r"\S+\s*|\s+")
STREAM_WORD_DELAY = 0.015

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Young+Serif&display=swap');

:root {
  --smoke-plum: #241C26;
  --saffron: #E8A317;
  --chili: #9E2A2B;
  --chili-dark: #7F2122;
  --page-bg: #FFFFFF;
  --ink: #1F1A21;
  --muted: #5F5663;
  --assistant-bg: #FAF6F0;
  --assistant-border: #EADFCB;
  --user-bg: #241C26;
}

/* Global typography & white page */
html, body, [class*="css"], .stApp {
  font-family: "Figtree", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  color: var(--ink) !important;
  background-color: var(--page-bg) !important;
}

h1, h2, h3, .ss-brand {
  font-family: "Young Serif", Georgia, "Times New Roman", serif !important;
}

/* Hide Streamlit default menu, footer, deploy/header chrome */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
  visibility: hidden !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
}
/* Keep sidebar toggle button visible & legible */
button[data-testid="stExpandSidebarButton"],
button[data-testid="collapsedControl"] {
  color: var(--smoke-plum) !important;
  background: #FFFFFF !important;
  border: 1px solid #E5DCE8 !important;
  border-radius: 10px !important;
}

.block-container {
  max-width: 780px !important;
  padding-top: 1.4rem !important;
  padding-bottom: 5rem !important;
  padding-left: 1.1rem !important;
  padding-right: 1.1rem !important;
}

/* Sidebar: smoke plum */
section[data-testid="stSidebar"] {
  background-color: var(--smoke-plum) !important;
  border-right: 2px solid rgba(232, 163, 23, 0.35);
}
section[data-testid="stSidebar"] * {
  color: #F7F2F5 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  font-family: "Young Serif", Georgia, serif !important;
  color: var(--saffron) !important;
  letter-spacing: 0.01em;
}
section[data-testid="stSidebar"] .stButton > button {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  padding: 0.55rem 0.9rem !important;
  transition: background-color 0.15s ease, transform 0.1s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background-color: var(--chili-dark) !important;
  border: none !important;
  transform: translateY(-1px);
}
section[data-testid="stSidebar"] hr {
  border-color: rgba(232, 163, 23, 0.25) !important;
}

/* Header band */
.ss-header {
  background: linear-gradient(135deg, #241C26 0%, #322435 100%);
  border-radius: 18px;
  padding: 1.5rem 1.7rem;
  margin-bottom: 1.35rem;
  border-bottom: 4px solid var(--saffron);
  box-shadow: 0 10px 26px rgba(36, 28, 38, 0.14);
}
.ss-header-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem;
  flex-wrap: wrap;
}
.ss-brand {
  color: #FFFFFF;
  font-size: 2rem;
  line-height: 1.1;
  margin: 0;
  letter-spacing: 0.01em;
}
.ss-brand span {
  color: var(--saffron);
}
.ss-tagline {
  color: #EDE4EE;
  font-size: 1rem;
  margin: 0.35rem 0 0 0;
  font-weight: 500;
}
.ss-phone {
  display: inline-block;
  color: #241C26 !important;
  background-color: var(--saffron);
  text-decoration: none !important;
  font-weight: 700;
  font-size: 0.92rem;
  padding: 0.45rem 0.85rem;
  border-radius: 999px;
  white-space: nowrap;
}
.ss-meta {
  margin-top: 0.9rem;
  padding-top: 0.75rem;
  border-top: 1px solid rgba(255, 255, 255, 0.14);
  color: #DFD5E1;
  font-size: 0.84rem;
  line-height: 1.5;
}
.ss-meta strong {
  color: var(--saffron);
  font-weight: 600;
}

/* Welcome card */
.ss-welcome {
  background-color: #FAF6F0;
  border: 1px solid #EADFCB;
  border-left: 4px solid var(--saffron);
  border-radius: 14px;
  padding: 1.25rem 1.35rem;
  margin-bottom: 1rem;
}
.ss-welcome h3 {
  color: var(--smoke-plum) !important;
  margin: 0 0 0.35rem 0;
  font-size: 1.3rem;
}
.ss-welcome p {
  color: var(--muted);
  margin: 0;
  font-size: 0.96rem;
  line-height: 1.5;
}

/* Main area buttons (welcome chips) */
.stApp .main .stButton > button,
[data-testid="stAppViewContainer"] [data-testid="stMain"] .stButton > button {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  font-family: "Figtree", sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  padding: 0.65rem 0.85rem !important;
  min-height: 2.8rem !important;
  box-shadow: 0 2px 6px rgba(158, 42, 43, 0.22);
  transition: background-color 0.15s ease, transform 0.1s ease;
}
[data-testid="stAppViewContainer"] [data-testid="stMain"] .stButton > button:hover {
  background-color: var(--chili-dark) !important;
  transform: translateY(-1px);
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
  border-radius: 16px !important;
  padding: 0.95rem 1.15rem !important;
  margin-bottom: 0.85rem !important;
  gap: 0.8rem !important;
  box-shadow: 0 2px 8px rgba(36, 28, 38, 0.05);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background-color: var(--user-bg) !important;
  color: #FFFFFF !important;
  margin-left: 10% !important;
  border-bottom-right-radius: 5px !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) span {
  color: #FFFFFF !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  background-color: var(--assistant-bg) !important;
  border: 1px solid var(--assistant-border) !important;
  margin-right: 6% !important;
  border-bottom-left-radius: 5px !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) li {
  color: var(--ink) !important;
  line-height: 1.55 !important;
}
[data-testid="stChatMessageAvatarUser"] {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
}
[data-testid="stChatMessageAvatarAssistant"] {
  background-color: var(--saffron) !important;
  color: var(--smoke-plum) !important;
}

/* Chat input styling */
[data-testid="stChatInput"] textarea {
  font-family: "Figtree", sans-serif !important;
  color: var(--ink) !important;
}
[data-testid="stBottom"] {
  background: linear-gradient(180deg, rgba(255,255,255,0) 0%, #FFFFFF 28%) !important;
}

/* Responsive tweaks for phone screens */
@media (max-width: 640px) {
  .block-container {
    padding-top: 0.9rem !important;
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
  }
  .ss-header {
    padding: 1.15rem 1.15rem;
    border-radius: 14px;
  }
  .ss-brand {
    font-size: 1.55rem;
  }
  .ss-tagline {
    font-size: 0.92rem;
  }
  .ss-phone {
    font-size: 0.85rem;
    padding: 0.4rem 0.75rem;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: 4% !important;
  }
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    margin-right: 2% !important;
  }
}
</style>
"""


def smooth_stream(chunks, state):
    """Yield word-sized pieces from streamed API chunks so UI renders token-by-token."""
    ui_sleep = 0.0
    for chunk in chunks:
        pieces = STREAM_PIECE_RE.findall(chunk)
        for idx, piece in enumerate(pieces):
            yield piece
            if idx < len(pieces) - 1 or len(pieces) > 1:
                time.sleep(STREAM_WORD_DELAY)
                ui_sleep += STREAM_WORD_DELAY
    state["ui_sleep"] = ui_sleep


@st.cache_resource
def get_memory():
    """Initialize SQLite chat store and purge expired sessions once per process."""
    mem = ChatMemory()
    mem.purge_old(24)
    return mem


def render_debug(info):
    """Display retrieval and latency metadata for one assistant answer."""
    st.caption(
        f"Search query: `{info['search_query']}` | "
        f"Rewritten: `{info['rewritten']}` | "
        f"Rewrite: `{info['t_rewrite']:.3f}s` | "
        f"Retrieval: `{info['t_retrieve']:.3f}s` | "
        f"First token: `{info['t_first_token']:.3f}s` | "
        f"Total: `{info['t_total']:.3f}s`"
    )


def render_header():
    """Render the Saffron & Smoke header band using verified restaurant details."""
    st.markdown(
        """
        <div class="ss-header">
          <div class="ss-header-top">
            <div>
              <h1 class="ss-brand">Saffron <span>&amp;</span> Smoke</h1>
              <p class="ss-tagline">Pakistani-Indian kitchen in Austin</p>
            </div>
            <a class="ss-phone" href="tel:+15125550148">+1 (512) 555-0148</a>
          </div>
          <div class="ss-meta">
            <strong>Address:</strong> 1801 South Congress Avenue, Austin, TX 78704<br>
            <strong>Hours:</strong> Mon–Wed 11:30 AM–9:00 PM · Thu 11:30 AM–9:30 PM ·
            Fri 11:30 AM–10:30 PM · Sat 12:00 PM–10:30 PM · Sun 12:00 PM–8:30 PM
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_header()

    memory = get_memory()
    sid = st.query_params.get("sid")
    if not sid:
        sid = uuid4().hex
        st.query_params["sid"] = sid

    clicked_question = None
    with st.sidebar:
        st.subheader("Saffron & Smoke")
        if st.button("Clear chat", use_container_width=True):
            memory.clear(sid)
            debug_map = st.session_state.get("debug_by_msg", {})
            for key in [k for k in debug_map if k[0] == sid]:
                del debug_map[key]
            st.rerun()

        st.divider()
        st.subheader("Quick questions")
        for idx, q in enumerate(SIDEBAR_QUESTIONS):
            if st.button(q, key=f"sidebar_example_{idx}", use_container_width=True):
                clicked_question = q

        st.divider()
        dev_view = st.toggle("Developer view", value=False)
        st.caption("Chats are automatically deleted after 24 hours.")

    debug_by_msg = st.session_state.setdefault("debug_by_msg", {})
    saved_messages = memory.get_all(sid)

    if not saved_messages:
        st.markdown(
            """
            <div class="ss-welcome">
              <h3>Welcome to Saffron &amp; Smoke</h3>
              <p>Ask me about our menu, dietary options, opening hours, reservations,
              catering, or delivery. Tap a question below to get started.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        for idx, q in enumerate(WELCOME_QUESTIONS):
            with cols[idx]:
                if st.button(q, key=f"welcome_{idx}", use_container_width=True):
                    clicked_question = q

    for idx, msg in enumerate(saved_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and dev_view:
                if msg.get("sources"):
                    with st.expander("Sources used"):
                        for heading in msg["sources"]:
                            st.markdown(f"- `{heading}`")
                if (sid, idx) in debug_by_msg:
                    render_debug(debug_by_msg[(sid, idx)])

    prompt = st.chat_input("Ask about our menu, hours, reservations...") or clicked_question
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    history = memory.get_recent(sid, MEMORY_EXCHANGES * 2)

    with st.chat_message("assistant"):
        try:
            turn = prepare_turn(prompt, history=history)
            timings = {}
            stream_state = {}
            full_reply = st.write_stream(
                smooth_stream(stream_llm(turn["messages"], metrics=timings), stream_state)
            ) or ""
            note = reply_note(prompt, full_reply)
            if note:
                st.markdown(note)
                final_reply = f"{full_reply.rstrip()}\n\n{note}"
            else:
                final_reply = full_reply

            headings = [chunk.split("\n", 1)[0] for chunk, _ in turn["hits"]]
            if dev_view and headings:
                with st.expander("Sources used"):
                    for heading in headings:
                        st.markdown(f"- `{heading}`")

            memory.add_message(sid, "user", prompt)
            memory.add_message(sid, "assistant", final_reply, sources=headings)

            assistant_idx = len(memory.get_all(sid)) - 1
            t_first = timings.get("t_first_token", 0.0)
            t_total = max(timings.get("t_total", 0.0) - stream_state.get("ui_sleep", 0.0), t_first)
            debug_entry = {
                "search_query": turn["search_query"],
                "rewritten": turn["rewritten"],
                "t_rewrite": turn["t_rewrite"],
                "t_retrieve": turn["t_retrieve"],
                "t_first_token": t_first,
                "t_total": t_total,
            }
            debug_by_msg[(sid, assistant_idx)] = debug_entry
            if dev_view:
                render_debug(debug_entry)
        except Exception:
            st.error("The assistant is busy right now — please try again in a minute.")


if __name__ == "__main__":
    main()
