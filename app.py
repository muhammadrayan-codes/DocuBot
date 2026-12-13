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
  --smoke-plum-soft: #312534;
  --saffron: #E8A317;
  --chili: #9E2A2B;
  --chili-dark: #7E1F20;
  --page-bg: #FFFFFF;
  --cream: #FAF7F2;
  --cream-border: #E8DFD1;
  --ink: #1F1A21;
  --muted: #5C5361;
}

html, body, .stApp {
  font-family: "Figtree", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  background-color: var(--page-bg) !important;
  color: var(--ink) !important;
}

/* Hide Streamlit default menu, footer, and right-side toolbar chrome (keep stToolbar so the sidebar expand button stays visible) */
#MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
  display: none !important;
  visibility: hidden !important;
}
header[data-testid="stHeader"],
[data-testid="stToolbar"] {
  background: transparent !important;
  pointer-events: none;
}
header[data-testid="stHeader"] button,
[data-testid="stToolbar"] button {
  pointer-events: auto;
}

/* Keep collapsed sidebar toggle clearly visible and clickable */
button[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
  display: inline-flex !important;
  visibility: visible !important;
  background-color: var(--smoke-plum) !important;
  color: #FFFFFF !important;
  border: 1px solid rgba(232, 163, 23, 0.45) !important;
  border-radius: 10px !important;
  box-shadow: 0 2px 8px rgba(36, 28, 38, 0.18) !important;
}
button[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] button svg,
[data-testid="stSidebarCollapseButton"] button svg {
  fill: #FFFFFF !important;
  color: #FFFFFF !important;
}

.block-container {
  max-width: 780px !important;
  padding-top: 1.5rem !important;
  padding-bottom: 6rem !important;
  padding-left: 1.2rem !important;
  padding-right: 1.2rem !important;
}

/* ---------- Sidebar: smoke plum ---------- */
section[data-testid="stSidebar"] {
  background-color: var(--smoke-plum) !important;
  border-right: 2px solid rgba(232, 163, 23, 0.35);
}
section[data-testid="stSidebar"] * {
  color: #F6F1F4 !important;
}
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  font-family: "Young Serif", Georgia, serif !important;
  color: var(--saffron) !important;
  font-size: 1.15rem !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"],
section[data-testid="stSidebar"] .stButton > button {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  padding: 0.55rem 0.9rem !important;
  transition: background-color 0.15s ease, transform 0.1s ease;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
section[data-testid="stSidebar"] .stButton > button:hover {
  background-color: var(--chili-dark) !important;
  color: #FFFFFF !important;
  border: none !important;
}
section[data-testid="stSidebar"] hr {
  border-color: rgba(232, 163, 23, 0.25) !important;
}

/* ---------- Header band ---------- */
.ss-header {
  background: linear-gradient(135deg, var(--smoke-plum) 0%, var(--smoke-plum-soft) 100%);
  border-radius: 18px;
  padding: 1.55rem 1.75rem 1.35rem 1.75rem;
  margin-bottom: 1.25rem;
  border-bottom: 4px solid var(--saffron);
  box-shadow: 0 12px 28px rgba(36, 28, 38, 0.14);
}
.ss-header-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
}
.ss-header h1.ss-brand {
  font-family: "Young Serif", Georgia, "Times New Roman", serif !important;
  color: #FFFFFF !important;
  font-size: 2.05rem !important;
  font-weight: 400 !important;
  line-height: 1.15 !important;
  margin: 0 !important;
  padding: 0 !important;
}
.ss-header h1.ss-brand .ss-amp {
  color: var(--saffron) !important;
}
.ss-tagline {
  font-family: "Figtree", sans-serif !important;
  color: #E7DCE8 !important;
  font-size: 0.98rem !important;
  margin: 0.3rem 0 0 0 !important;
  font-weight: 400 !important;
}
.ss-phone {
  display: inline-block;
  background-color: var(--saffron) !important;
  color: var(--smoke-plum) !important;
  text-decoration: none !important;
  font-family: "Figtree", sans-serif !important;
  font-weight: 700 !important;
  font-size: 0.9rem !important;
  padding: 0.5rem 1rem !important;
  border-radius: 999px !important;
  white-space: nowrap;
  box-shadow: 0 2px 8px rgba(232, 163, 23, 0.28);
}
.ss-meta {
  margin-top: 1rem;
  padding-top: 0.85rem;
  border-top: 1px solid rgba(255, 255, 255, 0.14);
  color: #DDD2DF !important;
  font-size: 0.83rem !important;
  line-height: 1.6 !important;
}
.ss-meta strong {
  color: var(--saffron) !important;
  font-weight: 600 !important;
}

/* ---------- Welcome card ---------- */
.ss-welcome {
  background-color: var(--cream);
  border: 1px solid var(--cream-border);
  border-radius: 16px;
  padding: 1.3rem 1.45rem;
  margin-bottom: 1rem;
}
.ss-welcome h3 {
  font-family: "Young Serif", Georgia, serif !important;
  color: var(--smoke-plum) !important;
  font-weight: 400 !important;
  margin: 0 0 0.35rem 0 !important;
  font-size: 1.32rem !important;
  padding: 0 !important;
}
.ss-welcome p {
  font-family: "Figtree", sans-serif !important;
  color: var(--muted) !important;
  margin: 0 !important;
  font-size: 0.95rem !important;
  line-height: 1.55 !important;
}

/* Force Figtree on all button text */
.stButton > button,
.stButton > button *,
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-secondary"] *,
button[kind="secondary"],
button[kind="secondary"] * {
  font-family: "Figtree", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

/* ---------- Main-area welcome buttons (chili) ---------- */
[data-testid="stMain"] .stButton > button,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] button[kind="secondary"] {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  font-family: "Figtree", sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  padding: 0.7rem 0.9rem !important;
  min-height: 2.95rem !important;
  width: 100% !important;
  box-shadow: 0 3px 10px rgba(158, 42, 43, 0.22) !important;
  transition: background-color 0.15s ease, transform 0.1s ease, box-shadow 0.15s ease !important;
}
[data-testid="stMain"] .stButton > button p,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] p,
[data-testid="stMain"] button[kind="secondary"] p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
  margin: 0 !important;
}
[data-testid="stMain"] .stButton > button:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stMain"] button[kind="secondary"]:hover {
  background-color: var(--chili-dark) !important;
  color: #FFFFFF !important;
  border: none !important;
  transform: translateY(-1px);
  box-shadow: 0 5px 14px rgba(158, 42, 43, 0.30) !important;
}

/* ---------- Main-area Clear chat button (compact pill) ---------- */
[data-testid="stMain"] .st-key-main_clear_chat {
  display: flex !important;
  justify-content: flex-end !important;
  margin-top: -0.45rem !important;
  margin-bottom: 0.65rem !important;
}
[data-testid="stMain"] .st-key-main_clear_chat > button,
[data-testid="stMain"] .st-key-main_clear_chat button[data-testid="stBaseButton-secondary"],
[data-testid="stMain"] .st-key-main_clear_chat button[kind="secondary"] {
  background-color: var(--cream) !important;
  color: var(--smoke-plum) !important;
  border: 1px solid var(--cream-border) !important;
  border-radius: 999px !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  min-height: 2rem !important;
  width: auto !important;
  padding: 0.3rem 0.9rem !important;
  box-shadow: none !important;
  transform: none !important;
}
[data-testid="stMain"] .st-key-main_clear_chat > button p,
[data-testid="stMain"] .st-key-main_clear_chat button[data-testid="stBaseButton-secondary"] p,
[data-testid="stMain"] .st-key-main_clear_chat button[kind="secondary"] p {
  color: var(--smoke-plum) !important;
  font-size: 0.82rem !important;
}
[data-testid="stMain"] .st-key-main_clear_chat > button:hover,
[data-testid="stMain"] .st-key-main_clear_chat button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stMain"] .st-key-main_clear_chat button[kind="secondary"]:hover {
  background-color: #F7ECEC !important;
  color: var(--chili) !important;
  border: 1px solid rgba(158, 42, 43, 0.4) !important;
  box-shadow: none !important;
  transform: none !important;
}
[data-testid="stMain"] .st-key-main_clear_chat > button:hover p,
[data-testid="stMain"] .st-key-main_clear_chat button[data-testid="stBaseButton-secondary"]:hover p,
[data-testid="stMain"] .st-key-main_clear_chat button[kind="secondary"]:hover p {
  color: var(--chili) !important;
}

/* ---------- Chat bubbles ---------- */
[data-testid="stChatMessage"] {
  border-radius: 16px !important;
  padding: 1rem 1.2rem !important;
  margin-bottom: 0.9rem !important;
  gap: 0.85rem !important;
  box-shadow: 0 2px 8px rgba(36, 28, 38, 0.05);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background-color: var(--smoke-plum) !important;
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
  background-color: var(--cream) !important;
  border: 1px solid var(--cream-border) !important;
  margin-right: 6% !important;
  border-bottom-left-radius: 5px !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) li {
  color: var(--ink) !important;
  line-height: 1.58 !important;
}
[data-testid="stChatMessageAvatarUser"] {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
}
[data-testid="stChatMessageAvatarAssistant"] {
  background-color: var(--saffron) !important;
  color: var(--smoke-plum) !important;
}

/* ---------- Chat input bar: crisp white, dark legible text ---------- */
[data-testid="stBottom"] {
  background: linear-gradient(180deg, rgba(255,255,255,0) 0%, #FFFFFF 32%) !important;
  padding-bottom: 1.1rem !important;
}
[data-testid="stChatInput"] {
  background-color: #FFFFFF !important;
  border: 1.5px solid #D8CFC2 !important;
  border-radius: 14px !important;
  overflow: hidden !important;
  box-shadow: 0 4px 18px rgba(36, 28, 38, 0.08) !important;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--saffron) !important;
  box-shadow: 0 0 0 3px rgba(232, 163, 23, 0.22), 0 4px 18px rgba(36, 28, 38, 0.08) !important;
}
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background-color: #FFFFFF !important;
  border: none !important;
  border-radius: 0 !important;
  box-shadow: none !important;
}
[data-testid="stChatInput"] textarea {
  font-family: "Figtree", sans-serif !important;
  font-size: 0.96rem !important;
  color: #1F1A21 !important;
  caret-color: var(--chili) !important;
  background-color: #FFFFFF !important;
  -webkit-text-fill-color: #1F1A21 !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color: #7B7180 !important;
  -webkit-text-fill-color: #7B7180 !important;
  opacity: 1 !important;
}
[data-testid="stChatInputSubmitButton"],
[data-testid="stChatInput"] button[kind="primaryFormSubmit"],
[data-testid="stChatInput"] button {
  background-color: var(--chili) !important;
  color: #FFFFFF !important;
  border-radius: 10px !important;
  border: none !important;
}
[data-testid="stChatInputSubmitButton"]:hover,
[data-testid="stChatInput"] button:hover {
  background-color: var(--chili-dark) !important;
}
[data-testid="stChatInputSubmitButton"] svg,
[data-testid="stChatInput"] button svg {
  fill: #FFFFFF !important;
  color: #FFFFFF !important;
}

/* ---------- Phone responsive ---------- */
@media (max-width: 640px) {
  .block-container {
    padding-top: 0.9rem !important;
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
  }
  .ss-header {
    padding: 1.15rem 1.2rem;
    border-radius: 14px;
  }
  .ss-header h1.ss-brand {
    font-size: 1.6rem !important;
  }
  .ss-tagline {
    font-size: 0.9rem !important;
  }
  .ss-phone {
    font-size: 0.84rem !important;
    padding: 0.42rem 0.82rem !important;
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
              <h1 class="ss-brand">Saffron <span class="ss-amp">&amp;</span> Smoke</h1>
              <p class="ss-tagline">Pakistani-Indian kitchen in Austin</p>
            </div>
            <a class="ss-phone" href="tel:+15125550148">+1 (512) 555-0148</a>
          </div>
          <div class="ss-meta">
            <strong>Address:</strong> 1801 South Congress Avenue, Austin, TX 78704<br>
            <strong>Hours:</strong> Mon–Wed 11:30 AM–9:00 PM · Thu 11:30 AM–9:30 PM<br>
            <span style="display:inline-block;padding-left:3.1rem;">Fri 11:30 AM–10:30 PM · Sat 12:00 PM–10:30 PM</span><br>
            <span style="display:inline-block;padding-left:3.1rem;">Sun 12:00 PM–8:30 PM</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clear_chat(memory, sid):
    """Clear stored messages and per-turn debug info for the current session."""
    memory.clear(sid)
    debug_map = st.session_state.get("debug_by_msg", {})
    for key in [k for k in debug_map if k[0] == sid]:
        del debug_map[key]
    st.rerun()


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_header()

    memory = get_memory()
    sid = st.query_params.get("sid")
    if not sid:
        sid = uuid4().hex
        st.query_params["sid"] = sid

    if st.button("Clear chat", key="main_clear_chat"):
        clear_chat(memory, sid)

    clicked_question = None
    with st.sidebar:
        st.subheader("Saffron & Smoke")
        if st.button("Clear chat", key="sidebar_clear_chat", use_container_width=True):
            clear_chat(memory, sid)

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
              <h3>How can we help?</h3>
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
