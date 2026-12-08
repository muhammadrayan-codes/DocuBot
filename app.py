import re
import time
from uuid import uuid4
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
st.set_page_config(page_title="Saffron & Smoke Assistant")

from bot import MEMORY_EXCHANGES, prepare_turn, reply_note, stream_llm
from memory import ChatMemory

EXAMPLE_QUESTIONS = (
    "What time do you open on weekends?",
    "Which dishes are vegan?",
    "Do you deliver?",
)


STREAM_PIECE_RE = re.compile(r"\S+\s*|\s+")
STREAM_WORD_DELAY = 0.015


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


def main():
    st.title("Saffron & Smoke Assistant")
    st.caption("Demo: answers only from the restaurant's knowledge base. Chats are deleted after 24 hours.")

    memory = get_memory()
    sid = st.query_params.get("sid")
    if not sid:
        sid = uuid4().hex
        st.query_params["sid"] = sid

    clicked_question = None
    with st.sidebar:
        if st.button("Clear chat", use_container_width=True):
            memory.clear(sid)
            debug_map = st.session_state.get("debug_by_msg", {})
            for key in [k for k in debug_map if k[0] == sid]:
                del debug_map[key]
            st.rerun()

        st.subheader("Example questions")
        for idx, q in enumerate(EXAMPLE_QUESTIONS):
            if st.button(q, key=f"example_{idx}", use_container_width=True):
                clicked_question = q

        show_debug = st.checkbox("Show debug info")

    debug_by_msg = st.session_state.setdefault("debug_by_msg", {})
    saved_messages = memory.get_all(sid)
    for idx, msg in enumerate(saved_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    with st.expander("Sources used"):
                        for heading in msg["sources"]:
                            st.markdown(f"- `{heading}`")
                if show_debug and (sid, idx) in debug_by_msg:
                    render_debug(debug_by_msg[(sid, idx)])

    prompt = st.chat_input("Ask a question about Saffron & Smoke...") or clicked_question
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
            if headings:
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
            if show_debug:
                render_debug(debug_entry)
        except Exception:
            st.error("The assistant is busy, please try again in a minute")


if __name__ == "__main__":
    main()
