import sys
import html

sys.path.append(".")
import streamlit as st
from src.safety import is_emergency, DISCLAIMER


@st.cache_resource(show_spinner="Loading the assistant. This only happens once...")
def get_answer_fn():
    # Heavy imports (embedding model, ChromaDB) load here, not at page start,
    # so the interface opens instantly.
    from src.rag_chain import answer_stream
    return answer_stream

st.set_page_config(
    page_title="AI Healthcare Assistant",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

EXAMPLES = [
    "What are the symptoms of diabetes?",
    "How can high blood pressure be prevented?",
    "What are common triggers of asthma?",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap');

:root {
  --paper: #F4F7F5;
  --card: #FFFFFF;
  --ink: #14262B;
  --muted: #5B6E72;
  --green: #1D6B5F;
  --green-dark: #14524A;
  --sage: #DCEBE6;
  --line: #D5E0DC;
  --red: #B3261E;
  --red-tint: #FCEBEA;
  --amber: #FFF3D6;
  --amber-ink: #6B4A00;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea {
  font-family: 'Figtree', system-ui, sans-serif;
  color: var(--ink);
}
.stApp { background: var(--paper); }

/* Remove default Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 2.2rem; padding-bottom: 6rem; }

/* Header */
.hero h1 {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600;
  font-size: 2.5rem;
  line-height: 1.1;
  letter-spacing: -0.01em;
  margin: 0 0 .5rem 0;
  color: var(--ink);
}
.hero p {
  font-size: 1.05rem;
  line-height: 1.55;
  color: var(--muted);
  max-width: 34rem;
  margin: 0 0 1.1rem 0;
}
.note {
  background: var(--amber);
  color: var(--amber-ink);
  border-radius: 10px;
  padding: .65rem .9rem;
  font-size: .9rem;
  line-height: 1.45;
  margin-bottom: 1.6rem;
}

/* Empty state */
.try-title {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.25rem;
  font-weight: 500;
  margin: .4rem 0 .6rem 0;
}

/* Buttons (example questions, clear chat) */
.stButton > button {
  background: var(--card);
  color: var(--green-dark);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: .5rem 1rem;
  font-weight: 500;
  text-align: left;
  transition: background .15s, border-color .15s;
}
.stButton > button:hover {
  background: var(--sage);
  border-color: var(--green);
  color: var(--green-dark);
}
.stButton > button:focus-visible {
  outline: 3px solid var(--green);
  outline-offset: 2px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  margin-bottom: .9rem;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1.12rem;
  line-height: 1.65;
}

/* Source chips: styled like footnotes on a medical leaflet */
.sources { margin-top: .8rem; padding-top: .7rem; border-top: 1px solid var(--line); }
.sources-label { font-size: .82rem; color: var(--muted); margin-bottom: .4rem; }
.chip {
  display: inline-block;
  background: var(--sage);
  color: var(--green-dark);
  border-left: 3px solid var(--green);
  border-radius: 4px 8px 8px 4px;
  padding: .25rem .6rem;
  margin: 0 .4rem .4rem 0;
  font-size: .85rem;
  font-weight: 500;
}

.general-note {
  display: inline-block;
  background: var(--amber);
  color: var(--amber-ink);
  border-radius: 8px;
  padding: .3rem .65rem;
  margin-top: .8rem;
  font-size: .85rem;
  font-weight: 500;
}

/* Emergency card */
.emergency {
  background: var(--red-tint);
  border: 1px solid var(--red);
  border-left: 6px solid var(--red);
  border-radius: 12px;
  padding: .9rem 1.1rem;
  color: #5E120E;
}
.emergency strong { font-size: 1.05rem; color: var(--red); }
.emergency p { margin: .35rem 0 0 0; font-size: 1rem; line-height: 1.5; }

/* Inline code: light, matches the palette */
.stMarkdown code {
  background: var(--sage);
  color: var(--green-dark);
  border-radius: 4px;
  padding: .1em .35em;
  font-size: .85em;
}
.stMarkdown pre { background: #EAF0EE; border-radius: 10px; }
.stMarkdown pre code { background: transparent; color: var(--ink); padding: 0; }

/* Bottom bar and chat input: force light, even if the system is in dark mode */
[data-testid="stBottom"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] { background: var(--paper) !important; }
[data-testid="stChatInput"] { border-radius: 14px; }
[data-testid="stChatInput"] > div {
  background: var(--card) !important;
  border: 1px solid var(--line);
  border-radius: 14px;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {
  background: var(--card) !important;
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink);
}
[data-testid="stChatInput"] textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInput"] textarea { font-family: 'Figtree', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] { background: #E9F0ED; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h3 {
  font-family: 'Newsreader', Georgia, serif;
  font-weight: 600;
  font-size: 1.3rem;
}
.side-step { font-size: .95rem; line-height: 1.5; margin-bottom: .7rem; }
.side-step b { color: var(--green-dark); }

@media (max-width: 640px) {
  .hero h1 { font-size: 2rem; }
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


# ---------- helpers ----------
def sources_html(sources):
    chips = []
    for s in sources:
        label = html.escape(s["file"])
        if s.get("page"):
            label += f", page {s['page']}"
        chips.append(f'<span class="chip">{label}</span>')
    return (
        '<div class="sources"><div class="sources-label">Sources</div>'
        + "".join(chips)
        + "</div>"
    )


EMERGENCY_HTML = """
<div class="emergency">
  <strong>This may be an emergency.</strong>
  <p>Call your local emergency number now. In India, dial 112 (or 108 for an ambulance).
  Don't wait for an answer from this app.</p>
</div>
"""


def render_message(msg):
    with st.chat_message(msg["role"], avatar="🙋" if msg["role"] == "user" else "🩺"):
        if msg.get("emergency"):
            st.markdown(EMERGENCY_HTML, unsafe_allow_html=True)
        else:
            st.markdown(msg["text"])
            if msg.get("general"):
                st.markdown(
                    '<span class="general-note">General knowledge, not from the documents</span>',
                    unsafe_allow_html=True,
                )
            if msg.get("sources"):
                st.markdown(sources_html(msg["sources"]), unsafe_allow_html=True)


# ---------- state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        '<div class="side-step"><b>You ask.</b> Your question is checked for emergency words first.</div>'
        '<div class="side-step"><b>It searches.</b> The assistant looks through WHO, CDC and MedlinePlus documents.</div>'
        '<div class="side-step"><b>It answers.</b> Replies come only from those documents, with the source and page shown.</div>',
        unsafe_allow_html=True,
    )
    use_general = st.toggle(
        "Use general knowledge if the documents don't cover it",
        value=True,
        help="Answers from documents always show their sources. General answers are labeled.",
    )
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending = None
        st.rerun()
    st.caption("No personal health data is stored.")

# ---------- header ----------
st.markdown(
    f"""
<div class="hero">
  <h1>AI Healthcare Assistant</h1>
  <p>Ask a health question and get an answer taken from trusted public documents, with the source shown.</p>
</div>
<div class="note">{html.escape(DISCLAIMER)}</div>
""",
    unsafe_allow_html=True,
)

# ---------- empty state ----------
if not st.session_state.messages:
    st.markdown('<div class="try-title">Try asking</div>', unsafe_allow_html=True)
    for i, example in enumerate(EXAMPLES):
        if st.button(example, key=f"ex{i}"):
            st.session_state.pending = example
            st.rerun()

# ---------- history ----------
for m in st.session_state.messages:
    render_message(m)

# ---------- input ----------
prompt = st.chat_input("Ask a health question")
if st.session_state.pending:
    prompt = st.session_state.pending
    st.session_state.pending = None

if prompt:
    user_msg = {"role": "user", "text": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    if is_emergency(prompt):
        reply = {"role": "assistant", "emergency": True}
        render_message(reply)
    else:
        with st.chat_message("assistant", avatar="🩺"):
            try:
                with st.spinner("Searching the documents..."):
                    stream, sources, info = get_answer_fn()(prompt, allow_general=use_general)
                text = st.write_stream(stream)  # words appear as they are written
                general = info.get("general", False)
                if not use_general and text.strip().lower().replace("\u2019", "'").startswith(
                    "i don't have enough information"
                ):
                    sources = []  # nothing useful to cite
                if general:
                    sources = []
                    st.markdown(
                        '<span class="general-note">General knowledge, not from the documents</span>',
                        unsafe_allow_html=True,
                    )
                if sources:
                    st.markdown(sources_html(sources), unsafe_allow_html=True)
                reply = {"role": "assistant", "text": text, "sources": sources, "general": general}
            except Exception as e:
                text = (
                    "Couldn't get an answer. Check that you've run `python src/ingest.py` after adding PDFs to `data/`, "
                    "and that either `GEMINI_API_KEY`, `ANTHROPIC_API_KEY` is set in `.env` or Ollama is running "
                    "(`ollama pull llama3.2`).\n\n"
                    f"Details:\n```\n{type(e).__name__}: {e}\n```"
                )
                st.markdown(text)
                reply = {"role": "assistant", "text": text, "sources": []}

    st.session_state.messages.append(reply)
# import sys
# from pathlib import Path

# import streamlit as st

# ROOT = Path(__file__).resolve().parent.parent
# if str(ROOT) not in sys.path:
#     sys.path.insert(0, str(ROOT))

# st.set_page_config(page_title="Health Assistant", page_icon="🩺")


# @st.cache_resource(show_spinner=False)
# def load_answer():
#     from src.rag_chain import answer
#     return answer


# EMERGENCY_NUMBER = "112"
# KEYWORDS = ["chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
#             "shortness of breath", "severe bleeding", "unconscious", "fainted",
#             "stroke", "seizure", "overdose", "suicidal", "heart attack"]
# SUGGESTIONS = ["I have a headache for 2 days", "What helps with a sore throat?",
#                "When should I see a doctor for fever?", "How much water should I drink daily?"]

# CSS = """
# <style>
# @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Figtree:wght@400;500;600&display=swap');

# .stApp { background: radial-gradient(1200px 500px at 50% -10%, #17323a 0%, #0b161a 60%); color:#e8f1ef;
#          font-family:'Figtree',sans-serif; }
# html, body, [class*="css"] { font-family:'Figtree',sans-serif; }
# #MainMenu, footer, header { visibility:hidden; height:0; }
# .block-container { max-width:740px; padding-top:4rem; padding-bottom:7rem; }

# .badge { display:inline-flex; align-items:center; gap:.5rem; padding:.3rem .8rem;
#          border:1px solid #2b4a52; border-radius:999px; color:#9fc4bf; font-size:.85rem; margin-bottom:1.2rem; }
# .badge i { width:8px; height:8px; border-radius:50%; background:#6fd6b4; display:inline-block; }
# .title { font-family:'Fraunces',serif; font-weight:600; font-size:3.2rem; line-height:1.05;
#          letter-spacing:-.02em; margin:0 0 1rem; color:#f3f8f6; }
# .sub { color:#9fb8b5; font-size:1.12rem; line-height:1.6; max-width:48ch; margin:0 0 2rem; }
# .note { color:#7f9b99; font-size:.9rem; padding-top:1rem; border-top:1px solid #1f3a41; margin-bottom:2.2rem; }

# .emergency { background:linear-gradient(180deg,#3d2021,#321a1b); border:1px solid #a3463f;
#              border-radius:16px; padding:1.3rem 1.5rem; margin:.5rem 0 1rem; }
# .emergency h4 { margin:0 0 .35rem; color:#ff8a80; font-size:1.15rem; font-weight:600; }
# .emergency p { margin:0 0 1rem; color:#f3cfcb; line-height:1.55; }
# .emergency a { display:inline-block; background:#ff8a80; color:#2b0e0c !important; font-weight:600;
#                text-decoration:none; padding:.65rem 1.4rem; border-radius:999px; }
# .emergency a:focus-visible { outline:3px solid #fff; outline-offset:3px; }

# div.stButton > button { background:rgba(20,39,44,.7); color:#dbe9e6; border:1px solid #27444b;
#                         border-radius:14px; padding:.85rem 1rem; text-align:left; line-height:1.4;
#                         transition:border-color .15s, background .15s; }
# div.stButton > button:hover { border-color:#6fd6b4; background:#1a343a; color:#fff; }
# div.stButton > button:focus-visible { outline:2px solid #6fd6b4; outline-offset:2px; }

# [data-testid="stChatMessage"] { background:rgba(20,39,44,.55); border:1px solid #1f3a41;
#                                 border-radius:18px; padding:1rem 1.2rem; margin-bottom:.9rem; }
# [data-testid="stChatMessage"] p { line-height:1.7; font-size:1.02rem; }
# [data-testid="stChatInput"] { background:#12262b; border:1px solid #2b4a52; border-radius:18px; }
# [data-testid="stChatInput"]:focus-within { border-color:#6fd6b4; }

# @media (max-width:600px) { .title { font-size:2.3rem; } .block-container { padding-top:2.5rem; } }
# @media (prefers-reduced-motion:reduce) { * { transition:none !important; } }
# </style>
# """
# st.markdown(CSS, unsafe_allow_html=True)

# EMERGENCY_HTML = (
#     '<div class="emergency" role="alert"><h4>This may be an emergency</h4>'
#     "<p>Do not wait for an online answer. Call emergency services now.</p>"
#     f'<a href="tel:{EMERGENCY_NUMBER}">Call {EMERGENCY_NUMBER}</a></div>'
# )

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# st.markdown('<div class="badge"><i></i>Answers come from your health documents</div>',
#             unsafe_allow_html=True)
# st.markdown('<h1 class="title">Health Assistant</h1>', unsafe_allow_html=True)
# st.markdown('<p class="sub">Ask about symptoms, everyday habits, or when it is time to see a doctor.</p>',
#             unsafe_allow_html=True)
# st.markdown('<div class="note">General information only, not medical advice. '
#             "Please consult a doctor for diagnosis or treatment.</div>", unsafe_allow_html=True)

# clicked = None
# if not st.session_state.messages:
#     cols = st.columns(2)
#     for i, s in enumerate(SUGGESTIONS):
#         if cols[i % 2].button(s, key=f"sug_{i}", use_container_width=True):
#             clicked = s

# for m in st.session_state.messages:
#     with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🩺"):
#         if m.get("emergency"):
#             st.markdown(EMERGENCY_HTML, unsafe_allow_html=True)
#         st.markdown(m["content"])

# prompt = st.chat_input("Describe what you are feeling or ask a question") or clicked

# if prompt:
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     with st.chat_message("user", avatar="🧑"):
#         st.markdown(prompt)

#     emergency = any(k in prompt.lower() for k in KEYWORDS)
#     with st.chat_message("assistant", avatar="🩺"):
#         if emergency:
#             st.markdown(EMERGENCY_HTML, unsafe_allow_html=True)
#             reply = "While you wait for help, stay calm, sit down, and tell someone nearby."
#         else:
#             with st.spinner("Looking through the health documents..."):
#                 try:
#                     answer = load_answer()
#                     reply = answer(prompt)
#                 except Exception as e:
#                     reply = f"I could not get an answer.\n\n`{type(e).__name__}: {e}`"
#         st.markdown(reply)

#     st.session_state.messages.append({"role": "assistant", "content": reply, "emergency": emergency})

# if st.session_state.messages:
#     if st.button("Start a new chat"):
#         st.session_state.messages = []
#         st.rerun()