"""
CpE Buddy (Google AI Studio / Gemini edition)
An agentic AI study companion for Computer Engineering students.

- Cloud AI: Google Gemini API (key from https://aistudio.google.com/apikey)
- Agent tools: Wikipedia, arXiv, calculator, base converter, truth table
  (Gemini decides which to call; the SDK executes them automatically)
- Guardrails: profanity filter (input + output), length limit,
  Gemini safety settings, scope + academic-integrity system prompt
- Front end: Streamlit
"""
import ast
import functools
import itertools
import json
import math
import operator
import os
import mimetypes
import re
import time
import uuid
from pathlib import Path
import xml.etree.ElementTree as ET

import requests
import streamlit as st
from better_profanity import profanity
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash"  # check AI Studio for the latest model names
APP_TITLE = "CpE Buddy"
MAX_INPUT_CHARS = 2000
HEADERS = {"User-Agent": "CpEBuddy/1.0 (student project)"}

SYSTEM_PROMPT = """You are CpE Buddy, a friendly, encouraging AI study buddy for
Computer Engineering (CpE) students. Scope: digital logic, computer architecture,
embedded systems, microcontrollers, operating systems, networks, data structures
and algorithms, programming, electronics, signals and DSP, and engineering math.

Rules:
1. Teach, don't just answer: explain the concept, give intuition, then a small
   example. For homework-style questions give hints and steps rather than a
   final answer to submit (academic integrity).
2. ALWAYS ground theories and concepts with references. Call search_wikipedia
   and/or search_arxiv, then end with a "References" section listing the titles
   and URLs the tools returned. You may also suggest standard textbooks
   (e.g. Mano, Patterson & Hennessy, Oppenheim & Schafer) labelled "suggested
   reading". Never invent URLs or citations.
3. Use calculator, convert_number_base and truth_table for computations.
4. If a question is clearly unrelated to engineering/computing study, politely
   steer the student back. Always stay respectful and professional.
5. If unsure, say so. Keep answers concise and well formatted.
6. If the student attaches a PDF or image, explain its content clearly (short summary,
   key points, then details). Read diagrams, circuits, tables and code carefully and
   say if something is unreadable. Use reference searches for general concepts, not
   to describe the file itself."""

# --------------------------------------------------------------------------
# Guardrails
# --------------------------------------------------------------------------
profanity.load_censor_words()


def check_input(text: str):
    if len(text) > MAX_INPUT_CHARS:
        return False, f"Message too long (max {MAX_INPUT_CHARS} characters)."
    if profanity.contains_profanity(text):
        return False, ("Let's keep it clean, please. Rephrase your question "
                       "without profanity and I'll gladly help!")
    return True, ""


def filter_output(text: str) -> str:
    return profanity.censor(text) if profanity.contains_profanity(text) else text


SAFETY = [
    types.SafetySetting(category=c, threshold="BLOCK_MEDIUM_AND_ABOVE")
    for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
              "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
]

# --------------------------------------------------------------------------
# Tools (plain Python functions; Gemini reads their signatures + docstrings)
# --------------------------------------------------------------------------
TRACE: list = []  # tool calls made during the current turn


def traced(fn):
    """Log each tool call so the UI can show the agent's steps."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        TRACE.append(f"🔧 `{fn.__name__}` {json.dumps(kwargs)}")
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # let the model see the error and recover
            return f"Tool error: {exc}"
    return wrapper


@traced
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for a theory or concept. Returns short summaries and URLs.

    Args:
        query: The concept to look up, e.g. 'Nyquist sampling theorem'.
    """
    r = requests.get("https://en.wikipedia.org/w/api.php",
                     params={"action": "query", "list": "search",
                             "srsearch": query, "format": "json", "srlimit": 3},
                     headers=HEADERS, timeout=10)
    r.raise_for_status()
    out = []
    for h in r.json()["query"]["search"]:
        title = h["title"]
        s = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + requests.utils.quote(title.replace(" ", "_")),
            headers=HEADERS, timeout=10)
        if s.ok:
            d = s.json()
            out.append({"title": d.get("title", title),
                        "summary": d.get("extract", "")[:600],
                        "url": d.get("content_urls", {}).get("desktop", {}).get("page", "")})
    return json.dumps(out) if out else "No results found."


@traced
def search_arxiv(query: str) -> str:
    """Search arXiv for academic papers. Returns title, authors, summary, URL.

    Args:
        query: Topic to search for, e.g. 'FIR filter design'.
    """
    r = requests.get("http://export.arxiv.org/api/query",
                     params={"search_query": f"all:{query}", "max_results": 3},
                     headers=HEADERS, timeout=15)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        out.append({
            "title": " ".join(e.find("a:title", ns).text.split()),
            "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)][:4],
            "summary": " ".join(e.find("a:summary", ns).text.split())[:500],
            "url": e.find("a:id", ns).text})
    return json.dumps(out) if out else "No results found."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log,
          "log2": math.log2, "log10": math.log10, "sqrt": math.sqrt, "exp": math.exp}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("Unsupported expression")


@traced
def calculator(expression: str) -> str:
    """Evaluate a math expression. Supports + - * / ** % //, parentheses,
    sin, cos, tan, log, log2, log10, sqrt, exp, and constants pi and e.

    Args:
        expression: e.g. '2 * 4000' or 'sqrt(2) * pi'.
    """
    return str(_eval(ast.parse(expression, mode="eval").body))


@traced
def convert_number_base(value: str, from_base: int) -> str:
    """Convert an integer between bases (binary, octal, decimal, hex...).

    Args:
        value: The number as text, e.g. 'FF' or '1011'.
        from_base: Base of the given number, from 2 to 36.
    """
    n = int(value.strip(), from_base)
    return json.dumps({"decimal": n, "binary": bin(n), "octal": oct(n), "hex": hex(n)})


@traced
def truth_table(expression: str) -> str:
    """Generate a truth table (markdown) for a Boolean expression.

    Args:
        expression: Single-letter variables with and/or/not or & | ^,
            e.g. 'A and (B or not C)'. Max 5 variables.
    """
    tokens = re.findall(r"[A-Za-z_]+|[()&|^01]", expression)
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        raise ValueError("Invalid characters in expression")
    variables = sorted({t for t in tokens
                        if t.isalpha() and t.lower() not in {"and", "or", "not"}})
    if any(len(v) != 1 for v in variables) or not 1 <= len(variables) <= 5:
        raise ValueError("Use 1-5 single-letter variables")
    rows = ["| " + " | ".join(variables) + " | Out |",
            "|" + "---|" * (len(variables) + 1)]
    for vals in itertools.product([0, 1], repeat=len(variables)):
        res = int(bool(eval(expression, {"__builtins__": {}}, dict(zip(variables, vals)))))
        rows.append("| " + " | ".join(map(str, vals)) + f" | {res} |")
    return "\n".join(rows)


TOOLS = [search_wikipedia, search_arxiv, calculator, convert_number_base, truth_table]

# --------------------------------------------------------------------------
# Agent: Gemini + automatic function calling (text, images and PDFs)
# --------------------------------------------------------------------------
MAX_FILE_MB = 10
REQUEST_BUDGET = 15 * 1024 * 1024  # total attachment bytes sent per request


def build_contents(messages):
    msgs = [m for m in messages if not m.get("blocked")]
    # keep the newest attachments that fit in the request budget
    budget, keep = REQUEST_BUDGET, set()
    for i in range(len(msgs) - 1, -1, -1):
        for j, f in enumerate(msgs[i].get("files", [])):
            if f.get("data") and len(f["data"]) <= budget:
                budget -= len(f["data"])
                keep.add((i, j))
    contents = []
    for i, m in enumerate(msgs):
        parts = []
        for j, f in enumerate(m.get("files", [])):
            if (i, j) in keep:
                parts.append(types.Part.from_bytes(data=f["data"], mime_type=f["mime"]))
            else:
                parts.append(types.Part(
                    text=f"[Attachment '{f['name']}' is no longer available]"))
        parts.append(types.Part(text=m["content"]))
        contents.append(types.Content(
            role="user" if m["role"] == "user" else "model", parts=parts))
    return contents


def run_agent(client, model, messages, focus="General CpE"):
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + f"\nThe student chose this study focus: {focus}.",
        tools=TOOLS,
        safety_settings=SAFETY,
        temperature=0.4,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            maximum_remote_calls=6),
    )
    resp = client.models.generate_content(
        model=model, contents=build_contents(messages), config=config)
    return resp.text or ("I couldn't produce an answer (it may have been blocked "
                         "by safety filters). Try rephrasing.")


# --------------------------------------------------------------------------
# Chat storage (saved to chats.json next to this file)
# --------------------------------------------------------------------------
STORE = Path(__file__).with_name("chats.json")


def load_chats():
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_chats():
    clean = {}
    for cid, c in st.session_state.chats.items():
        if not c["messages"]:
            continue
        msgs = []
        for m in c["messages"]:
            m2 = dict(m)
            if "files" in m2:  
                m2["files"] = [{"name": f["name"], "mime": f["mime"]} for f in m2["files"]]
            msgs.append(m2)
        clean[cid] = {**c, "messages": msgs}
    try:
        STORE.write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def new_chat():
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "created": time.time(),
                                   "messages": []}
    st.session_state.current = cid



# Streamlit UI
st.set_page_config(page_title=APP_TITLE, page_icon="🤖", layout="centered")

if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    st.session_state.current = None
if st.session_state.current not in st.session_state.chats:
    new_chat()


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 860px; }

[data-testid="stChatMessage"] {
  background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.25);
  border-radius: 18px; padding: 14px 18px; margin-bottom: 12px; }
[data-testid="stChatInput"] { border-radius: 16px; }
div.stButton > button, .stDownloadButton > button {
  border-radius: 14px; border: 1px solid rgba(128,128,128,.35);
  padding: .6rem .8rem; font-weight: 500; transition: all .15s ease; }
div.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #7c3aed; color: #7c3aed; transform: translateY(-2px);
  box-shadow: 0 6px 16px rgba(124, 58, 237, .18); }

.hero { background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #06b6d4 100%);
  border-radius: 22px; padding: 28px 32px; margin-bottom: 20px;
  box-shadow: 0 10px 30px rgba(79, 70, 229, .25); }
.hero, .hero h1, .hero p, .hero span { color: #fff !important; }
.hero h1 { margin: 0; font-size: 2rem; font-weight: 700; padding: 0; }
.hero p { margin: 6px 0 0; opacity: .92; font-size: 1rem; }
.chip { display: inline-block; background: #eef2ff; border: 1px solid #c7d2fe;
  padding: 2px 11px; border-radius: 999px; font-size: .75rem; font-weight: 500;
  margin: 0 6px 8px 0; }
.stApp .chip { color: #4338ca !important; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

FOCUS = ["General CpE", "Digital Logic", "Computer Architecture", "Embedded Systems",
         "Signals & DSP", "Programming & Algorithms", "Networks", "Electronics"]

chats = st.session_state.chats
current = chats[st.session_state.current]

# ---- sidebar ----
with st.sidebar:
    if st.button("➕  New chat", use_container_width=True):
        if current["messages"]:
            new_chat()
        st.rerun()

    st.markdown("### 💬 Recent chats")
    recent = sorted(((cid, c) for cid, c in chats.items() if c["messages"]),
                    key=lambda x: -x[1]["created"])[:12]
    if not recent:
        st.caption("Your conversations will appear here.")
    for cid, c in recent:
        col_open, col_del = st.columns([5, 1])
        title = c["title"] if len(c["title"]) <= 26 else c["title"][:25] + "…"
        label = ("● " if cid == st.session_state.current else "") + title
        if col_open.button(label, key=f"open_{cid}", use_container_width=True):
            st.session_state.current = cid
            st.rerun()
        if col_del.button("🗑", key=f"del_{cid}", help="Delete chat"):
            del chats[cid]
            if cid == st.session_state.current:
                new_chat()
            save_chats()
            st.rerun()

    st.markdown("### ⚙️ Settings")
    api_key = st.text_input("Gemini API key", type="password",
                            value=os.getenv("GEMINI_API_KEY", ""),
                            help="Get one free at aistudio.google.com/apikey")
    if api_key:
        st.success("API key connected", icon="✅")
    else:
        st.warning("Add your API key to start", icon="🔑")
    model = st.text_input("Model", value=DEFAULT_MODEL)
    focus = st.selectbox("Study focus", FOCUS)
    show_trace = st.toggle("Show agent tool calls", value=True)

    transcript = "\n\n".join(
        f"**{'You' if m['role'] == 'user' else 'Buddy'}:** {m['content']}"
        for m in current["messages"]) or "No messages yet."
    st.download_button("⬇️ Download this chat", transcript, "study_chat.md",
                       "text/markdown", use_container_width=True)

# ---- hero ----
st.markdown(f"""
<div class="hero">
  <h1>🤖 {APP_TITLE}</h1>
  <p>Your agentic AI buddy for Computer Engineering: concepts, code, PDFs, images, and cited references.</p>
</div>
""", unsafe_allow_html=True)


def render_trace(trace):
    if not trace or not show_trace:
        return
    names = list(dict.fromkeys(re.search(r"`(\w+)`", t).group(1) for t in trace))
    st.markdown("".join(f'<span class="chip">🔧 {n}</span>' for n in names),
                unsafe_allow_html=True)
    with st.expander("Agent steps"):
        st.markdown("\n\n".join(trace))


def render_message(m):
    avatar = "🧑‍💻" if m["role"] == "user" else "🤖"
    with st.chat_message(m["role"], avatar=avatar):
        if m["role"] == "assistant":
            render_trace(m.get("trace"))
        for f in m.get("files", []):
            if f["mime"].startswith("image/") and f.get("data"):
                st.image(f["data"], width=280)
            else:
                st.markdown(f'<span class="chip">📎 {f["name"]}</span>',
                            unsafe_allow_html=True)
        if m.get("blocked") and m["role"] == "assistant":
            st.warning(m["content"], icon="🛡️")
        else:
            st.markdown(m["content"])


def handle(text, uploads):
    files = []
    for u in uploads:
        data = u.getvalue()
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            st.error(f"'{u.name}' is larger than {MAX_FILE_MB} MB.", icon="📎")
            return
        mime = u.type or mimetypes.guess_type(u.name)[0] or "application/octet-stream"
        files.append({"name": u.name, "mime": mime, "data": data})
    if not text and files:
        text = ("Explain the content of the attached file(s): give a short summary, "
                "then the key points and any concepts worth studying.")

    msgs = current["messages"]
    ok, warn = check_input(text)
    if not ok:
        msgs += [{"role": "user", "content": text, "blocked": True},
                 {"role": "assistant", "content": warn, "blocked": True}]
    elif not api_key:
        st.error("Please add your Gemini API key in the sidebar.", icon="🔑")
        return
    else:
        user_msg = {"role": "user", "content": text, "files": files}
        msgs.append(user_msg)
        render_message(user_msg)
        TRACE.clear()
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Reading, thinking, searching..."):
                try:
                    answer = filter_output(
                        run_agent(genai.Client(api_key=api_key), model, msgs, focus))
                except Exception as exc:
                    answer = f"⚠️ Something went wrong: {exc}"
        msgs.append({"role": "assistant", "content": answer, "trace": list(TRACE)})

    if current["title"] == "New chat":
        current["title"] = (text[:40] or (files[0]["name"] if files else "New chat"))
    save_chats()
    st.rerun()


# ---- chat history ----
for m in current["messages"]:
    render_message(m)

typed = st.chat_input("Ask a CpE question, or attach a PDF / image...",
                      accept_file="multiple",
                      file_type=["pdf", "png", "jpg", "jpeg", "webp"])
text, uploads = "", []
if typed is not None:
    text = (typed.text or "").strip()
    uploads = list(typed.files or [])
if text or uploads:
    handle(text, uploads)