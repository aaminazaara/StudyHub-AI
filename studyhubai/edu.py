from __future__ import annotations

"""
StudyHub AI— Generative AI Educational Chatbot
"""

import os
import io
import csv
import json 
import re
import time
import random
import tempfile
from datetime import datetime, timedelta, date
from functools import lru_cache
from pathlib import Path
from typing import Iterator, List, Dict
from streamlit_autorefresh import st_autorefresh
import uuid
from datetime import datetime

import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure Gemini if key is present
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
    
    
    
# ════════════════════════════════════════════════════════════════════
# RAG — Retrieval-Augmented Generation for PDF chunks
# ════════════════════════════════════════════════════════════════════
import math

def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def _tfidf_scores(query: str, chunks: List[str]) -> List[float]:
    """Score each chunk against the query using TF-IDF cosine similarity."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        corpus = [query] + chunks
        vec = TfidfVectorizer(stop_words="english").fit_transform(corpus)
        scores = cosine_similarity(vec[0:1], vec[1:]).flatten()
        return scores.tolist()
    except Exception:
        # Fallback: simple keyword overlap
        q_words = set(query.lower().split())
        return [len(q_words & set(c.lower().split())) for c in chunks]

def retrieve_relevant_chunks(query: str, document_text: str,
                              top_k: int = 5, chunk_size: int = 500) -> str:
    """Return the top_k most relevant chunks from document_text for the query."""
    if not document_text.strip():
        return ""
    chunks = _chunk_text(document_text, chunk_size=chunk_size)
    if not chunks:
        return ""
    scores = _tfidf_scores(query, chunks)
    ranked = sorted(zip(scores, chunks), key=lambda x: -x[0])
    top_chunks = [chunk for _, chunk in ranked[:top_k]]
    return "\n\n---\n\n".join(top_chunks)


# ════════════════════════════════════════════════════════════════════
# 1. LLM (streaming + memory + provider handling)
# ════════════════════════════════════════════════════════════════════

MEMORY_TURNS = 12


def _trim_history(messages: List[Dict], keep: int = MEMORY_TURNS) -> List[Dict]:
    idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(idx) <= keep:
        return messages
    return messages[idx[-keep:]]


def _normalize_alternating(messages: List[Dict]) -> List[Dict]:
    """Ensure strict user/assistant alternation starting with user."""
    out: List[Dict] = []
    for m in messages:
        if m["role"] not in ("user", "assistant"):
            continue

        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"] += "\n\n" + m["content"]
        else:
            out.append({"role": m["role"], "content": m["content"]})

    while out and out[0]["role"] != "user":
        out.pop(0)

    return out


def available_providers() -> List[str]:
    out = []

    if os.getenv("GOOGLE_API_KEY"):
        out.append("gemini")

    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key and anthropic_key.strip():
        out.append("anthropic")

    if os.getenv("OPENAI_API_KEY"):
        out.append("openai")

    return out


def stream_chat(provider: str, system: str, messages: List[Dict],
                temperature: float = 0.7) -> Iterator[str]:

    msgs = _normalize_alternating(_trim_history(messages))

    if not msgs:
        yield "Ask me anything to begin!"
        return

    try:

        # ===================== GEMINI =====================
        if provider == "gemini":
            if not os.getenv("GOOGLE_API_KEY"):
                yield "⚠️ Gemini API key missing. Please add GOOGLE_API_KEY to .env"
                return

            model = genai.GenerativeModel("gemini-2.5-flash")

            chat_input = system + "\n\n"

            for m in msgs[:-1]:
                role = "User" if m["role"] == "user" else "Assistant"
                chat_input += f"{role}: {m['content']}\n"

            chat_input += f"\nUser: {msgs[-1]['content']}\nAssistant:"

            try:
                response = model.generate_content(
                    chat_input,
                    stream=True
                )

                for chunk in response:
                    if chunk.text:
                        yield chunk.text

            except Exception as e:
                yield f"⚠️ Gemini error: {e}"

        # ===================== ANTHROPIC =====================
        elif provider == "anthropic":
            from anthropic import Anthropic

            client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

            with client.messages.stream(
                model="claude-3-5-haiku-latest",
                max_tokens=1500,
                system=system,
                temperature=temperature,
                messages=msgs
            ) as stream:
                for text in stream.text_stream:
                    yield text

        # ===================== OPENAI =====================
        elif provider == "openai":
            from openai import OpenAI

            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

            full = [{"role": "system", "content": system}] + msgs

            for chunk in client.chat.completions.create(
                model="gpt-4o-mini",
                messages=full,
                temperature=temperature,
                stream=True
            ):
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        else:
            yield f"[provider '{provider}' not available – add API key]"

    except Exception as e:
        yield f"\n\n⚠️ LLM error: {e}"
# ═══════════════════════════════════════════════════════════
# 📚 FLASHCARD ENGINE (SM-2 SPACED REPETITION SYSTEM)
# ═══════════════════════════════════════════════════════════

from datetime import datetime, timedelta, timezone
from typing import List, Dict

GRADE_TO_Q = {0: 1, 1: 3, 2: 4, 3: 5}  # Again / Hard / Good / Easy


# ─────────────────────────────────────────────
# Create flashcard
# ─────────────────────────────────────────────
def new_card(q: str, a: str, deck: str = "default") -> Dict:
    now = datetime.now(timezone.utc)

    return {
        "question": q,
        "answer": a,
        "deck": deck,
        "ef": 2.5,          # ease factor
        "interval": 0,      # days
        "reps": 0,
        "due": now.isoformat(),
        "created": now.isoformat(),
        "history": []
    }


# ─────────────────────────────────────────────
# Update card after review (SM-2 algorithm)
# ─────────────────────────────────────────────
def review_card(card: Dict, grade: int) -> Dict:
    q = GRADE_TO_Q.get(grade, 1)
    now = datetime.now(timezone.utc)

    if q < 3:
        card["reps"] = 0
        card["interval"] = 1
    else:
        card["reps"] += 1

        if card["reps"] == 1:
            card["interval"] = 1
        elif card["reps"] == 2:
            card["interval"] = 6
        else:
            card["interval"] = max(1, round(card["interval"] * card["ef"]))

        # Ease factor update
        card["ef"] = max(
            1.3,
            card["ef"] + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
        )

    card["due"] = (now + timedelta(days=card["interval"])).isoformat()

    card["history"].append({
        "time": now.isoformat(),
        "grade": grade
    })

    return card


# ─────────────────────────────────────────────
# Get due cards (SAFE + TIMEZONE FIXED)
# ─────────────────────────────────────────────
def due_cards(cards: List[Dict]) -> List[Dict]:
    now = datetime.now(timezone.utc)

    due = []

    for c in cards:
        try:
            due_time = datetime.fromisoformat(c["due"])

            # Fix naive datetime
            if due_time.tzinfo is None:
                due_time = due_time.replace(tzinfo=timezone.utc)

            if due_time <= now:
                due.append(c)

        except Exception:
            continue

    return due


# ─────────────────────────────────────────────
# Optional: urgency helper (for UI badges)
# ─────────────────────────────────────────────
def days_until(d_iso: str) -> int:
    return (datetime.fromisoformat(d_iso).date() - datetime.utcnow().date()).days


def urgency_emoji(days: int) -> str:
    if days < 0:
        return "⚫"
    if days == 0:
        return "🔴"
    if days <= 3:
        return "🟠"
    if days <= 7:
        return "🟡"
    return "🟢"
# ════════════════════════════════════════════════════════════════════
# 3. NLP + Deep Learning (TF-IDF keywords + Transformer grading)
# ════════════════════════════════════════════════════════════════════
def nltk_ready():
    import nltk
    # Use 'punkt' (correct resource name) – 'punkt_tab' is not standard
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

def keywords(text: str, top_k: int = 8) -> List[str]:
    if not text.strip():
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=200)
        X = vectorizer.fit_transform([text])
        scores = X.toarray()[0]
        ranked = sorted(zip(vectorizer.get_feature_names_out(), scores), key=lambda x: -x[1])
        return [term for term, score in ranked[:top_k] if score > 0]
    except Exception:
        return []

@lru_cache(maxsize=1)
def _load_embedder():
    """Load sentence transformer model (cached)."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except ImportError:
        st.error("⚠️ sentence-transformers not installed. Run: pip install sentence-transformers")
        return None

def semantic_score(student: str, reference: str) -> float:
    """Deep-learning semantic similarity (MiniLM transformer + cosine)."""
    if not student.strip() or not reference.strip():
        return 0.0
    embedder = _load_embedder()
    if embedder is None:
        return 0.0
    from sentence_transformers import util
    embeddings = embedder.encode([student, reference], convert_to_tensor=True, normalize_embeddings=True)
    similarity = float(util.cos_sim(embeddings[0], embeddings[1]).item())
    return max(0.0, min(1.0, similarity))

# ════════════════════════════════════════════════════════════════════
# 4. Exporters (Anki .apkg + CSV)
# ════════════════════════════════════════════════════════════════════
def to_csv_bytes(cards: List[Dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["question", "answer", "deck", "ef", "interval", "due"])
    for c in cards:
        writer.writerow([c["question"], c["answer"], c.get("deck"), c.get("ef"), c.get("interval"), c.get("due")])
    return buf.getvalue().encode()

def to_apkg_bytes(cards: List[Dict], deck_name: str = "StudyHub AI") -> bytes:
    import genanki
    model = genanki.Model(
        1607392319,
        "StudyHub AI Basic",
        fields=[{"name": "Question"}, {"name": "Answer"}],
        templates=[{
            "name": "Card 1",
            "qfmt": "{{Question}}",
            "afmt": '{{FrontSide}}<hr id="answer">{{Answer}}'
        }],
        css=".card{font-family:Inter,sans-serif;color:#E6F7F1;background:#0B1228;}"
    )
    deck = genanki.Deck(random.randrange(1 << 30, 1 << 31), deck_name)
    for c in cards:
        deck.add_note(genanki.Note(model=model, fields=[c["question"], c["answer"]]))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".apkg")
    tmp.close()
    genanki.Package(deck).write_to_file(tmp.name)
    data = Path(tmp.name).read_bytes()
    os.unlink(tmp.name)
    return data

# ════════════════════════════════════════════════════════════════════
# 5. Local JSON persistence (FIXED + SAFE)
# ════════════════════════════════════════════════════════════════════

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
STATE_FILE = DATA_DIR / "state.json"


# ---------- DEFAULT STATE ----------

def _default_state() -> dict:
    return {
        "cards": [],

        "stats": {
            "messages": 0,
            "quizzes_taken": 0,
            "correct": 0,
            "pomodoros": 0,
            "xp": 0
        },

        "streak": {
            "count": 0,
            "last_active": None
        },

        "folders": {
            "General": {
                "notes": "",
                "chats": []
            }
        },

        "active_folder": "General",

        "notepad": "",

        "events": [],

        "goals": [],

        "bookmarks": [],

        # Chat persistence
        "messages": [],

        # Uploaded document persistence
        "document_text": "",
        "document_name": "",

        # Daily reset tracking
        "last_reset": None
    }

# ---------- SAFE MERGE (deep fix) ----------
def _merge_state(default: dict, loaded: dict) -> dict:
    for k, v in default.items():
        if k not in loaded:
            loaded[k] = v
        elif isinstance(v, dict):
            loaded[k] = _merge_state(v, loaded.get(k, {}))
    return loaded


# ---------- LOAD STATE (corruption safe) ----------
def load_state() -> dict:
    if not STATE_FILE.exists():
        return _default_state()

    try:
        data = json.loads(STATE_FILE.read_text())

        if not isinstance(data, dict):
            return _default_state()

        return _merge_state(_default_state(), data)

    except Exception:
        return _default_state()


# ---------- ATOMIC SAVE (prevents file corruption) ----------
def save_state(state: dict):
    tmp_file = STATE_FILE.with_suffix(".tmp")

    tmp_file.write_text(
    json.dumps(state, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

    tmp_file.replace(STATE_FILE)


# ---------- STREAK LOGIC (safe + stable) ----------
def tick_streak(state: dict) -> dict:
    today = date.today().isoformat()
    last = state["streak"].get("last_active")

    if last == today:
        return state

    if last:
        try:
            diff = (date.today() - date.fromisoformat(last)).days
            state["streak"]["count"] = (
                state["streak"]["count"] + 1 if diff == 1 else 1
            )
        except Exception:
            state["streak"]["count"] = 1
    else:
        state["streak"]["count"] = 1

    state["streak"]["last_active"] = today
    return state
# ════════════════════════════════════════════════════════════════════
# 6. Quiz Generator
# ════════════════════════════════════════════════════════════════════

from typing import List, Dict
import json
import re

def generate_quiz(provider: str, study_material: str, num_questions: int) -> List[Dict]:
    """
    Generates a multiple-choice quiz from uploaded study material.
    """

    system_prompt = (
        "You are an expert educational quiz generator. "
        "Return ONLY valid JSON without markdown."
    )

    user_prompt = f"""
Generate exactly {num_questions} multiple-choice questions from the study material below.

Return ONLY JSON in this format:

[
  {{
    "q": "Question",
    "choices": ["A", "B", "C", "D"],
    "answer_index": 0,
    "explanation": "Explanation"
  }}
]

Study Material:

{study_material[:15000]}
"""

    try:

        response = "".join(
            stream_chat(
                provider,
                system_prompt,
                [
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ]
            )
        )

        response = (
            response
            .replace("```json", "")
            .replace("```", "")
            .strip()
        )

        data = json.loads(response)

        if isinstance(data, dict):
            return data.get("questions", [])

        return data

    except Exception:

        match = re.search(r"\[.*\]", response, re.DOTALL)

        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                pass

        return []

# ════════════════════════════════════════════════════════════════════
# 7. STREAMLIT UI — Midnight Mint theme
# ════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="StudyHub AI • AI Study Companion", page_icon="🌿", layout="wide")
nltk_ready()

# Custom CSS for Midnight Mint theme
import streamlit as st

st.markdown("""
<style>
/* ---------- StudyHub AI Theme ---------- */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Inter:wght@400;500;600&display=swap');

/* Animated grainy gradient background */
.stApp {
  background:
    radial-gradient(1200px 600px at 10% 10%, #ff6fa3 0%, transparent 60%),
    radial-gradient(1000px 700px at 90% 20%, #ffa552 0%, transparent 55%),
    radial-gradient(1100px 700px at 80% 90%, #6a5cff 0%, transparent 60%),
    radial-gradient(900px 600px at 20% 85%, #3aa8ff 0%, transparent 55%),
    linear-gradient(135deg, #1a0b2e 0%, #0b1230 100%);
 background-size: 200% 200%;
  animation: auraShift 18s ease infinite;
  color: #f5f3ff;
  font-family: 'Inter', sans-serif;
}
@keyframes auraShift {
  0%,100% { background-position: 0% 0%, 100% 0%, 100% 100%, 0% 100%, 0 0; }
  50%     { background-position: 20% 30%, 70% 20%, 60% 70%, 30% 80%, 0 0; }
}

/* Grain overlay */
.stApp::before {
  content:"";
  position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 0.35 0'/></filter><rect width='100%' height='100%' filter='url(%23n)' opacity='0.5'/></svg>");
  opacity: .12; mix-blend-mode: overlay;
}

/* Headings */
h1, h2, h3, h4 {
  font-family: 'Space Grotesk', sans-serif !important;
  background: linear-gradient(90deg,#ffd5e5,#ffd29a,#a8c8ff,#cfb6ff);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  letter-spacing: -0.02em;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: rgba(20, 12, 40, 0.55) !important;
  backdrop-filter: blur(18px);
  border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #f3e9ff !important; }

/* Glass cards for blocks/expanders/metrics */
div[data-testid="stExpander"],
div[data-testid="stMetric"],
div[data-testid="stVerticalBlockBorderWrapper"],
.stChatMessage, .stAlert {
  background: rgba(255,255,255,0.06) !important;
  border: 1px solid rgba(255,255,255,0.12) !important;
  border-radius: 18px !important;
  backdrop-filter: blur(14px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.25);
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  background: linear-gradient(135deg, #ff5b8a 0%, #ff8a3d 45%, #5a7bff 100%);
  color: white; border: none; border-radius: 14px;
  padding: .6rem 1.1rem; font-weight: 600;
  box-shadow: 0 8px 24px rgba(255,90,140,0.35);
  transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
}
.stButton > button:hover {
  transform: translateY(-2px);
  filter: brightness(1.08);
  box-shadow: 0 12px 30px rgba(120,90,255,0.45);
}

/* Inputs */
.stTextInput input, .stTextArea textarea, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
  background: rgba(255,255,255,0.07) !important;
  color: #fff !important;
  border-radius: 12px !important;
  border: 1px solid rgba(255,255,255,0.15) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px; background: rgba(255,255,255,0.05);
  padding: 6px; border-radius: 14px;
}
.stTabs [data-baseweb="tab"] {
  background: transparent; color: #e7dcff;
  border-radius: 10px; padding: 8px 14px;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg,#ff5b8a,#5a7bff) !important;
  color: white !important;
}

/* Chat input */
[data-testid="stChatInput"] {
  background: rgba(255,255,255,0.08) !important;
  border-radius: 16px !important;
  border: 1px solid rgba(255,255,255,0.15) !important;
}

/* Progress bar */
.stProgress > div > div > div > div {
  background: linear-gradient(90deg,#ff5b8a,#ff8a3d,#5a7bff,#a06bff);
}

/* Hide Streamlit chrome */
#MainMenu, footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# Initialize session state
if "state" not in st.session_state:
    st.session_state.state = load_state()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "pomo" not in st.session_state:
    st.session_state.pomo = {
        "running": False,
        "end": 0,
        "length": 25 * 60
    }
S = st.session_state.state

## =====================================================
# 🏠 STUDYHUB AI DASHBOARD
# =====================================================

st.markdown(
    """
    <h1 style='margin-bottom:0px;'>💫 StudyHub AI</h1>
    <p style='font-size:18px;color:#9ca3af;margin-top:0px;'>
        Your Personal AI Study Companion
    </p>
    """,
    unsafe_allow_html=True,
)

# =====================================================
# DAILY RESET
# =====================================================

today = date.today().isoformat()

if S.get("last_reset") != today:

    S["stats"]["pomodoros"] = 0
    S["stats"]["correct"] = 0
    S["stats"]["quizzes_taken"] = 0
    S["stats"]["xp"] = 0

    S["last_reset"] = today

    save_state(S)

# =====================================================
# RESET COUNTDOWN
# =====================================================

now = datetime.now()

midnight = datetime.combine(
    now.date() + timedelta(days=1),
    datetime.min.time()
)

remaining = midnight - now

hours = remaining.seconds // 3600
minutes = (remaining.seconds % 3600) // 60

# =====================================================
# DASHBOARD STATS
# =====================================================

accuracy = (
    S["stats"]["correct"]
    / max(1, S["stats"]["quizzes_taken"])
) * 100

total_cards = len(S.get("cards", []))

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "🔥 Streak",
        f"{S['streak']['count']} Days"
    )

with col2:
    st.metric(
        "⚡ XP Today",
        S["stats"]["xp"]
    )

with col3:
    st.metric(
        "🍅 Pomodoros",
        S["stats"]["pomodoros"]
    )

with col4:
    st.metric(
        "🃏 Flashcards",
        total_cards
    )

st.divider()

# =====================================================
# TODAY'S XP PROGRESS
# =====================================================

st.markdown("### ⚡ Today's XP Progress")

goal = 100

xp = min(S["stats"]["xp"], goal)

st.progress(xp / goal)

st.caption(f"{xp}/{goal} XP Earned Today")
# ---------- SESSION STATE INIT (put BEFORE sidebar) ----------
if "pomo" not in st.session_state:
    st.session_state.pomo = {
        "running": False,
        "end": 0,
        "length": 0
    }

if "pomo_done" not in st.session_state:
    st.session_state.pomo_done = False


# ---------- SIDEBAR ----------
with st.sidebar:
    # ── Profile / Streak ──
    st.markdown(f"### 👤 Student  •  🔥 {S['streak']['count']}d  •  ⚡ {S['stats'].get('xp',0)} XP")
    st.markdown("---")

    # ── Settings ──
    providers = available_providers()

    if len(providers) == 0:
        st.error("No API key found.")
        provider = "gemini"
    else:
        provider = st.selectbox(
        "🤖 AI Model",
        providers,
        index=0
    )
    # ── 📁 Folders / Subjects ──
    st.markdown("### 📁 Folders")
    folder_names = list(S["folders"].keys())
    active = st.selectbox("Active folder", folder_names,
                          index=folder_names.index(S.get("active_folder", folder_names[0])))
    S["active_folder"] = active
    subject = active  # used as subject elsewhere

    with st.expander("Manage folders"):
        new_f = st.text_input("New folder name", key="new_folder")
        cA, cB = st.columns(2)
        if cA.button("➕ Create", use_container_width=True) and new_f and new_f not in S["folders"]:
            S["folders"][new_f] = {"notes": "", "chats": []}
            S["active_folder"] = new_f
            save_state(S); st.rerun()
        if cB.button("🗑 Delete", use_container_width=True) and active != "General":
            S["folders"].pop(active, None)
            S["active_folder"] = "General"
            save_state(S); st.rerun()

    st.markdown("---")


    # ── 📅 Mini Calendar — Exam tracker ──
    st.markdown("### 📅 Upcoming")
    with st.expander("➕ Add exam / deadline"):
        ev_title = st.text_input("Title", key="ev_title")
        ev_date = st.date_input("Date", min_value=date.today(), key="ev_date")
        if st.button("Add event", use_container_width=True) and ev_title:
            S["events"].append({"title": ev_title, "date": ev_date.isoformat()})
            S["events"].sort(key=lambda e: e["date"])
            save_state(S); st.rerun()

    if S["events"]:
        for idx, ev in enumerate(list(S["events"])):
            d = days_until(ev["date"])
            emo = urgency_emoji(d)
            label = "today" if d == 0 else ("overdue" if d < 0 else f"in {d}d")
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"{emo} **{ev['title']}**  \n<small>{ev['date']} • {label}</small>",
                          unsafe_allow_html=True)
            if col2.button("✕", key=f"del_ev_{idx}"):
                S["events"].pop(idx); save_state(S); st.rerun()
    else:
        st.caption("No exams scheduled.")

    st.markdown("---")

    # ── ✅ Daily Goals ──
    st.markdown("### ✅ Today's Goals")
    today_iso = date.today().isoformat()
    # purge yesterday's goals
    S["goals"] = [g for g in S["goals"] if g.get("date") == today_iso]

    new_goal = st.text_input("Add goal", key="new_goal", placeholder="e.g. Review 10 cards")
    if st.button("Add goal", use_container_width=True) and new_goal:
        S["goals"].append({"text": new_goal, "done": False, "date": today_iso})
        save_state(S); st.rerun()

    for gi, g in enumerate(S["goals"]):
        c1, c2 = st.columns([6, 1])
        checked = c1.checkbox(g["text"], value=g["done"], key=f"goal_{gi}")
        if checked != g["done"]:
            g["done"] = checked
            if checked:
                S["stats"]["xp"] = S["stats"].get("xp", 0) + 10
                tick_streak(S)
            save_state(S); st.rerun()
        if c2.button("✕", key=f"del_g_{gi}"):
            S["goals"].pop(gi); save_state(S); st.rerun()

    if S["goals"]:
        done = sum(1 for g in S["goals"] if g["done"])
        st.progress(done / len(S["goals"]), text=f"{done}/{len(S['goals'])} done")

    st.markdown("---")

    # ── 🔖 Bookmarks ──
    st.markdown("### 🔖 Bookmarks")
    if S["bookmarks"]:
        for bi, b in enumerate(S["bookmarks"][-5:][::-1]):
            with st.expander(b["text"][:40] + ("…" if len(b["text"]) > 40 else "")):
                st.write(b["text"])
                st.caption(b.get("ts", ""))
                if st.button("Remove", key=f"del_bm_{bi}"):
                    S["bookmarks"].remove(b); save_state(S); st.rerun()
    else:
        st.caption("Bookmark chat replies to save them here.")

    st.markdown("---")

    # ── 🍅 Pomodoro (compact) ──
    st.markdown("### 🍅 Pomodoro")
    preset = st.radio("Preset", ["25", "50", "90"], horizontal=True, label_visibility="collapsed")
    mins = int(preset)
    cP1, cP2 = st.columns(2)
    if cP1.button("▶ Start", use_container_width=True):
        st.session_state.pomo = {"running": True, "end": time.time() + mins*60, "length": mins*60}
        st.session_state.pomo_done = False
    if cP2.button("⏹ Stop", use_container_width=True):
        st.session_state.pomo["running"] = False; st.rerun()

    if st.session_state.pomo["running"]:
        st_autorefresh(interval=2000, key="pomo_refresh")
        remaining = max(0, round(st.session_state.pomo["end"] - time.time()))
        if remaining <= 0:
            S["stats"]["pomodoros"] += 1; save_state(S)
            st.session_state.pomo["running"] = False
            st.session_state.pomo_done = True
        else:
            mm, ss = divmod(remaining, 60)
            st.metric("Focus", f"{mm:02d}:{ss:02d}")
            st.progress(1 - remaining / st.session_state.pomo["length"])

    if st.session_state.get("pomo_done"):
        st.success("🌿 Pomodoro complete!")

    st.markdown("---")

    # ── 📦 Export ──
    st.markdown("### 📦 Export deck")
    if S["cards"]:
        st.download_button("⬇ Anki .apkg", to_apkg_bytes(S["cards"]),
                           file_name=f"{active}.apkg", use_container_width=True)
        st.download_button("⬇ CSV", to_csv_bytes(S["cards"]),
                           file_name=f"{active}.csv", mime="text/csv", use_container_width=True)
    else:
        st.caption("Save a card to enable export.")

tab_chat, tab_quiz, tab_cards, tab_notes = st.tabs(
    [
        "💬 Chat",
        "🎯 Quiz",
        "🃏 Flashcards",
        "📝 Notes",
    ]
)  
# =========================
# CHAT TAB
# =========================
with tab_chat:

    SYSTEM_PROMPT = """
You are StudyHub AI, a smart educational assistant.
Explain concepts clearly, answer questions accurately,
analyze uploaded files, and help students learn step-by-step.
Use markdown and keep responses concise.
"""
    st.subheader("💬 Chat")
    
    file_context = ""

    # Initialize chat history
    if "messages" not in st.session_state:
       st.session_state.messages = S.get("messages", [])
       file_context = ""
    

    uploaded_file = st.file_uploader(
    "📎",
    type=["pdf", "txt", "png", "jpg", "jpeg"],
    key="chat_uploader"
)

    if uploaded_file is not None:
    # PDF/Image/Text processing code

        # PDF
        if uploaded_file.type == "application/pdf":

            import fitz

            pdf = fitz.open(
                stream=uploaded_file.read(),
                filetype="pdf"
            )

            text = ""

            for page in pdf:
                text += page.get_text()

            file_context = text[:50000]

            st.session_state["document_text"] = file_context
            st.session_state["document_name"] = uploaded_file.name

            st.success(f"✅ PDF loaded: {uploaded_file.name}")

        # IMAGE
        elif uploaded_file.type.startswith("image/"):

            st.image(uploaded_file, caption=uploaded_file.name)

            file_context = (
                f"Image uploaded: {uploaded_file.name}. "
                "Analyze the image and answer user questions about it."
            )

            st.success("✅ Image uploaded")

        # TEXT FILE
        else:

            file_context = uploaded_file.read().decode(
                "utf-8",
                errors="ignore"
            )

            st.session_state["document_text"] = file_context
            st.session_state["document_name"] = uploaded_file.name
            
            S["document_text"] = file_context
            S["document_name"] = uploaded_file.name
            save_state(S)

            st.success(f"✅ Text file loaded: {uploaded_file.name}")

    # Use stored document if available
    if "document_text" in st.session_state:
        file_context = st.session_state["document_text"]

    st.markdown("---")

    # =========================
    # CHAT HISTORY
    # =========================
    chat_container = st.container()

    with chat_container:

        for msg in st.session_state.messages:

            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])

            else:
                with st.chat_message("assistant"):
                    st.markdown(msg["content"])

     # =========================
    # CHAT INPUT
# =========================


    user_input = st.chat_input(
        "Ask anything about the uploaded file or subject..."
)

    # =========================
# PROCESS MESSAGE
# =========================
if user_input:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # -------------------------
    # Decide whether to use PDF
    # -------------------------
    if file_context:
       # RAG: retrieve only the relevant chunks instead of blind slicing
       relevant_context = retrieve_relevant_chunks(
         query=user_input,
         document_text=file_context,
         top_k=5,          # number of chunks to send
         chunk_size=500    # words per chunk
       )
       final_message = f"""Use the relevant excerpts from the uploaded document to answer the question.
    If the answer isn't in the excerpts, say so and answer from general knowledge.

    Relevant Document Excerpts:
    {relevant_context}

    Question:
    {user_input}
    """
    else:
       final_message = user_input
    # -------------------------
    # Generate AI response
    # -------------------------
    full_response = ""

    with st.chat_message("assistant"):

        response_placeholder = st.empty()

        temp_messages = (
            st.session_state.messages[:-1]
            + [{"role": "user", "content": final_message}]
        )

        try:

            for chunk in stream_chat(
                provider,
                SYSTEM_PROMPT,
                temp_messages
            ):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:

            full_response = f"❌ Error: {e}"
            response_placeholder.error(full_response)

    # -------------------------
    # Save assistant message
    # -------------------------
    st.session_state["last_question"] = user_input
    st.session_state["last_answer"] = full_response

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response
    })

    S["messages"] = st.session_state.messages
    save_state(S)

    # -------------------------
    # Keywords
    # -------------------------
    try:
        kw = keywords(full_response)

        if kw:
            st.caption(
                "🔑 Key terms: "
                + " · ".join(f"`{k}`" for k in kw)
            )

    except Exception:
        pass

        # =========================
# SAVE BUTTONS
# =========================

if "cards" not in S:
    S["cards"] = []

if "bookmarks" not in S:
    S["bookmarks"] = []

q = st.session_state.get("last_question")
a = st.session_state.get("last_answer")

folder_name = st.selectbox(
    "📂 Save Flashcard To",
    list(S["folders"].keys()) if "folders" in S and S["folders"] else ["General"]
)


if q and a:

    c1, c2, = st.columns(2)

    with c1:

        if st.button("➕ Save as Flashcard"):

            card = {
    "id": str(uuid.uuid4()),
    "question": q,
    "answer": a,
    "deck": folder_name,
    "favorite": False,
    "created": datetime.now().isoformat()
}


            S["cards"].append(card)

            if "folders" not in S:
                S["folders"] = {}

            if folder_name not in S["folders"]:
               S["folders"][folder_name] = {}

            if "flashcards" not in S["folders"][folder_name]:
               S["folders"][folder_name]["flashcards"] = []

            S["folders"][folder_name]["flashcards"].append(card)
            save_state(S)

            st.success("✅ Flashcard Saved")

    with c2:

        if st.button("🔖 Bookmark"):

            S["bookmarks"].append({
                "question": q,
                "text": a,
            })

            save_state(S)

            st.success("✅ Bookmarked")

    
# ---------- QUIZ TAB ----------
with tab_quiz:

    st.subheader("🎯 Quiz From Uploaded Notes")

    pdf_text = st.session_state.get("document_text", "")
    pdf_name = st.session_state.get("document_name", "")

    if pdf_text:
        st.success(f"📄 Using document: {pdf_name}")
    else:
        st.warning("Upload a PDF in the Chat tab first.")

    num_q = st.number_input(
        "Questions",
        min_value=3,
        max_value=15,
        value=5,
        step=1,
    )

    if st.button("Generate Quiz"):

        if len(providers) == 0:
            st.error("No LLM provider configured.")

        elif not pdf_text:
            st.error("Upload a PDF first.")

        else:

            prompt = f"""
Generate exactly {num_q} multiple-choice questions
from the study material below.

Return ONLY JSON.

Format:

[
  {{
    "q": "Question",
    "choices": ["A","B","C","D"],
    "answer_index": 0,
    "explanation": "Explanation"
  }}
]

Study Material:

{pdf_text[:15000]}
"""

            with st.spinner("Generating quiz..."):

                try:

                    response = "".join(
                        stream_chat(
                            provider,
                            "You are an expert quiz generator.",
                            [
                                {
                                    "role": "user",
                                    "content": prompt,
                                }
                            ],
                        )
                    )

                    rresponse = (
                        response
                        .replace("```json", "")
                        .replace("```", "")
                        .strip()
                    )

                    data = json.loads(rresponse)

                    # Accept both formats
                    if isinstance(data, dict):
                        questions = data.get("questions", [])
                    else:
                        questions = data

                    st.session_state.quiz = {
                        "qs": questions,
                        "i": 0,
                        "score": 0,
                        "answers": [],
                        "answered": False,
                        "current_correct": False,
                    }

                    st.success(
                        f"✅ Quiz Generated ({len(questions)} questions)"
                    )

                except json.JSONDecodeError:
                    st.error("❌ AI returned invalid JSON")

                    with st.expander("Debug Response"):
                        st.text(response[:5000])

                except Exception as e:
                    st.error(f"❌ Error: {e}")
  # ---------------- QUIZ PLAYER ----------------

quiz = st.session_state.get("quiz")

if quiz:

    i = quiz["i"]
    total = len(quiz["qs"])

    if i < total:

        item = quiz["qs"][i]

        st.progress(i / total)

        st.markdown(f"### Question {i+1} of {total}")
        st.markdown(f"### {item['q']}")

        choice = st.radio(
            "Choose an answer",
            item["choices"],
            key=f"quiz_{i}"
        )

        # First step: submit answer
        if not quiz.get("answered", False):

            if st.button("Submit Answer"):

                correct = (
                    choice ==
                    item["choices"][item["answer_index"]]
                )

                quiz["current_correct"] = correct
                quiz["answered"] = True

                if correct:
                    quiz["score"] += 1

                save_state(S)
                st.rerun()

        # Second step: show explanation and wait
        else:

            if quiz["current_correct"]:
                st.success("✅ Correct!")
            else:
                st.error(
                    f"❌ Correct answer: "
                    f"{item['choices'][item['answer_index']]}"
                )

            st.info(item["explanation"])

            if st.button("Next Question ➡️"):

                quiz["answers"].append({
                    "q": item["q"],
                    "correct": quiz["current_correct"]
                })

                quiz["i"] += 1
                quiz["answered"] = False

                save_state(S)
                st.rerun()

    else:

        score = quiz["score"]

        st.markdown("## 🏆 Quiz Complete")

        st.metric(
            "Score",
            f"{score}/{total}"
        )

        for ans in quiz["answers"]:
            st.write(
                ("✅ " if ans["correct"] else "❌ ")
                + ans["q"]
            )

        if st.button("Start New Quiz"):

            st.session_state.quiz = None

            st.rerun()
# =========================
# FLASHCARDS TAB — StudyHub AI
# Modern Quizlet/Anki-style redesign
# Compatible with: S["cards"], S["folders"], save_state(S), new_card()
# =========================

with tab_cards:

    # ─────────────────────────────────────────────
    # GLOBAL CSS INJECTION
    # ─────────────────────────────────────────────
    st.markdown("""
    <style>
    /* ── Typography & base ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .aura-root { font-family: 'Inter', sans-serif; }

    /* ── Hero header ── */
    .aura-header {
        background: linear-gradient(135deg, #6c63ff 0%, #3b82f6 100%);
        border-radius: 20px;
        padding: 32px 36px;
        margin-bottom: 28px;
        color: #fff;
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .aura-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
    .aura-header p  { margin: 4px 0 0; font-size: 1rem; opacity: .85; }

    /* ── Stat cards ── */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 24px;
    }
    .stat-card {
        background: rgba(255,255,255,0.07);
        border: 1px solid rgba(255,255,255,0.12);
        backdrop-filter: blur(12px);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        transition: transform .2s, box-shadow .2s;
    }
    .stat-card:hover { transform: translateY(-3px); box-shadow: 0 8px 24px rgba(108,99,255,.25); }
    .stat-card .stat-num { font-size: 2rem; font-weight: 700; color: #6c63ff; }
    .stat-card .stat-lbl { font-size: .8rem; color: #94a3b8; margin-top: 4px; }

    /* ── Flashcard grid ── */
    .card-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
        gap: 18px;
        margin-top: 20px;
    }

    /* ── Individual flashcard ── */
    .flashcard {
        position: relative;
        background: linear-gradient(145deg, rgba(30,30,60,0.9), rgba(20,20,45,0.95));
        border: 1px solid rgba(108,99,255,0.3);
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        transition: transform .25s, box-shadow .25s, border-color .25s;
        min-height: 200px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .flashcard:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 32px rgba(108,99,255,0.3);
        border-color: rgba(108,99,255,0.7);
    }
    .flashcard.flipped {
        background: linear-gradient(145deg, rgba(59,130,246,0.15), rgba(30,30,60,0.95));
        border-color: rgba(59,130,246,0.5);
    }

    /* Gradient top accent bar */
    .flashcard::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        border-radius: 18px 18px 0 0;
        background: linear-gradient(90deg, #6c63ff, #3b82f6);
    }
    .flashcard.flipped::before {
        background: linear-gradient(90deg, #3b82f6, #06b6d4);
    }

    .card-label {
        font-size: .7rem;
        font-weight: 600;
        letter-spacing: .08em;
        text-transform: uppercase;
        color: #6c63ff;
        margin-bottom: 10px;
    }
    .flashcard.flipped .card-label { color: #3b82f6; }

    .card-text {
        font-size: 1rem;
        font-weight: 500;
        color: #e2e8f0;
        line-height: 1.55;
        flex: 1;
        margin-bottom: 16px;
    }

    .deck-badge {
        display: inline-block;
        background: rgba(108,99,255,0.2);
        border: 1px solid rgba(108,99,255,0.35);
        color: #a78bfa;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: .72rem;
        font-weight: 600;
        margin-bottom: 14px;
    }

    .fav-star { cursor: pointer; font-size: 1.1rem; float: right; }

    /* ── Section label ── */
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 28px 0 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* ── Study mode overlay ── */
    .study-overlay {
        background: linear-gradient(145deg, #0f0f2e, #1a1a40);
        border: 1px solid rgba(108,99,255,0.4);
        border-radius: 24px;
        padding: 40px;
        text-align: center;
        margin-bottom: 24px;
    }
    .study-card-text {
        font-size: 1.4rem;
        font-weight: 600;
        color: #e2e8f0;
        margin: 24px 0;
        min-height: 80px;
    }
    .study-label {
        font-size: .75rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        color: #6c63ff;
        font-weight: 700;
    }

    /* ── Empty state ── */
    .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: #64748b;
    }
    .empty-state .empty-icon { font-size: 3rem; margin-bottom: 12px; }
    .empty-state p { font-size: 1rem; }

    /* ── Responsive ── */
    @media (max-width: 768px) {
        .stat-grid { grid-template-columns: repeat(2, 1fr); }
        .card-grid  { grid-template-columns: 1fr; }
    }
    @media (max-width: 480px) {
        .stat-grid { grid-template-columns: 1fr 1fr; }
    }
    </style>
    <div class="aura-root">
    """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # INIT SESSION STATE
    # ─────────────────────────────────────────────
    if "cards"   not in S: S["cards"]   = []
    if "folders" not in S: S["folders"] = {}

    # UI-only state keys (not persisted to disk)
    if "fc_flipped"      not in st.session_state: st.session_state["fc_flipped"]      = {}
    if "fc_study_mode"   not in st.session_state: st.session_state["fc_study_mode"]   = False
    if "fc_study_idx"    not in st.session_state: st.session_state["fc_study_idx"]    = 0
    if "fc_study_flip"   not in st.session_state: st.session_state["fc_study_flip"]   = False
    if "fc_study_order"  not in st.session_state: st.session_state["fc_study_order"]  = []
    if "fc_show_add"     not in st.session_state: st.session_state["fc_show_add"]     = False
    if "fc_edit_id"      not in st.session_state: st.session_state["fc_edit_id"]      = None
    if "fc_confirm_del"  not in st.session_state: st.session_state["fc_confirm_del"]  = None
    if "fc_filter_fav"   not in st.session_state: st.session_state["fc_filter_fav"]   = False
    if "fc_new_deck"     not in st.session_state: st.session_state["fc_new_deck"]     = False

    # ─────────────────────────────────────────────
    # HELPER: ensure card has required fields
    # ─────────────────────────────────────────────
    def _ensure_card_fields(card):
        card.setdefault("deck",      "General")
        card.setdefault("favorite",  False)
        card.setdefault("created",   "")
        return card

    for _c in S["cards"]:
        _ensure_card_fields(_c)

    # ─────────────────────────────────────────────
    # HELPER: save a card to folders structure too
    # ─────────────────────────────────────────────
    def _save_card_to_deck(card):
        deck = card.get("deck", "General")
        if deck not in S["folders"]:
            S["folders"][deck] = {}
        if "flashcards" not in S["folders"][deck]:
            S["folders"][deck]["flashcards"] = []
        # Only append if not already present (by id)
        ids = [c.get("id") for c in S["folders"][deck]["flashcards"]]
        if card.get("id") not in ids:
            S["folders"][deck]["flashcards"].append(card)

    # ─────────────────────────────────────────────
    # RENDER: statistics dashboard
    # ─────────────────────────────────────────────
    def render_statistics(all_cards):
        total_cards   = len(all_cards)
        total_decks   = len(set(c.get("deck","General") for c in all_cards)) if all_cards else 0
        total_favs    = sum(1 for c in all_cards if c.get("favorite", False))
        recent        = sorted(
            [c for c in all_cards if c.get("created")],
            key=lambda x: x.get("created",""),
            reverse=True
        )
        recently_lbl  = recent[0]["question"][:18] + "…" if recent else "—"

        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-num">{total_cards}</div>
                <div class="stat-lbl">📚 Total Cards</div>
            </div>
            <div class="stat-card">
                <div class="stat-num">{total_decks}</div>
                <div class="stat-lbl">📂 Decks</div>
            </div>
            <div class="stat-card">
                <div class="stat-num">{total_favs}</div>
                <div class="stat-lbl">⭐ Favorites</div>
            </div>
            <div class="stat-card">
                <div class="stat-num" style="font-size:1rem;padding-top:6px">{recently_lbl}</div>
                <div class="stat-lbl">🕐 Recently Added</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────
    # RENDER: toolbar (search, sort, deck, buttons)
    # ─────────────────────────────────────────────
    def render_toolbar():
        """Returns (search_term, sort_option, selected_deck, show_favs_only)"""
        col_a, col_b, col_c, col_d = st.columns([3, 2, 2, 2])
        with col_a:
            search = st.text_input(
                "🔍 Search",
                placeholder="Question, answer, or deck…",
                key="fc_search",
                label_visibility="collapsed"
            )
        with col_b:
            deck_opts = ["All"] + sorted(set(
                c.get("deck","General") for c in S["cards"]
            ))
            sel_deck = st.selectbox(
                "📂 Deck", deck_opts,
                key="fc_deck_filter",
                label_visibility="collapsed"
            )
        with col_c:
            sort_opt = st.selectbox(
                "Sort",
                ["Newest","Oldest","Question A–Z","Question Z–A","Deck"],
                key="fc_sort",
                label_visibility="collapsed"
            )
        with col_d:
            show_favs = st.toggle("⭐ Favorites only", key="fc_filter_fav")
        return search, sort_opt, sel_deck, show_favs

    # ─────────────────────────────────────────────
    # RENDER: filters + sorting
    # ─────────────────────────────────────────────
    def render_filters(cards, search, sort_opt, sel_deck, show_favs):
        """Returns filtered + sorted list of cards."""
        result = cards

        # Deck filter
        if sel_deck != "All":
            result = [c for c in result if c.get("deck","General") == sel_deck]

        # Favorites filter
        if show_favs:
            result = [c for c in result if c.get("favorite", False)]

        # Search filter
        if search:
            q = search.lower()
            result = [
                c for c in result
                if q in c["question"].lower()
                or q in c["answer"].lower()
                or q in c.get("deck","").lower()
            ]

        # Sort
        import datetime
        if sort_opt == "Newest":
            result = sorted(result, key=lambda x: x.get("created",""), reverse=True)
        elif sort_opt == "Oldest":
            result = sorted(result, key=lambda x: x.get("created",""))
        elif sort_opt == "Question A–Z":
            result = sorted(result, key=lambda x: x["question"].lower())
        elif sort_opt == "Question Z–A":
            result = sorted(result, key=lambda x: x["question"].lower(), reverse=True)
        elif sort_opt == "Deck":
            result = sorted(result, key=lambda x: x.get("deck","").lower())

        return result

    # ─────────────────────────────────────────────
    # RENDER: add card form
    # ─────────────────────────────────────────────
    def render_add_card():
        """Renders the add-flashcard expander/form."""
        with st.expander("➕  Add New Flashcard", expanded=st.session_state["fc_show_add"]):

            all_deck_names = sorted(set(
                c.get("deck","General") for c in S["cards"]
            )) or ["General"]

            nq = st.text_input("📖 Question", key="fc_new_q",
                               placeholder="Enter your question…")
            na = st.text_area("💡 Answer",   key="fc_new_a",
                              placeholder="Enter the answer…", height=100)

            col1, col2 = st.columns(2)
            with col1:
                deck_choice = st.selectbox(
                    "📂 Deck", ["General"] + all_deck_names,
                    key="fc_new_deck_pick"
                )
            with col2:
                custom_deck = st.text_input(
                    "Or create new deck", key="fc_new_deck_name",
                    placeholder="New deck name…"
                )

            final_deck = custom_deck.strip() if custom_deck.strip() else deck_choice

            if st.button("💾 Save Flashcard", type="primary", key="fc_save_btn"):
                if not nq.strip():
                    st.warning("⚠️ Please enter a question.")
                elif not na.strip():
                    st.warning("⚠️ Please enter an answer.")
                else:
                    import datetime
                    card = new_card(nq.strip(), na.strip(), deck=final_deck)
                    card["favorite"] = False
                    card["created"]  = datetime.datetime.now().isoformat()
                    S["cards"].append(card)
                    _save_card_to_deck(card)
                    save_state(S)
                    st.success("✅ Flashcard added!")
                    st.session_state["fc_show_add"] = False
                    st.rerun()

    # ─────────────────────────────────────────────
    # RENDER: edit card form (inline below grid)
    # ─────────────────────────────────────────────
    def render_edit_form(card_id):
        """Renders inline edit form for a card identified by id."""
        card = next((c for c in S["cards"] if c.get("id") == card_id), None)
        if not card:
            return

        st.markdown("---")
        st.markdown("### ✏️ Edit Flashcard")
        eq = st.text_input("Question", value=card["question"], key=f"edit_q_{card_id}")
        ea = st.text_area("Answer",   value=card["answer"],   key=f"edit_a_{card_id}", height=90)

        all_deck_names = sorted(set(c.get("deck","General") for c in S["cards"]))
        cur_deck_idx = all_deck_names.index(card.get("deck","General")) if card.get("deck","General") in all_deck_names else 0
        ed = st.selectbox("Deck", all_deck_names, index=cur_deck_idx, key=f"edit_d_{card_id}")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save Changes", key=f"edit_save_{card_id}", type="primary"):
                card["question"] = eq.strip()
                card["answer"]   = ea.strip()
                card["deck"]     = ed
                save_state(S)
                st.session_state["fc_edit_id"] = None
                st.success("✅ Changes saved!")
                st.rerun()
        with col2:
            if st.button("✖ Cancel", key=f"edit_cancel_{card_id}"):
                st.session_state["fc_edit_id"] = None
                st.rerun()
        st.markdown("---")

    # ─────────────────────────────────────────────
    # RENDER: single flashcard widget
    # ─────────────────────────────────────────────
    def render_flashcard(card, idx):
        """
        Renders one flashcard with flip, favorite, edit, delete.
        Uses Streamlit buttons inside an HTML-styled container.
        """
        card_id    = card.get("id", str(idx))
        is_flipped = st.session_state["fc_flipped"].get(card_id, False)
        is_fav     = card.get("favorite", False)
        deck_name  = card.get("deck", "General")

        flip_cls   = "flashcard flipped" if is_flipped else "flashcard"
        label      = "💡 Answer" if is_flipped else "📖 Question"
        content    = card["answer"] if is_flipped else card["question"]
        flip_lbl   = "🔄 Show Question" if is_flipped else "🔄 Flip"
        star       = "⭐" if is_fav else "☆"

        st.markdown(f"""
        <div class="{flip_cls}">
            <div>
                <span class="card-label">{label}</span>
                <span class="fav-star" title="Favorite">{star}</span>
                <div class="card-text">{content}</div>
                <span class="deck-badge">🏷 {deck_name}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Action buttons in a compact row
        btn_cols = st.columns([2, 1, 1, 1])
        with btn_cols[0]:
            if st.button(flip_lbl, key=f"flip_{card_id}_{idx}", use_container_width=True):
                st.session_state["fc_flipped"][card_id] = not is_flipped
                st.rerun()
        with btn_cols[1]:
            fav_icon = "⭐" if is_fav else "☆ Fav"
            if st.button(fav_icon, key=f"fav_{card_id}_{idx}", use_container_width=True):
                card["favorite"] = not is_fav
                save_state(S)
                st.rerun()
        with btn_cols[2]:
            if st.button("✏", key=f"edit_{card_id}_{idx}", use_container_width=True):
                st.session_state["fc_edit_id"] = (
                    None if st.session_state["fc_edit_id"] == card_id else card_id
                )
                st.rerun()
        with btn_cols[3]:
            if st.button("🗑", key=f"del_{card_id}_{idx}", use_container_width=True):
                st.session_state["fc_confirm_del"] = card_id
                st.rerun()

    # ─────────────────────────────────────────────
    # RENDER: study mode
    # ─────────────────────────────────────────────
    def render_study_mode(cards):
        """Full study mode — one card at a time with progress, nav, shuffle."""
        import random

        st.markdown("""
        <div class="aura-header" style="margin-bottom:20px;">
            <div>
                <h1 style="font-size:1.5rem">📖 Study Mode</h1>
                <p>Focus. One card at a time.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Initialise card order on first entry
        if not st.session_state["fc_study_order"] or \
           len(st.session_state["fc_study_order"]) != len(cards):
            st.session_state["fc_study_order"] = list(range(len(cards)))
            st.session_state["fc_study_idx"]   = 0
            st.session_state["fc_study_flip"]  = False

        order   = st.session_state["fc_study_order"]
        idx     = st.session_state["fc_study_idx"]
        total   = len(order)

        if total == 0:
            st.warning("No cards to study. Add some cards first!")
            if st.button("⬅ Exit Study Mode"):
                st.session_state["fc_study_mode"] = False
                st.rerun()
            return

        idx = max(0, min(idx, total - 1))
        card = cards[order[idx]]

        # Progress bar
        progress = (idx + 1) / total
        st.progress(progress)
        st.markdown(
            f"<p style='text-align:center;color:#94a3b8;font-size:.85rem'>"
            f"Card {idx+1} / {total} &nbsp;·&nbsp; 🏷 {card.get('deck','General')}"
            f"</p>",
            unsafe_allow_html=True
        )

        # Card display
        is_flipped = st.session_state["fc_study_flip"]
        study_label   = "💡 Answer" if is_flipped else "📖 Question"
        study_content = card["answer"] if is_flipped else card["question"]
        flip_cls      = "flashcard flipped" if is_flipped else "flashcard"

        st.markdown(f"""
        <div class="study-overlay">
            <div class="study-label">{study_label}</div>
            <div class="study-card-text">{study_content}</div>
        </div>
        """, unsafe_allow_html=True)

        # Controls
        c1, c2, c3, c4, c5 = st.columns([1, 1, 2, 1, 1])
        with c1:
            if st.button("⬅ Prev", key="study_prev", use_container_width=True,
                         disabled=(idx == 0)):
                st.session_state["fc_study_idx"]  = idx - 1
                st.session_state["fc_study_flip"] = False
                st.rerun()
        with c2:
            if st.button("Next ➡", key="study_next", use_container_width=True,
                         disabled=(idx == total - 1)):
                st.session_state["fc_study_idx"]  = idx + 1
                st.session_state["fc_study_flip"] = False
                st.rerun()
        with c3:
            flip_btn_lbl = "🔄 Show Question" if is_flipped else "🔄 Flip"
            if st.button(flip_btn_lbl, key="study_flip", use_container_width=True, type="primary"):
                st.session_state["fc_study_flip"] = not is_flipped
                st.rerun()
        with c4:
            if st.button("🔀 Shuffle", key="study_shuffle", use_container_width=True):
                new_order = list(range(len(cards)))
                random.shuffle(new_order)
                st.session_state["fc_study_order"] = new_order
                st.session_state["fc_study_idx"]   = 0
                st.session_state["fc_study_flip"]  = False
                st.rerun()
        with c5:
            if st.button("✖ Exit", key="study_exit", use_container_width=True):
                st.session_state["fc_study_mode"]  = False
                st.session_state["fc_study_order"] = []
                st.session_state["fc_study_flip"]  = False
                st.rerun()

    # ─────────────────────────────────────────────
    # RENDER: deck management panel
    # ─────────────────────────────────────────────
    def render_deck_management():
        """Create / rename / delete decks, move cards."""
        with st.expander("📂 Deck Management"):
            all_decks = sorted(set(c.get("deck","General") for c in S["cards"]))

            st.markdown("**Create a new deck**")
            nd_col1, nd_col2 = st.columns([3,1])
            with nd_col1:
                new_deck_name = st.text_input("New deck name", key="dm_new_name",
                                              label_visibility="collapsed",
                                              placeholder="e.g. Biology")
            with nd_col2:
                if st.button("➕ Create", key="dm_create"):
                    if new_deck_name.strip() and new_deck_name.strip() not in S["folders"]:
                        S["folders"][new_deck_name.strip()] = {"flashcards":[]}
                        save_state(S)
                        st.success(f"Deck '{new_deck_name.strip()}' created!")
                        st.rerun()

            if all_decks:
                st.markdown("**Rename a deck**")
                rn_col1, rn_col2, rn_col3 = st.columns([2,2,1])
                with rn_col1:
                    deck_to_rename = st.selectbox("Deck to rename", all_decks,
                                                  key="dm_rename_src",
                                                  label_visibility="collapsed")
                with rn_col2:
                    rename_target = st.text_input("New name", key="dm_rename_tgt",
                                                  label_visibility="collapsed",
                                                  placeholder="New name")
                with rn_col3:
                    if st.button("✏ Rename", key="dm_rename_btn"):
                        if rename_target.strip():
                            for c in S["cards"]:
                                if c.get("deck") == deck_to_rename:
                                    c["deck"] = rename_target.strip()
                            if deck_to_rename in S["folders"]:
                                S["folders"][rename_target.strip()] = S["folders"].pop(deck_to_rename)
                            save_state(S)
                            st.success("Deck renamed!")
                            st.rerun()

                st.markdown("**Delete a deck** (cards moved to General)")
                dl_col1, dl_col2 = st.columns([3,1])
                with dl_col1:
                    deck_to_del = st.selectbox("Deck to delete", all_decks,
                                               key="dm_del_src",
                                               label_visibility="collapsed")
                with dl_col2:
                    if st.button("🗑 Delete", key="dm_del_btn"):
                        for c in S["cards"]:
                            if c.get("deck") == deck_to_del:
                                c["deck"] = "General"
                        if deck_to_del in S["folders"]:
                            del S["folders"][deck_to_del]
                        save_state(S)
                        st.success(f"Deck '{deck_to_del}' deleted. Cards moved to General.")
                        st.rerun()

                st.markdown("**Move cards between decks**")
                mv_col1, mv_col2, mv_col3 = st.columns([2,2,1])
                with mv_col1:
                    src_deck = st.selectbox("From deck", all_decks, key="dm_mv_src",
                                            label_visibility="collapsed")
                with mv_col2:
                    dst_deck = st.selectbox("To deck", all_decks, key="dm_mv_dst",
                                            label_visibility="collapsed")
                with mv_col3:
                    if st.button("Move All", key="dm_mv_btn"):
                        if src_deck != dst_deck:
                            for c in S["cards"]:
                                if c.get("deck") == src_deck:
                                    c["deck"] = dst_deck
                            save_state(S)
                            st.success("Cards moved!")
                            st.rerun()

    # ══════════════════════════════════════════════
    # MAIN RENDER LOGIC
    # ══════════════════════════════════════════════

    # ── Hero header ──
    total_all = len(S["cards"])
    st.markdown(f"""
    <div class="aura-header">
        <span style="font-size:2.5rem">🃏</span>
        <div>
            <h1>Flashcards</h1>
            <p>Your personal knowledge library · {total_all} cards</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Statistics dashboard ──
    render_statistics(S["cards"])

    # ── Study mode toggle ──
    h1, h2 = st.columns([6,1])
    with h2:
        if st.button(
            "✖ Exit Study" if st.session_state["fc_study_mode"] else "📖 Study Mode",
            type="primary",
            use_container_width=True,
            key="fc_toggle_study"
        ):
            st.session_state["fc_study_mode"]  = not st.session_state["fc_study_mode"]
            st.session_state["fc_study_order"] = []
            st.session_state["fc_study_idx"]   = 0
            st.session_state["fc_study_flip"]  = False
            st.rerun()

    # ── STUDY MODE ──
    if st.session_state["fc_study_mode"]:
        render_study_mode(S["cards"])
        st.stop()

    # ── Toolbar: search / sort / deck / favorites ──
    search_term, sort_option, selected_deck, show_favs_only = render_toolbar()

    # ── Filtered + sorted cards ──
    cards_to_show = render_filters(
        S["cards"], search_term, sort_option, selected_deck, show_favs_only
    )

    # ── Action buttons row ──
    ab1, ab2, ab3 = st.columns([2, 2, 4])
    with ab1:
        if st.button("➕ Add Flashcard", use_container_width=True, key="fc_add_toggle"):
            st.session_state["fc_show_add"] = not st.session_state["fc_show_add"]
            st.rerun()
    with ab2:
        pass  # placeholder for future actions

    # ── Add card form ──
    render_add_card()

    # ── Deck management ──
    render_deck_management()

    st.markdown(f"""
    <div class="section-title">📚 Cards
        <span style="color:#64748b;font-weight:400;font-size:.85rem;margin-left:8px">
            ({len(cards_to_show)} shown)
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Delete confirmation ──
    del_id = st.session_state.get("fc_confirm_del")
    if del_id:
        card_to_del = next((c for c in S["cards"] if c.get("id") == del_id), None)
        if card_to_del:
            st.warning(
                f"🗑 Delete **\"{card_to_del['question'][:60]}\"**? This cannot be undone."
            )
            dc1, dc2 = st.columns(2)
            with dc1:
                if st.button("✅ Yes, delete", key="confirm_yes", type="primary"):
                    S["cards"] = [c for c in S["cards"] if c.get("id") != del_id]
                    # Also remove from folders
                    for dk in S["folders"].values():
                        if "flashcards" in dk:
                            dk["flashcards"] = [
                                c for c in dk["flashcards"] if c.get("id") != del_id
                            ]
                    save_state(S)
                    st.session_state["fc_confirm_del"] = None
                    st.success("✅ Deleted!")
                    st.rerun()
            with dc2:
                if st.button("✖ Cancel", key="confirm_no"):
                    st.session_state["fc_confirm_del"] = None
                    st.rerun()

    # ── Edit form (shown above grid when active) ──
    edit_id = st.session_state.get("fc_edit_id")
    if edit_id:
        render_edit_form(edit_id)

    # ── Flashcard grid (2 columns) ──
    if cards_to_show:
        # Render in 2-column grid
        for row_start in range(0, len(cards_to_show), 2):
            col_left, col_right = st.columns(2)
            for col_offset, col_widget in enumerate([col_left, col_right]):
                card_idx = row_start + col_offset
                if card_idx < len(cards_to_show):
                    with col_widget:
                        render_flashcard(cards_to_show[card_idx], card_idx)
                        st.markdown("<div style='margin-bottom:12px'></div>",
                                    unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🃏</div>
            <p>No flashcards found.<br>Try a different search or add your first card!</p>
        </div>
        """, unsafe_allow_html=True)

    # Close the aura-root div
    st.markdown("</div>", unsafe_allow_html=True)
# ---------- NOTES TAB ----------
with tab_notes:

    st.subheader("📝 Notes")

    if "notes" not in S:
        S["notes"] = []

    note_title = st.text_input("Topic Title")

    note_content = st.text_area(
        "Notes",
        height=250
    )

    if st.button("💾 Save Note"):

        if note_title and note_content:

            S["notes"].append({
                "title": note_title,
                "content": note_content
            })

            save_state(S)

            st.success("✅ Note Saved")

            st.rerun()

    st.divider()

    st.markdown("## 📚 Saved Notes")

    if S["notes"]:

        for i, note in enumerate(S["notes"]):

            with st.expander(note["title"]):

                st.write(note["content"])

    else:
        st.info("No notes saved yet.")

