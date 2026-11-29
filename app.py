"""
Jazbaat – Emotion Prediction from Roman-Urdu Text and Speech
Machine Learning Fundamentals (AIC354) semester project – Ebbad Ur Rehman (FA24-BSE-032)
Instructor: Dr. Rao Muhammad Adeel Nawab – COMSATS University Islamabad, Lahore Campus

Models
  * Fine-tuned XLM-RoBERTa-base (main model), downloaded from the Hugging Face Hub
  * TF-IDF (word 1-2 + char 3-5 grams) + Logistic Regression (fast fallback)
Voice
  * Groq Whisper (speech -> Urdu text) + Groq LLM (Urdu script -> Roman Urdu)
"""
import html
import io
import json
import math
import os
import re
import time

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
MODEL_ID = os.environ.get("JAZBAAT_MODEL_ID", "Ebbad73/jazbaat-xlmr-roman-urdu-emotion")
TFIDF_FILE = "tfidf/jazbaat_tfidf_lr.joblib"
TFIDF_LOCAL = os.environ.get("JAZBAAT_TFIDF_PATH")
DATA_REPO, DATA_FILE = "Khubaib01/RUEmoCorp", "RUEmoCorpus.csv"
MAX_LEN, MAX_BULK, MAX_EXPLAIN_WORDS = 128, 500, 40

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
META = {
    "anger":    ("Anger",    "غصہ",   "😡", "#C47A6B"),
    "disgust":  ("Disgust",  "کراہت", "🤢", "#7A9E50"),
    "fear":     ("Fear",     "خوف",   "😨", "#7B62A8"),
    "happy":    ("Happy",    "خوشی",  "😄", "#D4A843"),
    "neutral":  ("Neutral",  "سادہ",  "😐", "#7E8FA6"),
    "sad":      ("Sad",      "اداسی", "😢", "#4B7FC0"),
    "surprise": ("Surprise", "حیرت",  "😲", "#C0527A"),
}
EXAMPLES = [
    "aaj mera result aya, main bohat khush hoon 😍",
    "dil bohat udaas hai, koi baat karne wala nahi",
    "tum hamesha late aate ho, mujhe sakht ghussa aa raha hai",
    "chhi kitna ganda khana tha, ulti aa gayi",
    "kal paper hai aur kuch yaad nahi, bohat dar lag raha hai",
    "kya?? sach mein usne job chhor di?",
    "kal subah 9 baje class hai",
]

# --------------------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------------------
STOP_WORDS = set("""
hai hain ho hon hun hoon tha thi the ka ki ke ko se mein me main mai par pe aur or ya to tou bhi
ye yeh wo woh is us iss uss isko usko jo ek hi ap aap hum tum kar karna kiya liye wala wali
a an the is are was were of to in on and
""".split())
EMOJI_MAP = {
    "😂": " emojilaugh ", "🤣": " emojilaugh ", "😊": " emojismile ", "🙂": " emojismile ",
    "😍": " emojilove ", "❤": " emojilove ", "♥": " emojilove ", "🥰": " emojilove ",
    "😭": " emojicry ", "😢": " emojicry ", "💔": " emojibroken ",
    "😡": " emojiangry ", "🤬": " emojiangry ", "😠": " emojiangry ",
    "🤢": " emojidisgust ", "🤮": " emojidisgust ",
    "😱": " emojifear ", "😨": " emojifear ", "😰": " emojifear ",
    "😮": " emojisurprise ", "😲": " emojisurprise ", "😳": " emojisurprise ",
}
LABEL_MAP = {"happy": "happy", "joy": "happy", "happiness": "happy", "sad": "sad", "sadness": "sad",
             "anger": "anger", "angry": "anger", "disgust": "disgust", "fear": "fear",
             "surprise": "surprise", "neutral": "neutral", "none": "neutral"}


def clean_text(text):
    text = str(text)
    for emo, word in EMOJI_MAP.items():
        text = text.replace(emo, word)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


def light_clean(text):
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"@\w+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the fine-tuned XLM-RoBERTa model…")
def load_transformer():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    order = [LABELS.index(model.config.id2label[i]) for i in range(len(LABELS))]
    return tokenizer, model, order


def _train_tfidf_fallback():
    from huggingface_hub import hf_hub_download
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import FeatureUnion, Pipeline
    df = pd.read_csv(hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset"))
    df = df.rename(columns={"message": "Comment", "emotion_label": "Emotion"})[["Comment", "Emotion"]]
    df["Emotion"] = df["Emotion"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    df = df.dropna().astype(str).drop_duplicates(subset=["Comment"])
    df["Clean"] = df["Comment"].apply(clean_text)
    df = df[df["Clean"].str.strip() != ""]
    train, _ = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Emotion"])
    pipe = Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30000, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    return pipe.fit(train["Clean"], train["Emotion"])


@st.cache_resource(show_spinner="Loading the TF-IDF model…")
def load_tfidf():
    try:
        if TFIDF_LOCAL:
            path = TFIDF_LOCAL
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(MODEL_ID, TFIDF_FILE)
        pipe = joblib.load(path)
        source = "saved pipeline"
    except Exception:
        pipe, source = _train_tfidf_fallback(), "retrained at start-up"
    order = [list(pipe.classes_).index(l) for l in LABELS]
    return pipe, order, source


def proba_transformer(texts, batch_size=32):
    import torch
    tokenizer, model, order = load_transformer()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer([light_clean(t) for t in texts[i:i + batch_size]], truncation=True,
                            max_length=MAX_LEN, padding=True, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1).float().numpy()
            reordered = np.zeros_like(probs)
            reordered[:, order] = probs
            out.append(reordered)
    return np.vstack(out)


def proba_tfidf(texts):
    pipe, order, _ = load_tfidf()
    return pipe.predict_proba([clean_text(t) for t in texts])[:, order]


MODELS = {
    "Fine-tuned XLM-RoBERTa": proba_transformer,
    "TF-IDF + Logistic Regression": proba_tfidf,
}


def explain(text, proba_fn):
    words = str(text).split()
    base = proba_fn([text])[0]
    pred = int(np.argmax(base))
    drops = {}
    if 1 < len(words) <= MAX_EXPLAIN_WORDS:
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        d = base[pred] - proba_fn(variants)[:, pred]
        drops = {i: float(x) for i, x in enumerate(d)}
    return base, pred, words, drops


# --------------------------------------------------------------------------------------
# Voice (Groq)
# --------------------------------------------------------------------------------------
def groq_key():
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return (key or os.environ.get("GROQ_API_KEY") or "").strip()


@st.cache_resource
def groq_client(key):
    from openai import OpenAI
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")


WHISPER_MODELS = ["whisper-large-v3-turbo", "whisper-large-v3"]
CHAT_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]


def transcribe(audio_bytes, filename):
    client, last = groq_client(groq_key()), None
    for m in WHISPER_MODELS:
        try:
            return client.audio.transcriptions.create(model=m, file=(filename, audio_bytes), language="ur").text.strip()
        except Exception as e:
            last = e
    raise RuntimeError(f"Speech recognition failed: {last}")


def to_roman_urdu(text):
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) > 0.7:
        return text
    client, last = groq_client(groq_key()), None
    for m in CHAT_MODELS:
        try:
            r = client.chat.completions.create(
                model=m, temperature=0, max_tokens=1024,
                messages=[{"role": "system", "content": "Transliterate the user's Urdu text into Roman Urdu, the way "
                           "Pakistanis type on WhatsApp (e.g. 'main bohat khush hoon'). Keep English words as they "
                           "are. Output ONLY the transliteration."},
                          {"role": "user", "content": text}])
            out = (r.choices[0].message.content or "").strip()
            if out:
                return out
        except Exception as e:
            last = e
    raise RuntimeError(f"Transliteration failed: {last}")


def intensity_label(conf_pct: int) -> str:
    """Map confidence % to a human-readable intensity word (SemEval Track B–inspired)."""
    if conf_pct >= 90: return "Intense"
    if conf_pct >= 75: return "Strong"
    if conf_pct >= 50: return "Moderate"
    return "Mild"


def get_ai_explanation(text: str, label: str, conf_pct: int, top_words: list) -> str | None:
    """
    Ask the Groq LLM to explain (in one sentence) why the model flagged this emotion.
    Returns None if Groq is unavailable or the call fails.
    """
    key = groq_key()
    if not key:
        return None
    try:
        client = groq_client(key)
        word_hint = f" Most influential words: {', '.join(top_words)}." if top_words else ""
        for m in CHAT_MODELS:
            try:
                r = client.chat.completions.create(
                    model=m, temperature=0.25, max_tokens=90,
                    messages=[
                        {"role": "system", "content": (
                            "You explain NLP emotion predictions for a Roman Urdu classifier. "
                            "Given a message and its detected emotion, write EXACTLY ONE sentence "
                            "(max 30 words) saying why those specific words signal that emotion. "
                            "Be direct and cite the actual words."
                        )},
                        {"role": "user", "content": (
                            f'Message: "{text}"\n'
                            f'Detected: {label} ({conf_pct}% confidence).{word_hint}\n'
                            f'One-sentence explanation:'
                        )},
                    ]
                )
                out = (r.choices[0].message.content or "").strip()
                if out:
                    return out
            except Exception:
                continue
    except Exception:
        pass
    return None


# --------------------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Jazbaat – Roman Urdu Emotion AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------
ss = st.session_state
ss.setdefault("feedback", [])
ss.setdefault("msg", "")
ss.setdefault("journal", [])          # session emotion history
ss.setdefault("journaled", set())     # dedupe: prevent double-log on re-render

# --------------------------------------------------------------------------------------
# Design System – Global CSS
# --------------------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;500;700&family=Baloo+2:wght@500;700;800&display=swap');

:root {
  --bg: #0D0E14;
  --ink: #E8E4DC;
  --slate: #9B9CB8;
  --accent: #D4915A;
  --sage: #68A89F;
  --surface: #14151D;
  --border: #1E2033;
  --muted: #565770;
  --radius-sm: 10px;
  --radius-md: 16px;
  --radius-lg: 22px;
}

/* ---- Streamlit chrome ---- */
html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg) !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  cursor: none !important;
  color-scheme: dark !important;
}
#MainMenu, header[data-testid="stHeader"], footer,
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stDeployButton { display: none !important; }
.main .block-container {
  max-width: 100% !important;
  padding: 0 !important;
  margin: 0 !important;
}
/* ---- Typography overrides ---- */
h1, h2, h3, h4 { font-family: 'Plus Jakarta Sans', sans-serif !important; color: var(--ink) !important; }
p, label, div, span { font-family: 'Plus Jakarta Sans', sans-serif; color: var(--ink); }
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { font-family: 'Plus Jakarta Sans', sans-serif !important; color: var(--ink) !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 0.95rem !important; color: var(--ink) !important; }
[data-testid="stSidebar"] h3 { font-size: 1rem !important; font-weight: 700 !important; }

/* ---- Streamlit app elements ---- */
.stTextArea textarea {
  background: var(--surface) !important;
  border: 1.5px solid var(--border) !important;
  border-radius: var(--radius-md) !important;
  font-family: 'Baloo 2', sans-serif !important;
  font-size: 1.05rem !important;
  color: var(--ink) !important;
  padding: 1rem !important;
  transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextArea textarea:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 3px rgba(212,145,90,0.15) !important;
  outline: none !important;
}
.stTextArea label { font-size: 0.82rem !important; font-weight: 600 !important; color: var(--muted) !important; letter-spacing: 0.06em !important; text-transform: uppercase !important; }
button[kind="primary"] {
  background: var(--accent) !important;
  border-radius: 10px !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 700 !important;
  font-size: 0.95rem !important;
  letter-spacing: 0.01em !important;
  border: none !important;
  transition: background 0.2s, transform 0.15s, box-shadow 0.2s !important;
}
button[kind="primary"]:hover {
  background: #C07A42 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(212,145,90,0.4) !important;
}
button[kind="secondary"] {
  border-radius: 10px !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
  border-color: var(--border) !important;
  color: var(--slate) !important;
  transition: all 0.2s !important;
  background: transparent !important;
}
button[kind="secondary"]:hover { border-color: var(--accent) !important; color: var(--accent) !important; }
.stTabs [data-baseweb="tab-list"] {
  gap: 4px !important;
  background: transparent !important;
  border-bottom: 1px solid var(--border) !important;
  padding: 0 !important;
  margin-bottom: 1.5rem !important;
}
.stTabs [data-baseweb="tab"] {
  border-radius: var(--radius-sm) var(--radius-sm) 0 0 !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.95rem !important;
  color: var(--slate) !important;
  background: transparent !important;
  padding: 0.65rem 1.3rem !important;
  transition: color 0.2s !important;
}
.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
  font-weight: 700 !important;
  background: transparent !important;
}
.stDataFrame { border-radius: var(--radius-md) !important; overflow: hidden !important; border: 1px solid var(--border) !important; background: var(--surface) !important; }
.stAlert { border-radius: var(--radius-md) !important; }
.stCaption { color: var(--muted) !important; font-size: 0.82rem !important; }
.stDownloadButton button { border-radius: 10px !important; font-family: 'Plus Jakarta Sans', sans-serif !important; }
.stToggle { accent-color: var(--accent) !important; }
.stSelectbox [data-baseweb="select"] > div { border-radius: var(--radius-md) !important; border-color: var(--border) !important; background: var(--surface) !important; }
.stMarkdown p { color: var(--slate) !important; }

/* ---- Custom cursor ---- */
* { cursor: none !important; }
#jz-cursor-dot {
  position: fixed; top: 0; left: 0;
  width: 6px; height: 6px;
  background: var(--accent);
  border-radius: 50%;
  pointer-events: none;
  z-index: 99999;
  will-change: transform;
  transform: translate3d(-20px, -20px, 0);
}
#jz-cursor-ring {
  position: fixed; top: 0; left: 0;
  width: 32px; height: 32px;
  border: 1px solid rgba(212,145,90,0.4);
  border-radius: 50%;
  pointer-events: none;
  z-index: 99998;
  will-change: transform;
  transform: translate3d(-30px, -30px, 0);
  transition: width 0.3s ease, height 0.3s ease, border-color 0.3s ease, background 0.3s ease;
}
#jz-cursor-ring.hovering {
  width: 50px; height: 50px;
  border-color: var(--accent);
  background: rgba(212,145,90,0.08);
}

/* ---- Scroll progress ---- */
#jz-progress {
  position: fixed; top: 0; left: 0;
  height: 2px; width: 0;
  background: linear-gradient(90deg, var(--accent), var(--sage));
  z-index: 99997;
  pointer-events: none;
}

/* ---- Splash ---- */
#jz-splash {
  position: fixed; inset: 0;
  background: #090A10;
  z-index: 99990;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.9rem;
  /* CSS fallback: always auto-dismiss after 3.2s regardless of JS */
  animation: splashExit 0.6s cubic-bezier(0.4,0,0.2,1) forwards 3.2s;
}
@keyframes splashExit {
  0%   { opacity: 1; transform: scale(1);    visibility: visible; }
  100% { opacity: 0; transform: scale(1.04); visibility: hidden;  pointer-events: none; }
}
#jz-splash-logo { width: 72px; height: 72px; }
#jz-splash-logo path {
  stroke-dasharray: 500;
  stroke-dashoffset: 500;
  animation: drawLogo 1.1s cubic-bezier(0.4,0,0.2,1) forwards 0.15s;
}
#jz-splash-logo circle {
  opacity: 0;
  animation: splashFade 0.3s ease forwards 0.9s;
}
@keyframes drawLogo { to { stroke-dashoffset: 0; } }
#jz-splash-word {
  font-family: 'Baloo 2', sans-serif;
  font-size: 2.4rem; font-weight: 800; color: #E8E4DC;
  opacity: 0; transform: translateY(12px);
  animation: splashUp 0.5s cubic-bezier(0.22,1,0.36,1) forwards 0.65s;
  letter-spacing: -0.02em;
}
#jz-splash-urdu {
  font-family: 'Noto Nastaliq Urdu', serif;
  font-size: 1.25rem; color: #D4915A;
  opacity: 0; direction: rtl;
  animation: splashFade 0.4s ease forwards 1.1s;
}
#jz-splash-dot {
  width: 5px; height: 5px; border-radius: 50%;
  background: var(--accent); opacity: 0;
  animation: splashFade 0.3s ease forwards 1.6s, dotLoop 1.1s ease-in-out 1.6s infinite alternate;
}
@keyframes splashUp { to { opacity: 1; transform: translateY(0); } }
@keyframes splashFade { to { opacity: 1; } }
@keyframes dotLoop { to { opacity: 0.2; transform: scale(0.65); } }

/* ---- Word reveal animation ---- */
@keyframes jzWordUp {
  from { opacity: 0; transform: translateY(28px); filter: blur(6px); }
  to   { opacity: 1; transform: translateY(0);    filter: blur(0);   }
}
.jz-wr {
  display: inline-block;
  animation: jzWordUp 0.65s cubic-bezier(0.22,1,0.36,1) both;
}
/* When splash is skipped (re-render) — show immediately */
.jz-instant .jz-wr, .jz-instant .jz-badge {
  animation: none !important;
  opacity: 1 !important;
  transform: none !important;
  filter: none !important;
}

/* ---- Hero ---- */
.jz-hero {
  min-height: 100vh;
  display: flex; flex-direction: column;
  align-items: center; justify-content: center;
  text-align: center;
  padding: 7rem 5vw 5rem;
  position: relative; overflow: hidden;
  background: var(--bg);
  --mouse-x: 50%; --mouse-y: 42%;
}
.jz-hero::before {
  content: '';
  position: absolute; inset: 0;
  background: radial-gradient(ellipse 60% 60% at var(--mouse-x) var(--mouse-y), rgba(212,145,90,0.07) 0%, transparent 65%);
  pointer-events: none;
  transition: background 0.3s ease;
}
.jz-noise {
  position: absolute; inset: 0; opacity: 0.04; pointer-events: none;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  background-size: 180px 180px;
}
/* Large faded Urdu background word */
.jz-hero-bg {
  position: absolute; inset: 0;
  display: flex; align-items: center; justify-content: center;
  font-family: 'Noto Nastaliq Urdu', serif;
  font-size: clamp(14rem, 28vw, 26rem);
  color: rgba(212,145,90,0.045);
  pointer-events: none; user-select: none;
  z-index: 0; line-height: 1;
  direction: rtl;
}
.jz-hero-content {
  position: relative; z-index: 1;
  max-width: 820px; width: 100%;
}
.jz-badge {
  display: inline-flex; align-items: center; gap: 0.5rem;
  background: rgba(212,145,90,0.1); color: var(--accent);
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em;
  text-transform: uppercase; padding: 0.4rem 0.9rem;
  border-radius: 6px; margin-bottom: 1.8rem;
  border: 1px solid rgba(212,145,90,0.22);
  animation: jzWordUp 0.65s cubic-bezier(0.22,1,0.36,1) both;
  animation-delay: 3.3s;
}
.jz-badge::before {
  content: ''; width: 5px; height: 5px;
  background: var(--accent); border-radius: 50%;
  animation: badgePulse 2.4s ease-in-out infinite;
}
@keyframes badgePulse {
  0%,100% { opacity:1; transform:scale(1); }
  50% { opacity:0.3; transform:scale(0.7); }
}
.jz-headline {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: clamp(3.2rem, 6vw, 6rem) !important;
  font-weight: 800 !important; line-height: 1.04 !important;
  color: var(--ink) !important; letter-spacing: -0.03em !important;
  margin: 0 0 0.9rem !important;
}
.jz-accent-word { color: var(--accent); }
.jz-urdu-line {
  font-family: 'Noto Nastaliq Urdu', serif;
  font-size: 1.5rem; color: var(--sage);
  line-height: 2.2; direction: rtl; margin: 0 0 1.1rem !important;
}
.jz-hero-body {
  font-size: 1.1rem; color: var(--slate);
  line-height: 1.75; max-width: 56ch; margin: 0 auto 2.4rem !important;
}
.jz-hero-ctas {
  display: flex; align-items: center; justify-content: center;
  flex-wrap: wrap; gap: 1rem;
}
.jz-cta {
  display: inline-flex; align-items: center; gap: 0.45rem;
  background: var(--accent); color: #0D0E14;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.95rem; font-weight: 800;
  padding: 0.9rem 2rem; border-radius: 10px;
  border: none; text-decoration: none;
  box-shadow: 0 4px 20px rgba(212,145,90,0.3);
  will-change: transform;
  transition: background 0.18s, box-shadow 0.18s, transform 0.18s;
  letter-spacing: 0.01em;
}
.jz-cta:hover {
  background: #E0A268;
  box-shadow: 0 8px 32px rgba(212,145,90,0.45);
  transform: translateY(-2px);
  color: #0D0E14; text-decoration: none;
}
.jz-secondary-link {
  display: inline-flex; align-items: center; gap: 0.3rem;
  color: var(--slate); font-size: 0.9rem; font-weight: 500;
  text-decoration: none;
  border-bottom: 1px solid rgba(155,156,184,0.3);
  padding-bottom: 1px;
  transition: color 0.2s, border-color 0.2s;
}
.jz-secondary-link:hover { color: var(--ink); border-bottom-color: var(--ink); text-decoration: none; }

/* ---- Floating emotion pills (ambient deco) ---- */
.jz-pill {
  position: absolute;
  font-family: 'Noto Nastaliq Urdu', serif; font-size: 0.95rem;
  color: var(--slate);
  background: rgba(30,32,51,0.7);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border);
  border-radius: 100px;
  padding: 0.3rem 0.85rem;
  pointer-events: none; opacity: 0.5;
  animation: floatPill ease-in-out infinite alternate;
  direction: rtl; white-space: nowrap; z-index: 0;
}
.jz-pill-1 { top: 8%;  left: 5%;  animation-duration: 7s;    animation-delay: 0s;    }
.jz-pill-2 { top: 18%; right: 7%; animation-duration: 9.5s;  animation-delay: -1.5s; }
.jz-pill-3 { bottom: 28%; left: 6%; animation-duration: 8.5s; animation-delay: -3.5s; }
.jz-pill-4 { bottom: 16%; right: 5%; animation-duration: 11s; animation-delay: -0.8s; }
.jz-pill-5 { top: 52%; left: 3%; animation-duration: 10.5s;  animation-delay: -5.5s; }
@keyframes floatPill {
  0%   { transform: translateY(0)    rotate(-1.2deg); }
  100% { transform: translateY(-16px) rotate(1.2deg); }
}

/* ---- Section base ---- */
.jz-section-wrap { padding: 6rem 5vw; }
.jz-section-inner { max-width: 1300px; margin: 0 auto; }
.jz-section-label {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--accent); margin-bottom: 0.6rem;
}
.jz-section-title {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: clamp(1.9rem, 3.2vw, 2.8rem) !important;
  font-weight: 800 !important; color: var(--ink) !important;
  letter-spacing: -0.02em !important; line-height: 1.1 !important;
  margin: 0 0 0.9rem !important;
}
.jz-section-sub {
  font-size: 1.03rem; color: var(--slate);
  line-height: 1.72; max-width: 54ch; margin: 0 0 2.8rem !important;
}

/* ---- How it works ---- */
.jz-steps {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.4rem;
}
.jz-step-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius-lg); padding: 2.1rem 1.9rem;
  position: relative; overflow: hidden;
  transition: box-shadow 0.3s ease, transform 0.3s ease, border-color 0.3s ease;
}
.jz-step-num {
  position: absolute; top: 1.4rem; right: 1.6rem;
  font-size: 4.2rem; font-weight: 800;
  color: var(--ink); opacity: 0.07; line-height: 1;
}
.jz-step-icon { font-size: 2.1rem; margin-bottom: 1.1rem; display: block; }
.jz-step-card h3 {
  font-size: 1.1rem !important; font-weight: 700 !important;
  color: var(--ink) !important; margin: 0 0 0.55rem !important;
}
.jz-step-card p { font-size: 0.93rem; color: var(--slate); line-height: 1.65; margin: 0 !important; }
.jz-step-accent {
  position: absolute; bottom: 0; left: 0; right: 0;
  height: 2px; background: linear-gradient(90deg, var(--accent), var(--sage));
  transform: scaleX(0); transform-origin: left; transition: transform 0.4s ease;
}
.jz-step-card:hover {
  box-shadow: 0 20px 50px rgba(0,0,0,0.4);
  transform: translateY(-3px);
  border-color: rgba(212,145,90,0.25);
}
.jz-step-card:hover .jz-step-accent { transform: scaleX(1); }

/* ---- Stats strip ---- */
.jz-stats-wrap {
  background: #090A10;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  padding: 4.5rem 5vw;
}
.jz-stats {
  display: grid; grid-template-columns: repeat(4, 1fr);
  gap: 2rem; max-width: 1300px; margin: 0 auto;
}
.jz-stat { text-align: center; display: flex; flex-direction: column; gap: 0.3rem; }
.jz-stat-num {
  font-family: 'Baloo 2', sans-serif;
  font-size: clamp(2.1rem, 3.2vw, 3rem);
  font-weight: 800; color: var(--ink); line-height: 1;
}
.jz-stat-label { font-size: 0.82rem; font-weight: 500; color: var(--muted); letter-spacing: 0.03em; }
.jz-stat-urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 0.9rem; color: var(--sage); opacity: 0.7; direction: rtl; line-height: 1.9; }

/* ---- App section ---- */
.jz-app-divider {
  display: flex; align-items: center; gap: 1.4rem;
  padding: 5rem 5vw 1rem; max-width: 1300px; margin: 0 auto;
}
.jz-divider-line { flex: 1; height: 1px; background: var(--border); }
.jz-divider-label { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
#jz-app-section { padding: 0 5vw 6rem; max-width: 1300px; margin: 0 auto; }
.jz-app-header { margin-bottom: 2rem; padding-top: 2rem; }
.jz-app-title {
  font-family: 'Baloo 2', sans-serif;
  font-size: clamp(1.5rem, 2.3vw, 2rem);
  font-weight: 800; color: var(--ink);
  display: flex; align-items: baseline; gap: 0.75rem; flex-wrap: wrap;
}
.jz-app-title-urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.3rem; color: var(--slate); line-height: 1.6; }
.jz-app-sub { font-size: 0.95rem; color: var(--slate); line-height: 1.65; margin-top: 0.4rem; }

/* ---- Result section ---- */
.jz-result-section { animation: resultIn 0.45s cubic-bezier(0.22,1,0.36,1); margin-top: 1.5rem; }
@keyframes resultIn { from { opacity:0; transform:translateY(20px); } to { opacity:1; transform:translateY(0); } }
.jz-result-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 1.2rem; }

/* Redesigned emotion hero card */
.jz-emo-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 2rem;
  position: relative; overflow: hidden;
}
.jz-emo-card::before {
  content: '';
  position: absolute; top: 0; left: 0; right: 0; height: 3px;
  background: var(--jz-emo-color, var(--accent));
}
.jz-emo-card-top {
  display: flex; align-items: center; justify-content: space-between; margin-bottom: 1.4rem;
}
.jz-emo-info { display: flex; align-items: center; gap: 1.1rem; }
.jz-emo-face {
  font-size: 3.5rem; line-height: 1; flex-shrink: 0;
  filter: drop-shadow(0 4px 12px rgba(0,0,0,0.12));
}
.jz-emo-text { display: flex; flex-direction: column; gap: 0.15rem; }
.jz-emo-name { font-size: 2rem; font-weight: 800; color: var(--ink); line-height: 1; letter-spacing: -0.02em; }
.jz-emo-urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.1rem; color: var(--slate); line-height: 1.9; direction: rtl; }
.jz-emo-card-meta { font-size: 0.75rem; color: var(--muted); font-weight: 500; border-top: 1px solid var(--border); padding-top: 0.9rem; letter-spacing: 0.01em; }
.jz-ring-wrap { position: relative; width: 100px; height: 100px; flex-shrink: 0; }
.jz-ring { width: 100px; height: 100px; transform: rotate(-90deg); }
.jz-ring-track { fill: none; stroke: var(--border); stroke-width: 7; }
.jz-ring-fill {
  fill: none; stroke-width: 7; stroke-linecap: round;
  animation: jzRingIn 1.1s cubic-bezier(0.4,0,0.2,1) 0.25s both;
}
@keyframes jzRingIn {
  from { stroke-dashoffset: var(--jz-circ); }
  to   { stroke-dashoffset: var(--jz-offset); }
}
.jz-ring-label {
  position: absolute; inset: 0;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem; font-weight: 800; color: var(--ink);
}
.jz-bubble-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 1.5rem 1.7rem; margin-top: 1rem;
}
.jz-bubble-title { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-bottom: 0.8rem; }
.jz-bubble-text { font-family: 'Baloo 2', sans-serif; font-size: 1.05rem; line-height: 2.2; color: var(--ink); word-break: break-word; }
.jz-word { padding: 0.1rem 0.22rem; border-radius: 5px; }
.jz-word--hi { transition: background 0.3s; }
.jz-bubble-note { font-size: 0.8rem; color: var(--muted); margin-top: 0.8rem; line-height: 1.55; }
.jz-bars-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 16px; padding: 1.8rem;
}
.jz-bars-title { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); margin-bottom: 1.3rem; }
.jz-bars { display: flex; flex-direction: column; gap: 0.75rem; }
.jz-bar-row { display: grid; grid-template-columns: 100px 1fr 42px; align-items: center; gap: 0.7rem; }
.jz-bar-row--active .jz-bar-en { font-weight: 700; color: var(--ink) !important; }
.jz-bar-row--active .jz-bar-track { background: rgba(0,0,0,0.06); }
.jz-bar-label { display: flex; align-items: center; gap: 0.4rem; overflow: hidden; min-width: 0; }
.jz-bar-em { font-size: 1rem; flex-shrink: 0; }
.jz-bar-en { font-size: 0.82rem; color: var(--slate); font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.jz-bar-track { height: 10px; background: var(--border); border-radius: 4px; overflow: hidden; }
.jz-bar-fill {
  height: 100%; border-radius: 4px;
  transform-origin: left; transform: scaleX(0);
  animation: jzBarGrow 0.75s cubic-bezier(0.22,1,0.36,1) both;
}
@keyframes jzBarGrow {
  from { transform: scaleX(0); }
  to   { transform: scaleX(1); }
}
.jz-bar-pct { font-size: 0.78rem; color: var(--slate); font-weight: 700; text-align: right; min-width: 36px; }

/* ---- Footer ---- */
.jz-footer {
  background: #090A10; border-top: 1px solid var(--border);
  padding: 2.5rem 5vw; text-align: center;
  display: flex; flex-direction: column; gap: 0.4rem;
}
.jz-footer-brand { font-family: 'Baloo 2', sans-serif; font-size: 1.1rem; font-weight: 800; color: var(--ink); }
.jz-footer-brand span { color: var(--accent); }
.jz-footer-meta { font-size: 0.82rem; color: var(--muted); line-height: 1.6; }
.jz-footer-links { display: flex; gap: 1.2rem; justify-content: center; margin-top: 0.4rem; }
.jz-footer-links a { font-size: 0.82rem; color: var(--slate); text-decoration: none; font-weight: 500; transition: color 0.2s; }
.jz-footer-links a:hover { color: var(--accent); }

/* ---- Scroll Animation System ----
   .jz-anim is added to <body> by JS once it's ready.
   Without JS: everything stays fully visible (safe fallback).
   With JS: elements start hidden, then get .jz-in when they scroll into view.
   ---------------------------------------------------------------- */

/* Step cards */
.jz-anim .jz-step-card {
  opacity: 0;
  transform: translateY(38px);
  transition: opacity 0.6s cubic-bezier(0.22,1,0.36,1), transform 0.6s cubic-bezier(0.22,1,0.36,1);
}
.jz-anim .jz-step-card:nth-child(2) { transition-delay: 0.14s; }
.jz-anim .jz-step-card:nth-child(3) { transition-delay: 0.28s; }
.jz-anim .jz-step-card.jz-in { opacity: 1; transform: translateY(0); }

/* Stats strip */
.jz-anim .jz-stat {
  opacity: 0;
  transform: translateY(22px);
  transition: opacity 0.5s cubic-bezier(0.22,1,0.36,1), transform 0.5s cubic-bezier(0.22,1,0.36,1);
}
.jz-anim .jz-stat:nth-child(2) { transition-delay: 0.1s; }
.jz-anim .jz-stat:nth-child(3) { transition-delay: 0.2s; }
.jz-anim .jz-stat:nth-child(4) { transition-delay: 0.3s; }
.jz-anim .jz-stat.jz-in { opacity: 1; transform: translateY(0); }

/* Section text reveal */
.jz-anim .jz-reveal {
  opacity: 0;
  transform: translateY(16px);
  transition: opacity 0.5s cubic-bezier(0.22,1,0.36,1), transform 0.5s cubic-bezier(0.22,1,0.36,1);
}
.jz-anim .jz-reveal.jz-in { opacity: 1; transform: translateY(0); }

/* App header */
.jz-anim .jz-app-header {
  opacity: 0;
  transform: translateY(22px);
  transition: opacity 0.6s cubic-bezier(0.22,1,0.36,1), transform 0.6s cubic-bezier(0.22,1,0.36,1);
}
.jz-anim .jz-app-header.jz-in { opacity: 1; transform: translateY(0); }

/* Stats counter pulse on appear */
@keyframes jzStatPop {
  0%   { transform: scale(0.88); }
  60%  { transform: scale(1.06); }
  100% { transform: scale(1); }
}
.jz-stat.jz-in .jz-stat-num { animation: jzStatPop 0.55s cubic-bezier(0.34,1.56,0.64,1) forwards; }

/* Section divider slide-in */
@keyframes jzDividerIn {
  from { opacity: 0; transform: scaleX(0); }
  to   { opacity: 1; transform: scaleX(1); }
}
.jz-anim .jz-divider-line {
  transform-origin: center;
  animation: none;
}
.jz-anim .jz-reveal-divider {
  opacity: 0;
  transition: opacity 0.6s ease, transform 0.6s ease;
  transform: translateY(10px);
}
.jz-anim .jz-reveal-divider.jz-in { opacity: 1; transform: translateY(0); }

/* Smooth scroll globally */
html { scroll-behavior: smooth; }

/* ---- Responsive ---- */
@media (max-width: 1024px) {
  .jz-steps { grid-template-columns: 1fr; gap: 1rem; }
  .jz-stats { grid-template-columns: repeat(2, 1fr); }
  .jz-result-grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .jz-hero { padding: 5rem 1.5rem 3rem; }
  .jz-hero-bg { font-size: 10rem; }
  .jz-pill-2, .jz-pill-4 { display: none; }
  .jz-section-wrap { padding: 4rem 1.5rem; }
  .jz-stats-wrap { padding: 3rem 1.5rem; }
  .jz-stats { grid-template-columns: 1fr 1fr; gap: 1.5rem; }
  #jz-app-section { padding: 0 1.5rem 4rem; }
}

/* ---- Intensity badge (shown below emotion name) ---- */
.jz-intensity {
  font-size: 0.65rem; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--muted); margin: 0.1rem 0 0;
}

/* ---- AI explanation card ---- */
.jz-ai-explain {
  background: linear-gradient(135deg, rgba(212,145,90,0.07), rgba(104,168,159,0.04));
  border: 1px solid rgba(212,145,90,0.22);
  border-radius: var(--radius-md);
  padding: 1.1rem 1.5rem; margin-top: 0.9rem;
}
.jz-ai-label {
  font-size: 0.65rem; font-weight: 700; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--accent); margin-bottom: 0.5rem;
}
.jz-ai-text {
  font-size: 0.95rem; color: var(--slate); line-height: 1.65;
}

/* ---- Session journal ---- */
.jz-journal { display: flex; flex-direction: column; gap: 0.55rem; margin: 0.5rem 0 1rem; }
.jz-journal-entry {
  display: grid;
  grid-template-columns: 2.4rem 1fr 3.2rem 3.2rem;
  align-items: center; gap: 0.8rem;
  background: var(--surface); border: 1px solid var(--border);
  border-left-width: 3px;
  border-radius: var(--radius-sm); padding: 0.65rem 1rem;
}
.jz-journal-face { font-size: 1.45rem; line-height: 1; text-align: center; }
.jz-journal-name { font-size: 0.82rem; font-weight: 700; line-height: 1.25; }
.jz-journal-text {
  font-size: 0.77rem; color: var(--muted); margin-top: 0.1rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.jz-journal-conf { font-size: 0.82rem; font-weight: 700; color: var(--slate); text-align: right; }
.jz-journal-time { font-size: 0.72rem; color: var(--muted); text-align: right; }
</style>
"""

# --------------------------------------------------------------------------------------
# Landing page HTML
# --------------------------------------------------------------------------------------
LANDING_HTML = """
<div id="jz-cursor-dot"></div>
<div id="jz-cursor-ring"></div>
<div id="jz-progress"></div>

<div id="jz-splash">
  <svg id="jz-splash-logo" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M12 20C12 14.477 16.477 10 22 10H50C55.523 10 60 14.477 60 20V40C60 45.523 55.523 50 50 50H38L28 62V50H22C16.477 50 12 45.523 12 40V20Z"
          stroke="#D4915A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="27" cy="30" r="3.2" fill="#D4915A"/>
    <circle cx="36" cy="30" r="3.2" fill="#D4915A"/>
    <circle cx="45" cy="30" r="3.2" fill="#D4915A"/>
  </svg>
  <div id="jz-splash-word">Jazbaat</div>
  <div id="jz-splash-urdu">جذبات</div>
  <div id="jz-splash-dot"></div>
</div>

<section class="jz-hero">
  <div class="jz-noise"></div>
  <div class="jz-hero-bg">جذبات</div>

  <div class="jz-pill jz-pill-1">غصہ</div>
  <div class="jz-pill jz-pill-2">خوف</div>
  <div class="jz-pill jz-pill-3">محبت</div>
  <div class="jz-pill jz-pill-4">حیرت</div>
  <div class="jz-pill jz-pill-5">اداسی</div>

  <div class="jz-hero-content" id="jz-hero-content">
    <div class="jz-badge">Roman Urdu &middot; 7 Emotions &middot; 96.6% Accurate</div>
    <h1 class="jz-headline">
      <span class="jz-wr" style="animation-delay:3.45s">Jazbaat</span>
      <span class="jz-wr jz-accent-word" style="animation-delay:3.6s">reads</span><br>
      <span class="jz-wr" style="animation-delay:3.75s">every</span>
      <span class="jz-wr" style="animation-delay:3.9s">emotion</span>
    </h1>
    <p class="jz-urdu-line jz-wr" style="animation-delay:4.1s">الفاظ کے پیچھے چھپے جذبات</p>
    <p class="jz-hero-body jz-wr" style="animation-delay:4.25s">Type in Roman Urdu — the way you text on WhatsApp — and discover the emotion hiding in your words. Powered by a fine-tuned XLM-RoBERTa model trained on 28K messages.</p>
    <div class="jz-hero-ctas jz-wr" style="animation-delay:4.4s">
      <button class="jz-cta" onclick="document.getElementById('jz-app-section').scrollIntoView({behavior:'smooth'})">
        Try Jazbaat &rarr;
      </button>
      <a class="jz-secondary-link" href="https://github.com/ebbad-dev/jazbaat" target="_blank">View on GitHub &#8599;</a>
    </div>
  </div>
</section>

<div class="jz-section-wrap" style="background:var(--bg);">
  <div class="jz-section-inner">
    <div class="jz-section-label jz-reveal">The process</div>
    <h2 class="jz-section-title jz-reveal">How it works</h2>
    <p class="jz-section-sub jz-reveal">From a WhatsApp-style message to a full emotion breakdown in under a second.</p>
    <div class="jz-steps">
      <div class="jz-step-card" data-tilt data-tilt-max="5" data-tilt-speed="600" data-tilt-glare="false">
        <div class="jz-step-num">01</div>
        <span class="jz-step-icon">✍️</span>
        <h3>Type in Roman Urdu</h3>
        <p>Write exactly how you text — no keyboard switch needed. Mixed English words, emojis, all fine.</p>
        <div class="jz-step-accent"></div>
      </div>
      <div class="jz-step-card" data-tilt data-tilt-max="5" data-tilt-speed="600" data-tilt-glare="false">
        <div class="jz-step-num">02</div>
        <span class="jz-step-icon">🧠</span>
        <h3>XLM-RoBERTa reads it</h3>
        <p>Fine-tuned on 28,000 human-annotated Roman Urdu messages. Understands slang, emojis, mixed text.</p>
        <div class="jz-step-accent"></div>
      </div>
      <div class="jz-step-card" data-tilt data-tilt-max="5" data-tilt-speed="600" data-tilt-glare="false">
        <div class="jz-step-num">03</div>
        <span class="jz-step-icon">💡</span>
        <h3>See the emotion + why</h3>
        <p>Get the predicted emotion, confidence score, and word-level explainability — which words gave it away.</p>
        <div class="jz-step-accent"></div>
      </div>
    </div>
  </div>
</div>

<div class="jz-stats-wrap">
  <div class="jz-stats">
    <div class="jz-stat">
      <span class="jz-stat-num" data-count="7">7</span>
      <span class="jz-stat-label">Emotions Detected</span>
      <span class="jz-stat-urdu">جذبات</span>
    </div>
    <div class="jz-stat">
      <span class="jz-stat-num" data-count="96.6" data-suffix="%">96.6%</span>
      <span class="jz-stat-label">Test Accuracy</span>
      <span class="jz-stat-urdu">درستگی</span>
    </div>
    <div class="jz-stat">
      <span class="jz-stat-num" data-count="28" data-suffix="K">28K</span>
      <span class="jz-stat-label">Training Messages</span>
      <span class="jz-stat-urdu">پیغامات</span>
    </div>
    <div class="jz-stat">
      <span class="jz-stat-num" style="font-size:1.6rem;letter-spacing:-0.01em;">Roman</span>
      <span class="jz-stat-label">Urdu Native Model</span>
      <span class="jz-stat-urdu">رومن اردو</span>
    </div>
  </div>
</div>

<div style="max-width:1300px;margin:0 auto;">
  <div class="jz-app-divider jz-reveal-divider">
    <div class="jz-divider-line"></div>
    <div class="jz-divider-label">Try it yourself</div>
    <div class="jz-divider-line"></div>
  </div>
</div>
"""

# --------------------------------------------------------------------------------------
# JS Initialisation via components.v1.html (creates a real iframe — scripts execute)
# All DOM access uses window.parent.document to reach the main Streamlit page.
# --------------------------------------------------------------------------------------
INIT_JS = """
<script>
/*
 * This script runs inside a st.components.v1.html() iframe.
 * window.parent gives access to the real Streamlit page DOM.
 * pd  = parent document
 * ps  = parent sessionStorage
 * pw  = parent window
 */
(function() {
  var pw = window.parent;
  var pd = pw.document;
  var ps = pw.sessionStorage;

  /* =========================================================
     PHASE 1 — Splash & hero (no CDN needed, runs every render)
     ========================================================= */
  function dismissSplash() {
    var splash = pd.getElementById('jz-splash');
    if (!splash) { revealHero(0); return; }
    // Always show splash — sessionStorage flag only suppresses it within the same
    // Streamlit re-render cycle (widget interaction), not on fresh page loads.
    var alreadySeen = ps.getItem('_jz_s') === pw.location.href;
    if (alreadySeen) {
      // Streamlit re-render (not a fresh load) — skip splash
      splash.style.cssText = 'display:none!important';
      revealHero(0);
    } else {
      ps.setItem('_jz_s', pw.location.href);
      // CSS animation auto-dismisses at 3.2s; JS also drives it
      setTimeout(function() {
        splash.style.transition = 'opacity 0.52s ease, transform 0.52s ease';
        splash.style.opacity = '0';
        splash.style.transform = 'scale(1.03)';
        setTimeout(function() {
          splash.style.cssText = 'display:none!important';
        }, 540);
      }, 3000);
      revealHero(3200);
    }
  }

  function revealHero(delay) {
    var hc = pd.getElementById('jz-hero-content');
    if (!hc) return;
    if (delay === 0) {
      // Re-render: skip word animations, show everything instantly
      hc.classList.add('jz-instant');
    }
    // Word animations handle themselves via CSS animation-delay
    // No JS animation needed for the splash case
  }

  dismissSplash();

  /* =========================================================
     PHASE 2 — CDN enhancements (once per page load)
     ========================================================= */
  if (pw._jzInited) return;
  pw._jzInited = true;

  function loadScript(src, cb) {
    var s = pd.createElement('script');
    s.src = src;
    s.onload = cb || function(){};
    s.onerror = function(){ if (cb) cb(); };
    pd.head.appendChild(s);
  }

  loadScript('https://cdn.jsdelivr.net/npm/lenis@1.1.14/dist/lenis.min.js', function() {
    initEnhancements();
  });

  function initEnhancements() {
    // ---- Custom cursor ----
    var dot  = pd.getElementById('jz-cursor-dot');
    var ring = pd.getElementById('jz-cursor-ring');
    if (dot && ring) {
      var mx = -100, my = -100, rx = -100, ry = -100;
      pd.addEventListener('mousemove', function(e) {
        mx = e.clientX; my = e.clientY;
        dot.style.transform = 'translate3d(' + (mx-4) + 'px,' + (my-4) + 'px,0)';
      });
      function lerp(a,b,n){ return a+(b-a)*n; }
      function animCursor() {
        rx = lerp(rx, mx, 0.11); ry = lerp(ry, my, 0.11);
        ring.style.transform = 'translate3d(' + (rx-18) + 'px,' + (ry-18) + 'px,0)';
        pw.requestAnimationFrame(animCursor);
      }
      animCursor();
      pd.addEventListener('mouseover', function(e) {
        if (e.target && e.target.closest && e.target.closest('a,button,.jz-cta,[data-tilt],.stButton'))
          ring.classList.add('hovering');
      });
      pd.addEventListener('mouseout', function(e) {
        if (e.target && e.target.closest && e.target.closest('a,button,.jz-cta,[data-tilt],.stButton'))
          ring.classList.remove('hovering');
      });
    }

    // ---- Mouse-reactive hero gradient ----
    var hero = pd.querySelector('.jz-hero');
    if (hero) {
      pd.addEventListener('mousemove', function(e) {
        hero.style.setProperty('--mouse-x', (e.clientX/pw.innerWidth*100).toFixed(1)+'%');
        hero.style.setProperty('--mouse-y', (e.clientY/pw.innerHeight*100).toFixed(1)+'%');
      });
    }

    // ---- Magnetic CTA ----
    var cta = pd.querySelector('.jz-cta');
    if (cta) {
      cta.addEventListener('mousemove', function(e) {
        var r = cta.getBoundingClientRect();
        cta.style.transition = 'transform 0.09s ease,background 0.2s,box-shadow 0.2s';
        cta.style.transform = 'translate3d('+((e.clientX-(r.left+r.width/2))*0.26)+'px,'+((e.clientY-(r.top+r.height/2))*0.26)+'px,0)';
      });
      cta.addEventListener('mouseleave', function() {
        cta.style.transition = 'transform 0.48s cubic-bezier(0.34,1.56,0.64,1),background 0.2s,box-shadow 0.2s';
        cta.style.transform = 'translate3d(0,0,0)';
      });
    }

    // ---- Lenis smooth scroll ----
    var Lenis = pw.Lenis;
    if (Lenis) {
      var lenis = new Lenis({ duration:1.25, easing:function(t){ return 1-Math.pow(1-t,4); } });
      function raf(t){ lenis.raf(t); pw.requestAnimationFrame(raf); }
      pw.requestAnimationFrame(raf);
    }

    // ---- IntersectionObserver scroll animations ----
    // (Replaces GSAP ScrollTrigger which can't track Streamlit's scroll container)
    // CSS adds opacity:0 + translateY via .jz-anim class; .jz-in class reveals them.
    pd.body.classList.add('jz-anim');

    var io = new pw.IntersectionObserver(function(entries) {
      entries.forEach(function(e) {
        if (e.isIntersecting) {
          e.target.classList.add('jz-in');
          io.unobserve(e.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -30px 0px' });

    pd.querySelectorAll(
      '.jz-step-card, .jz-stat, .jz-app-header, .jz-reveal, .jz-reveal-divider'
    ).forEach(function(el) { io.observe(el); });

    // ---- Counter animation (triggered when stat nums enter viewport) ----
    var counterIO = new pw.IntersectionObserver(function(entries) {
      entries.forEach(function(e) {
        if (!e.isIntersecting) return;
        var el = e.target;
        var target = parseFloat(el.getAttribute('data-count'));
        var suffix = el.getAttribute('data-suffix') || '';
        var isDecimal = target % 1 !== 0, dur = 1600, startT = null;
        function countUp(ts) {
          if (!startT) startT = ts;
          var prog = Math.min((ts - startT) / dur, 1);
          var eased = 1 - Math.pow(1 - prog, 3);
          el.textContent = (isDecimal ? (eased * target).toFixed(1) : Math.floor(eased * target)) + suffix;
          if (prog < 1) pw.requestAnimationFrame(countUp);
        }
        pw.requestAnimationFrame(countUp);
        counterIO.unobserve(el);
      });
    }, { threshold: 0.4 });
    pd.querySelectorAll('.jz-stat-num[data-count]').forEach(function(el) {
      counterIO.observe(el);
    });

    // ---- Scroll progress bar (find Streamlit's real scroll container) ----
    var pb = pd.getElementById('jz-progress');
    if (pb) {
      var scrollEl = (function() {
        var candidates = [
          pd.querySelector('.main'),
          pd.querySelector('[data-testid="stMain"]'),
          pd.querySelector('[data-testid="block-container"]'),
          pd.documentElement
        ];
        for (var i = 0; i < candidates.length; i++) {
          var c = candidates[i];
          if (c && c.scrollHeight > c.clientHeight) return c;
        }
        return pw;
      })();
      (scrollEl === pw ? pw : scrollEl).addEventListener('scroll', function() {
        var top = scrollEl === pw ? pw.scrollY : scrollEl.scrollTop;
        var total = scrollEl === pw
          ? pd.documentElement.scrollHeight - pw.innerHeight
          : scrollEl.scrollHeight - scrollEl.clientHeight;
        if (total > 0) pb.style.width = (top / total * 100) + '%';
      });
    }
  }
})();
</script>
"""

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div style="padding:1rem 0 0.5rem;"><span style="font-family:\'Baloo 2\',sans-serif;font-size:1.3rem;font-weight:800;color:#E8E4DC;">Jaz<span style=\'color:#D4915A\'>baat</span></span></div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.82rem;color:#565770;margin:0 0 1rem;">Roman Urdu Emotion AI</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<p style="font-size:0.82rem;font-weight:700;color:#565770;letter-spacing:0.06em;text-transform:uppercase;margin:0 0 0.5rem;">Model</p>', unsafe_allow_html=True)
    model_name = st.radio(
        "Prediction model", list(MODELS), index=0, label_visibility="collapsed",
        captions=["Best accuracy (96.6%)", "Fast backup (91.9%)"]
    )
    st.divider()
    st.markdown('<p style="font-size:0.82rem;font-weight:700;color:#565770;letter-spacing:0.06em;text-transform:uppercase;margin:0 0 0.5rem;">Feedback</p>', unsafe_allow_html=True)
    feedback_slot = st.container()
    st.divider()
    st.markdown(
        '<p style="font-size:0.78rem;color:#565770;line-height:1.6;">'
        'ML Fundamentals (AIC354)<br>COMSATS Lahore<br>'
        '<strong style="color:#9B9CB8;">Ebbad Ur Rehman</strong> (FA24-BSE-032)<br>'
        'Dr. Rao Muhammad Adeel Nawab</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="font-size:0.78rem;color:#565770;margin-top:0.4rem;">'
        f'<a href="https://huggingface.co/{MODEL_ID}" target="_blank" style="color:#D4915A;text-decoration:none;">'
        f'Model on Hugging Face &#8599;</a> &nbsp;·&nbsp; '
        f'<a href="https://jazbaat.streamlit.app/" target="_blank" style="color:#D4915A;text-decoration:none;">'
        f'Live App &#8599;</a></p>',
        unsafe_allow_html=True
    )


def get_proba_fn():
    if model_name == "Fine-tuned XLM-RoBERTa":
        try:
            load_transformer()
            return proba_transformer, model_name
        except Exception as e:
            st.warning(f"Transformer failed to load ({type(e).__name__}), using TF-IDF instead.")
    return proba_tfidf, "TF-IDF + Logistic Regression"


# --------------------------------------------------------------------------------------
# New result renderer
# --------------------------------------------------------------------------------------
def render_result(text, key_prefix):
    proba_fn, used = get_proba_fn()
    start = time.time()
    with st.spinner("Reading the emotion…"):
        base, pred, words, drops = explain(text, proba_fn)
    elapsed = time.time() - start
    label = LABELS[pred]
    name, urdu_name, face, colour = META[label]
    conf_pct = int(base[pred] * 100)
    prefix = intensity_label(conf_pct)   # e.g. "Intense", "Strong", "Moderate", "Mild"

    # SVG ring
    radius = 40
    circ = 2 * math.pi * radius
    offset = circ * (1 - base[pred])

    # Probability bars HTML
    bars_html = ""
    for i, l in enumerate(LABELS):
        en, ur, em, col = META[l]
        pct = int(base[i] * 100)
        active_cls = " jz-bar-row--active" if l == label else ""
        # Width set directly — CSS scaleX animation handles the grow effect.
        # No JS needed; st.markdown strips <script> tags anyway.
        bars_html += (
            f'<div class="jz-bar-row{active_cls}">'
            f'<div class="jz-bar-label">'
            f'<span class="jz-bar-em">{em}</span>'
            f'<span class="jz-bar-en">{en}</span>'
            f'</div>'
            f'<div class="jz-bar-track">'
            f'<div class="jz-bar-fill"'
            f' style="background:{col};width:{pct}%;animation-delay:{i*0.07:.2f}s;"></div>'
            f'</div>'
            f'<span class="jz-bar-pct">{pct}%</span>'
            f'</div>'
        )

    # Word highlight spans
    top_drop = max(drops.values()) if drops else 0
    spans = []
    for i, w in enumerate(words):
        d = drops.get(i, 0)
        if top_drop > 0 and d > 0.02:
            alpha = int(40 + 115 * min(1.0, d / top_drop))
            spans.append(
                f'<span class="jz-word jz-word--hi" style="background:{colour}{alpha:02x}" '
                f'title="Removing this word drops confidence by {d:.0%}">{html.escape(w)}</span>'
            )
        else:
            spans.append(f'<span class="jz-word">{html.escape(w)}</span>')

    result_html = f"""
<div class="jz-result-section" id="jz-res-{key_prefix}">
  <div class="jz-result-grid">
    <div>
      <div class="jz-emo-card" style="--jz-emo-color:{colour};">
        <div class="jz-emo-card-top">
          <div class="jz-emo-info">
            <div class="jz-emo-face">{face}</div>
            <div class="jz-emo-text">
              <div class="jz-emo-name">{name}</div>
              <div class="jz-intensity">{prefix}</div>
              <div class="jz-emo-urdu">{urdu_name}</div>
            </div>
          </div>
          <div class="jz-ring-wrap">
            <svg class="jz-ring" viewBox="0 0 100 100">
              <circle class="jz-ring-track" cx="50" cy="50" r="{radius}"/>
              <circle class="jz-ring-fill" cx="50" cy="50" r="{radius}"
                      stroke="{colour}"
                      stroke-dasharray="{circ:.2f}"
                      stroke-dashoffset="{circ:.2f}"
                      style="--jz-circ:{circ:.2f};--jz-offset:{offset:.2f};"/>
            </svg>
            <div class="jz-ring-label">{conf_pct}%</div>
          </div>
        </div>
        <div class="jz-emo-card-meta">
          {used} &nbsp;&middot;&nbsp; {elapsed * 1000:.0f}&thinsp;ms
        </div>
      </div>
      <div class="jz-bubble-card">
        <div class="jz-bubble-title">Word spotlight</div>
        <div class="jz-bubble-text">{" ".join(spans)}</div>
        <div class="jz-bubble-note">Highlighted words drove the prediction — hover to see how much each word moved the confidence.</div>
      </div>
    </div>
    <div>
      <div class="jz-bars-card">
        <div class="jz-bars-title">All emotion scores</div>
        <div class="jz-bars">{bars_html}</div>
      </div>
    </div>
  </div>
</div>
"""
    st.markdown(result_html, unsafe_allow_html=True)

    # ---- Session journal (deduplicated by text to avoid re-render duplicates) ----
    _jkey = text[:100]
    if _jkey not in ss.journaled:
        ss.journal.append({
            "face": face, "name": name, "urdu": urdu_name,
            "conf": conf_pct, "prefix": prefix, "colour": colour,
            "text": text[:72] + ("…" if len(text) > 72 else ""),
            "ts": time.strftime("%H:%M"),
        })
        ss.journaled.add(_jkey)

    # ---- AI explanation (cached per text+label to avoid re-calling on re-render) ----
    if groq_key():
        _exp_key = f"_jz_exp_{hash(text + label)}"
        if _exp_key not in ss:
            top_words = [
                words[i]
                for i, d in sorted(drops.items(), key=lambda x: -x[1])[:5]
                if d > 0.02
            ]
            with st.spinner("Getting AI explanation…"):
                ss[_exp_key] = get_ai_explanation(text, label, conf_pct, top_words)
        ai_exp = ss.get(_exp_key)
        if ai_exp:
            st.markdown(
                f'<div class="jz-ai-explain">'
                f'<div class="jz-ai-label">✦ AI explains — why {name}?</div>'
                f'<div class="jz-ai-text">{html.escape(ai_exp)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Feedback
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("👍 Correct", key=f"{key_prefix}_ok"):
        ss.feedback.append({"message": text, "predicted": label, "correct": label, "model": used})
        st.toast("Thanks – saved as correct.")
    wrong = c2.toggle("👎 Wrong", key=f"{key_prefix}_wrong")
    if wrong:
        right_label = c3.selectbox(
            "What is the right emotion?", LABELS,
            key=f"{key_prefix}_fix",
            format_func=lambda l: f"{META[l][2]} {META[l][0]}"
        )
        if c3.button("Save correction", key=f"{key_prefix}_save"):
            ss.feedback.append({"message": text, "predicted": label, "correct": right_label, "model": used})
            st.toast("Thanks – correction saved.")


# --------------------------------------------------------------------------------------
# Inject CSS + Landing page HTML
# --------------------------------------------------------------------------------------
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
# Strip blank lines from LANDING_HTML so Streamlit's markdown parser never
# sees "blank line + 4-space indent" (which it mis-reads as a code block).
import re as _re
st.markdown(_re.sub(r'\n[ \t]*\n', '\n', LANDING_HTML), unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# App section anchor + header
# --------------------------------------------------------------------------------------
st.markdown(
    '<div id="jz-app-section" style="scroll-margin-top:1rem;">'
    '<div class="jz-app-header">'
    '<div class="jz-app-title">Jazbaat <span class="jz-app-title-urdu">جذبات</span></div>'
    '<div class="jz-app-sub">Type or speak in Roman Urdu — the way you text on WhatsApp — and see the emotion, the confidence, and which words gave it away.</div>'
    '</div>',
    unsafe_allow_html=True
)

# --------------------------------------------------------------------------------------
# App tabs
# --------------------------------------------------------------------------------------
ss.setdefault("typed_text", None)
ss.setdefault("voice", None)

tab_type, tab_voice, tab_bulk, tab_about = st.tabs(["✍️  Type", "🎙️  Speak", "📋  Many messages", "ℹ️  How it works"])

# ---- Type ----
with tab_type:
    def use_example(t):
        ss.msg = t
        ss.typed_go = True

    st.write("**Try an example:**")
    cols = st.columns(4)
    for i, ex in enumerate(EXAMPLES):
        label_text = ex if len(ex) < 34 else ex[:32] + "…"
        cols[i % 4].button(label_text, key=f"ex{i}", on_click=use_example, args=(ex,), use_container_width=True)

    text = st.text_area(
        "Your message in Roman Urdu", key="msg", height=100,
        placeholder="e.g. yaar aaj bohat bura din tha, kuch acha nahi hua"
    )
    go = st.button("Detect emotion", type="primary")
    if (go or ss.pop("typed_go", False)) and text.strip():
        ss.typed_text = text.strip()
    elif go:
        st.info("Write a message first, or pick an example above.")
    if ss.get("typed_text"):
        render_result(ss.typed_text, "typed")

# ---- Speak ----
with tab_voice:
    if not groq_key():
        st.info("Voice input needs a Groq API key. Add `GROQ_API_KEY` in Secrets on Streamlit Cloud (Settings → Secrets). Typing still works without it.")
    else:
        st.write("Record a short sentence in Urdu (or upload a WhatsApp voice note). Whisper transcribes it, an LLM converts it to Roman Urdu, and Jazbaat reads the emotion.")
        audio = st.audio_input("Record") if hasattr(st, "audio_input") else None
        upload = st.file_uploader("…or upload an audio file", type=["wav", "mp3", "m4a", "ogg", "opus", "webm", "flac"])
        source = audio or upload
        if source is not None and st.button("Detect emotion from voice", type="primary"):
            try:
                with st.spinner("Listening…"):
                    raw = transcribe(source.getvalue(), getattr(source, "name", None) or "voice.wav")
                with st.spinner("Converting to Roman Urdu…"):
                    roman = to_roman_urdu(raw)
                ss.voice = {"raw": raw, "roman": roman}
            except Exception as e:
                st.error(f"{e}. Check the Groq key and try a shorter clip, or type in the Type tab.")
        if ss.get("voice"):
            st.markdown(
                f'<div style="background:var(--surface);border:1px solid var(--border);border-radius:var(--radius-md);padding:1rem 1.4rem;margin:0.5rem 0;">'
                f'<div style="font-size:0.72rem;font-weight:700;color:var(--muted);letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.5rem;">Whisper heard</div>'
                f'<div style="font-family:\'Noto Nastaliq Urdu\',serif;font-size:1.4rem;line-height:2.1;direction:rtl;text-align:right;">{html.escape(ss.voice["raw"])}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
            st.markdown(
                f'<div style="font-size:0.9rem;color:var(--slate);margin:0.4rem 0 0.8rem;">'
                f'<strong>Roman Urdu:</strong> {html.escape(ss.voice["roman"])}</div>',
                unsafe_allow_html=True
            )
            render_result(ss.voice["roman"], "voice")

# ---- Many messages ----
with tab_bulk:
    st.write(f"Paste up to {MAX_BULK} messages — one per line — or upload a CSV. Great for analysing a WhatsApp group export, YouTube comments, or customer feedback.")
    pasted = st.text_area("Messages (one per line)", height=160, key="bulk_text")
    csv_file = st.file_uploader("…or upload a CSV file", type=["csv"], key="bulk_csv")
    messages = [l.strip() for l in pasted.split("\n") if l.strip()]
    if csv_file is not None:
        cdf = pd.read_csv(csv_file)
        col = st.selectbox("Column with the messages", list(cdf.columns))
        messages = cdf[col].dropna().astype(str).tolist()
    if st.button("Analyse all", type="primary", disabled=not messages):
        proba_fn, used = get_proba_fn()
        msgs = messages[:MAX_BULK]
        with st.spinner(f"Reading {len(msgs)} messages…"):
            P = proba_fn(msgs)
        ss.bulk = pd.DataFrame({
            "Message": msgs,
            "Emotion": [META[LABELS[i]][0] for i in P.argmax(1)],
            "Urdu": [META[LABELS[i]][1] for i in P.argmax(1)],
            "Confidence": P.max(1).round(3),
        })
        ss.bulk_model = used
    if ss.get("bulk") is not None:
        res = ss.bulk
        counts = (res["Emotion"].value_counts()
                  .reindex([META[l][0] for l in LABELS], fill_value=0)
                  .reset_index())
        counts.columns = ["Emotion", "Messages"]
        counts["colour"] = [META[l][3] for l in LABELS]
        counts["Share"] = counts["Messages"] / counts["Messages"].sum()
        top = counts.sort_values("Messages", ascending=False).iloc[0]
        st.markdown(
            f'<p style="font-size:1rem;color:var(--ink);margin:0 0 1rem;">'
            f'<strong>{len(res)} messages</strong> — most common emotion: '
            f'<strong style="color:var(--accent);">{top["Emotion"]}</strong> ({top["Share"]:.0%}). '
            f'Model: {ss.bulk_model}.</p>',
            unsafe_allow_html=True
        )
        chart = (
            alt.Chart(counts)
            .mark_bar(cornerRadiusEnd=6, height=22)
            .encode(
                x=alt.X("Messages:Q", title="Messages"),
                y=alt.Y("Emotion:N", sort=None, title=None, axis=alt.Axis(labelFontSize=13)),
                color=alt.Color("colour:N", scale=None),
                tooltip=["Emotion", "Messages", alt.Tooltip("Share:Q", format=".0%")],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(res, use_container_width=True, hide_index=True)
        st.download_button(
            "Download results (CSV)",
            res.to_csv(index=False).encode(),
            "jazbaat_results.csv", "text/csv"
        )

# ---- How it works ----
with tab_about:
    st.markdown("""
**The problem.** Most Pakistanis write Urdu online in English letters, with no fixed spelling and mixed with
English (*khush / khushh / khuch*). Emotion models trained on English cannot read it.

**The data.** RUEmoCorp (2026), 28,002 human-annotated Roman-Urdu messages in 7 emotions — 27,914 after removing
duplicates and empty messages, split 80 / 10 / 10 (stratified) into training, validation and testing sets.

**What was compared** (same test data for every model):
""")
    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    if os.path.exists(results_path):
        R = json.load(open(results_path, encoding="utf-8"))
        st.dataframe(pd.DataFrame(R["table"]), use_container_width=True, hide_index=True)
        if R.get("note"):
            st.caption(R["note"])
    st.markdown("""
**How the app works.** Typed text goes straight to the model. Speech is transcribed by Whisper (Groq API); because
Whisper writes Urdu in Urdu script, an LLM converts it to Roman Urdu first. The highlighted words come from a
*leave-one-word-out* test: each word is removed in turn, and the words whose removal lowers the predicted emotion's
probability the most are highlighted.

**Limits.** The test messages were labelled by the same team that labelled the training data (agreement between
annotators: Fleiss' κ = 0.66), so accuracy on other people's messages will be lower. Sarcasm and the line between
anger and disgust are the hardest cases.

**Demo.** Live app at [jazbaat.streamlit.app](https://jazbaat.streamlit.app/) — Model at
[Hugging Face](https://huggingface.co/Ebbad73/jazbaat-xlmr-roman-urdu-emotion)
""")

# --------------------------------------------------------------------------------------
# Session journal
# --------------------------------------------------------------------------------------
if ss.get("journal"):
    n = len(ss.journal)
    with st.expander(f"📊 Session journal — {n} prediction{'s' if n > 1 else ''}", expanded=False):
        # Most recent first, capped at last 10
        recent = ss.journal[-10:][::-1]
        entries_html = '<div class="jz-journal">'
        for entry in recent:
            entries_html += (
                f'<div class="jz-journal-entry" style="border-left-color:{entry["colour"]};">'
                f'<div class="jz-journal-face">{entry["face"]}</div>'
                f'<div>'
                f'<div class="jz-journal-name" style="color:{entry["colour"]};">'
                f'{entry["prefix"]} {entry["name"]}</div>'
                f'<div class="jz-journal-text">{html.escape(entry["text"])}</div>'
                f'</div>'
                f'<div class="jz-journal-conf">{entry["conf"]}%</div>'
                f'<div class="jz-journal-time">{entry["ts"]}</div>'
                f'</div>'
            )
        entries_html += '</div>'
        st.markdown(entries_html, unsafe_allow_html=True)

        # Distribution chart (only worth showing when there are ≥ 2 predictions)
        if n >= 2:
            jdf = pd.DataFrame([{"Emotion": e["name"], "colour": e["colour"]} for e in ss.journal])
            counts = jdf.groupby(["Emotion", "colour"]).size().reset_index(name="Count")
            chart = (
                alt.Chart(counts)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    x=alt.X("Count:Q", title="Predictions", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Emotion:N", sort="-x", title=None),
                    color=alt.Color("colour:N", scale=None),
                    tooltip=["Emotion", "Count"],
                )
                .properties(
                    height=min(220, 36 * len(counts) + 60),
                    title=alt.TitleParams(
                        "Emotion distribution this session",
                        color="#9B9CB8", fontSize=13, fontWeight=600,
                    ),
                )
                .configure_view(strokeOpacity=0)
                .configure_axis(
                    labelColor="#9B9CB8", titleColor="#565770",
                    gridColor="#1E2033", domainColor="#1E2033",
                )
            )
            st.altair_chart(chart, use_container_width=True)

        if st.button("Clear journal", key="clear_journal"):
            ss.journal.clear()
            ss.journaled.clear()
            st.rerun()

# Close the app section div
st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Footer
# --------------------------------------------------------------------------------------
st.markdown("""
<div class="jz-footer">
  <div class="jz-footer-brand">Jaz<span>baat</span> &nbsp;·&nbsp; <span style="font-family:'Noto Nastaliq Urdu',serif;font-size:1rem;font-weight:400;color:#9B9AAA;">جذبات</span></div>
  <div class="jz-footer-meta">Machine Learning Fundamentals (AIC354) · COMSATS University Islamabad, Lahore Campus<br>Ebbad Ur Rehman (FA24-BSE-032) · Instructor: Dr. Rao Muhammad Adeel Nawab</div>
  <div class="jz-footer-links">
    <a href="https://jazbaat.streamlit.app/" target="_blank">Live App</a>
    <a href="https://huggingface.co/Ebbad73/jazbaat-xlmr-roman-urdu-emotion" target="_blank">Hugging Face Model</a>
    <a href="https://github.com/ebbad-dev/jazbaat" target="_blank">GitHub</a>
  </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# JS init (injected after all HTML is in the DOM)
# --------------------------------------------------------------------------------------
st.components.v1.html(INIT_JS, height=0)

# --------------------------------------------------------------------------------------
# Sidebar feedback summary
# --------------------------------------------------------------------------------------
with feedback_slot:
    st.write(f"{len(ss.feedback)} prediction(s) rated this session.")
    if ss.feedback:
        st.download_button(
            "Download feedback (CSV)",
            pd.DataFrame(ss.feedback).to_csv(index=False).encode(),
            "jazbaat_feedback.csv", "text/csv"
        )
