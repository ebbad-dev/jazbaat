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

# --------------------------------------------------------------------------------------
# Design System – Global CSS
# --------------------------------------------------------------------------------------
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Noto+Nastaliq+Urdu:wght@400;500;700&family=Baloo+2:wght@500;700;800&display=swap');

:root {
  --bg: #F8F5F0;
  --ink: #1E1C2E;
  --slate: #6E7889;
  --accent: #A0695F;
  --sage: #6B8F8A;
  --surface: #FFFFFF;
  --border: #E8E4DD;
  --muted: #9B9AAA;
  --radius-sm: 12px;
  --radius-md: 20px;
  --radius-lg: 28px;
}

/* ---- Streamlit chrome ---- */
html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg) !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  cursor: none !important;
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
p, label, div, span { font-family: 'Plus Jakarta Sans', sans-serif; }
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { font-family: 'Plus Jakarta Sans', sans-serif !important; }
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
  box-shadow: 0 0 0 3px rgba(160,105,95,0.12) !important;
  outline: none !important;
}
.stTextArea label { font-size: 0.82rem !important; font-weight: 600 !important; color: var(--muted) !important; letter-spacing: 0.06em !important; text-transform: uppercase !important; }
button[kind="primary"] {
  background: var(--accent) !important;
  border-radius: 100px !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 700 !important;
  font-size: 0.95rem !important;
  letter-spacing: 0.01em !important;
  border: none !important;
  transition: background 0.2s, transform 0.15s, box-shadow 0.2s !important;
}
button[kind="primary"]:hover {
  background: #8B5A51 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(160,105,95,0.35) !important;
}
button[kind="secondary"] {
  border-radius: 100px !important;
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
  border-color: var(--border) !important;
  color: var(--slate) !important;
  transition: all 0.2s !important;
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
  padding: 0.65rem 1.3rem !important;
  transition: color 0.2s !important;
}
.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
  font-weight: 700 !important;
}
.stDataFrame { border-radius: var(--radius-md) !important; overflow: hidden !important; border: 1px solid var(--border) !important; }
.stAlert { border-radius: var(--radius-md) !important; }
.stCaption { color: var(--muted) !important; font-size: 0.82rem !important; }
.stDownloadButton button { border-radius: 100px !important; font-family: 'Plus Jakarta Sans', sans-serif !important; }
.stToggle { accent-color: var(--accent) !important; }
.stSelectbox [data-baseweb="select"] > div { border-radius: var(--radius-md) !important; border-color: var(--border) !important; }

/* ---- Custom cursor ---- */
* { cursor: none !important; }
#jz-cursor-dot {
  position: fixed; top: 0; left: 0;
  width: 8px; height: 8px;
  background: var(--accent);
  border-radius: 50%;
  pointer-events: none;
  z-index: 99999;
  will-change: transform;
  transform: translate3d(-20px, -20px, 0);
}
#jz-cursor-ring {
  position: fixed; top: 0; left: 0;
  width: 36px; height: 36px;
  border: 1.5px solid rgba(160,105,95,0.55);
  border-radius: 50%;
  pointer-events: none;
  z-index: 99998;
  will-change: transform;
  transform: translate3d(-30px, -30px, 0);
  transition: width 0.3s ease, height 0.3s ease, border-color 0.3s ease, background 0.3s ease;
}
#jz-cursor-ring.hovering {
  width: 54px; height: 54px;
  border-color: var(--accent);
  background: rgba(160,105,95,0.07);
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
  background: var(--bg);
  z-index: 99990;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.9rem;
  /* CSS fallback: always auto-dismiss after 3.2s regardless of JS */
  animation: splashExit 0.52s cubic-bezier(0.4,0,0.2,1) forwards 3.2s;
}
@keyframes splashExit {
  0%   { opacity: 1; transform: scale(1);    visibility: visible; }
  100% { opacity: 0; transform: scale(1.03); visibility: hidden;  pointer-events: none; }
}
#jz-splash-logo { width: 68px; height: 68px; }
#jz-splash-logo path {
  stroke-dasharray: 500;
  stroke-dashoffset: 500;
  animation: drawLogo 1.1s cubic-bezier(0.4,0,0.2,1) forwards 0.15s;
}
@keyframes drawLogo { to { stroke-dashoffset: 0; } }
#jz-splash-word {
  font-family: 'Baloo 2', sans-serif;
  font-size: 2.2rem; font-weight: 800; color: var(--ink);
  opacity: 0; transform: translateY(10px);
  animation: splashUp 0.45s ease forwards 0.65s;
}
#jz-splash-urdu {
  font-family: 'Noto Nastaliq Urdu', serif;
  font-size: 1.25rem; color: var(--slate);
  opacity: 0; direction: rtl;
  animation: splashFade 0.4s ease forwards 1.05s;
}
#jz-splash-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--accent); opacity: 0;
  animation: splashFade 0.3s ease forwards 1.5s, dotLoop 1s ease-in-out 1.5s infinite alternate;
}
@keyframes splashUp { to { opacity: 1; transform: translateY(0); } }
@keyframes splashFade { to { opacity: 1; } }
@keyframes dotLoop { to { opacity: 0.25; transform: scale(0.7); } }

/* ---- Hero ---- */
.jz-hero {
  min-height: 100vh;
  display: flex; align-items: center;
  padding: 7rem 5vw 5rem;
  position: relative; overflow: hidden;
  background: var(--bg);
  --mouse-x: 50%; --mouse-y: 42%;
}
.jz-hero::before {
  content: '';
  position: absolute; inset: 0;
  background: radial-gradient(ellipse 55% 55% at var(--mouse-x) var(--mouse-y), rgba(160,105,95,0.08) 0%, transparent 70%);
  pointer-events: none;
  transition: background 0.25s ease;
}
.jz-noise {
  position: absolute; inset: 0; opacity: 0.028; pointer-events: none;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
  background-size: 180px 180px;
}
.jz-hero-inner {
  display: grid; grid-template-columns: 1fr 1fr;
  gap: 4rem; align-items: center;
  max-width: 1300px; margin: 0 auto; width: 100%;
}
.jz-hero-content { opacity: 1; transform: translateY(0); }
.jz-badge {
  display: inline-flex; align-items: center; gap: 0.45rem;
  background: rgba(160,105,95,0.09); color: var(--accent);
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
  text-transform: uppercase; padding: 0.38rem 0.75rem;
  border-radius: 6px; margin-bottom: 1.6rem;
  border: 1px solid rgba(160,105,95,0.18);
}
.jz-badge::before {
  content: ''; width: 6px; height: 6px;
  background: var(--accent); border-radius: 50%;
  animation: badgePulse 2.2s ease-in-out infinite;
}
@keyframes badgePulse {
  0%,100% { opacity:1; transform:scale(1); }
  50% { opacity:0.35; transform:scale(0.75); }
}
.jz-headline {
  font-family: 'Plus Jakarta Sans', sans-serif !important;
  font-size: clamp(2.9rem, 5.2vw, 5rem) !important;
  font-weight: 800 !important; line-height: 1.08 !important;
  color: var(--ink) !important; letter-spacing: -0.025em !important;
  margin: 0 0 0.7rem !important;
}
.jz-scramble { color: var(--accent); }
.jz-urdu-line {
  font-family: 'Noto Nastaliq Urdu', serif;
  font-size: 1.45rem; color: var(--sage);
  line-height: 2.1; direction: rtl; margin: 0 0 1rem !important;
}
.jz-hero-body {
  font-size: 1.08rem; color: var(--slate);
  line-height: 1.72; max-width: 48ch; margin: 0 0 2.2rem !important;
}
.jz-cta {
  display: inline-flex; align-items: center; gap: 0.4rem;
  background: var(--ink); color: #fff;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.95rem; font-weight: 700;
  padding: 0.85rem 1.8rem; border-radius: 10px;
  border: none; text-decoration: none;
  box-shadow: 0 2px 12px rgba(30,28,46,0.22);
  will-change: transform;
  transition: background 0.18s, box-shadow 0.18s, transform 0.18s;
  letter-spacing: 0.01em;
}
.jz-cta:hover {
  background: #2d2b40;
  box-shadow: 0 6px 24px rgba(30,28,46,0.3);
  transform: translateY(-1px);
  color:#fff; text-decoration:none;
}
.jz-secondary-link {
  display: inline-flex; align-items: center; gap: 0.3rem;
  color: var(--slate); font-size: 0.88rem; font-weight: 500;
  margin-left: 1.4rem; text-decoration: none;
  border-bottom: 1px solid transparent;
  transition: color 0.2s, border-color 0.2s;
}
.jz-secondary-link:hover { color: var(--ink); border-bottom-color: var(--ink); text-decoration:none; }

/* ---- Hero Visual ---- */
.jz-hero-visual {
  position: relative; display: flex;
  justify-content: center; align-items: center;
  opacity: 1; transform: translateX(0);
}
.jz-tilt-card {
  position: relative; width: 400px; height: 490px;
  transform-style: preserve-3d;
  border-radius: var(--radius-lg);
  transform: perspective(1200px);
  flex-shrink: 0;
}
.jz-card-bg-blob {
  position: absolute; inset: 24px;
  border-radius: var(--radius-lg);
  background: linear-gradient(135deg, rgba(160,105,95,0.28) 0%, rgba(107,143,138,0.22) 100%);
  filter: blur(32px);
  transform: translateZ(-18px) scale(0.98);
}
.jz-card-phone {
  position: absolute; inset: 0;
  background: var(--surface);
  border-radius: var(--radius-lg);
  border: 1px solid rgba(232,228,221,0.8);
  overflow: hidden;
  box-shadow: 0 24px 64px rgba(30,28,46,0.13), 0 4px 16px rgba(30,28,46,0.06);
  transform: translateZ(0);
  padding: 2rem 1.8rem;
  display: flex; flex-direction: column; gap: 1rem;
}
.jz-phone-title {
  font-family: 'Baloo 2', sans-serif;
  font-size: 1.45rem; font-weight: 800; color: var(--ink);
}
.jz-phone-title span { color: var(--accent); }
.jz-phone-label {
  font-size: 0.72rem; font-weight: 700; color: var(--muted);
  letter-spacing: 0.08em; text-transform: uppercase;
}
.jz-phone-input-box {
  background: var(--bg); border: 1.5px solid var(--border);
  border-radius: var(--radius-md); padding: 0.9rem 1rem;
  font-family: 'Baloo 2', sans-serif; font-size: 0.98rem;
  color: var(--ink); line-height: 1.65;
}
.jz-phone-detect-btn {
  background: var(--ink); color: #fff;
  border: none; border-radius: 8px;
  padding: 0.55rem 1.1rem;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.85rem; font-weight: 600;
  align-self: flex-start;
  box-shadow: 0 2px 8px rgba(30,28,46,0.2);
  display: inline-block;
}
.jz-card-floating {
  position: absolute; bottom: -1.8rem; right: -1.8rem;
  background: var(--surface); border-radius: var(--radius-md);
  padding: 1.1rem 1.4rem;
  box-shadow: 0 14px 40px rgba(30,28,46,0.15);
  border: 1px solid var(--border);
  transform: translateZ(42px);
  min-width: 170px; display: flex; flex-direction: column; gap: 0.25rem;
  z-index: 10;
}
.jz-floating-emoji { font-size: 1.9rem; line-height: 1; }
.jz-floating-name { font-size: 1rem; font-weight: 800; color: var(--ink); line-height: 1.1; }
.jz-floating-urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 1rem; color: var(--sage); direction: rtl; line-height: 1.8; }
.jz-floating-conf { font-size: 0.75rem; color: var(--muted); font-weight: 500; }
.jz-floating-track {
  height: 4px; background: var(--border);
  border-radius: 100px; overflow: hidden; margin-top: 0.4rem;
}
.jz-floating-fill { height: 100%; background: linear-gradient(90deg, #D4A843, #E8C06A); border-radius: 100px; width: 94%; }

/* ---- Floating emotion pills ---- */
.jz-pill {
  position: absolute;
  font-family: 'Noto Nastaliq Urdu', serif; font-size: 1.05rem;
  color: var(--ink);
  background: rgba(255,255,255,0.72);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(232,228,221,0.8);
  border-radius: 100px;
  padding: 0.38rem 0.95rem;
  pointer-events: none; opacity: 0.65;
  animation: floatPill ease-in-out infinite alternate;
  direction: rtl; white-space: nowrap;
}
.jz-pill-1 { top: 6%; left: -4%; animation-duration: 7s; animation-delay: 0s; }
.jz-pill-2 { top: 20%; right: -7%; animation-duration: 9.5s; animation-delay: -1.5s; }
.jz-pill-3 { bottom: 32%; left: -5%; animation-duration: 8.5s; animation-delay: -3.5s; }
.jz-pill-4 { bottom: 14%; right: -3%; animation-duration: 11s; animation-delay: -0.8s; }
.jz-pill-5 { top: 50%; left: -2%; animation-duration: 10.5s; animation-delay: -5.5s; }
@keyframes floatPill {
  0% { transform: translateY(0) rotate(-1.5deg); }
  100% { transform: translateY(-18px) rotate(1.5deg); }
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
  transform-style: preserve-3d;
  transition: box-shadow 0.3s ease;
}
.jz-step-card:hover { box-shadow: 0 20px 50px rgba(30,28,46,0.09); }
.jz-step-num {
  position: absolute; top: 1.4rem; right: 1.6rem;
  font-size: 4.2rem; font-weight: 800;
  color: var(--ink); opacity: 0.045; line-height: 1;
}
.jz-step-icon { font-size: 2.1rem; margin-bottom: 1.1rem; display: block; }
.jz-step-card h3 {
  font-size: 1.1rem !important; font-weight: 700 !important;
  color: var(--ink) !important; margin: 0 0 0.55rem !important;
}
.jz-step-card p { font-size: 0.93rem; color: var(--slate); line-height: 1.65; margin: 0 !important; }
.jz-step-accent {
  position: absolute; bottom: 0; left: 0; right: 0;
  height: 3px; background: linear-gradient(90deg, var(--accent), var(--sage));
  transform: scaleX(0); transform-origin: left; transition: transform 0.4s ease;
}
.jz-step-card:hover .jz-step-accent { transform: scaleX(1); }

/* ---- Stats strip ---- */
.jz-stats-wrap { background: var(--ink); padding: 4.5rem 5vw; }
.jz-stats {
  display: grid; grid-template-columns: repeat(4, 1fr);
  gap: 2rem; max-width: 1300px; margin: 0 auto;
}
.jz-stat { text-align: center; display: flex; flex-direction: column; gap: 0.3rem; }
.jz-stat-num {
  font-family: 'Baloo 2', sans-serif;
  font-size: clamp(2.1rem, 3.2vw, 3rem);
  font-weight: 800; color: #fff; line-height: 1;
}
.jz-stat-label { font-size: 0.82rem; font-weight: 500; color: rgba(255,255,255,0.46); letter-spacing: 0.03em; }
.jz-stat-urdu { font-family: 'Noto Nastaliq Urdu', serif; font-size: 0.9rem; color: rgba(107,143,138,0.75); direction: rtl; line-height: 1.9; }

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
  background: var(--surface); border-top: 1px solid var(--border);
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

/* Step card hover — extra glow */
.jz-step-card {
  transition: box-shadow 0.3s ease, transform 0.3s ease !important;
}
.jz-step-card:hover {
  box-shadow: 0 20px 50px rgba(160,105,95,0.13), 0 4px 16px rgba(30,28,46,0.07) !important;
  transform: translateY(-3px) !important;
}

/* Smooth scroll globally */
html { scroll-behavior: smooth; }

/* ---- Responsive ---- */
@media (max-width: 1024px) {
  .jz-hero-inner { grid-template-columns: 1fr; }
  .jz-hero-visual { display: none; }
  .jz-steps { grid-template-columns: 1fr; gap: 1rem; }
  .jz-stats { grid-template-columns: repeat(2, 1fr); }
  .jz-result-grid { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .jz-hero { padding: 5rem 1.5rem 3rem; }
  .jz-section-wrap { padding: 4rem 1.5rem; }
  .jz-stats-wrap { padding: 3rem 1.5rem; }
  .jz-stats { grid-template-columns: 1fr 1fr; gap: 1.5rem; }
  #jz-app-section { padding: 0 1.5rem 4rem; }
  .jz-tilt-card { width: 320px; height: 400px; }
}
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
          stroke="#A0695F" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="27" cy="30" r="3.2" fill="#A0695F"/>
    <circle cx="36" cy="30" r="3.2" fill="#A0695F"/>
    <circle cx="45" cy="30" r="3.2" fill="#A0695F"/>
  </svg>
  <div id="jz-splash-word">Jazbaat</div>
  <div id="jz-splash-urdu">جذبات</div>
  <div id="jz-splash-dot"></div>
</div>

<section class="jz-hero">
  <div class="jz-noise"></div>
  <div class="jz-hero-inner">

    <div class="jz-hero-content">
      <div class="jz-badge">Roman Urdu &middot; 7 Emotions &middot; 96.6% Accurate</div>
      <h1 class="jz-headline">
        <span class="jz-scramble" data-text="Jazbaat">Jazbaat</span><br>
        reads every<br>emotion
      </h1>
      <p class="jz-urdu-line">الفاظ کے پیچھے چھپے جذبات</p>
      <p class="jz-hero-body">Type in Roman Urdu — the way you text on WhatsApp — and discover the emotion hiding in your words. Powered by a fine-tuned XLM-RoBERTa model trained on 28K messages.</p>
      <div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.6rem;">
        <button class="jz-cta" onclick="document.getElementById('jz-app-section').scrollIntoView({behavior:'smooth'})">
          Try Jazbaat &rarr;
        </button>
        <a class="jz-secondary-link" href="https://github.com/ebbad-dev/jazbaat" target="_blank">View on GitHub &#8599;</a>
      </div>
    </div>

    <div class="jz-hero-visual">
      <div class="jz-pill jz-pill-1">غصہ</div>
      <div class="jz-pill jz-pill-2">خوف</div>
      <div class="jz-pill jz-pill-3">محبت</div>
      <div class="jz-pill jz-pill-4">حیرت</div>
      <div class="jz-pill jz-pill-5">اداسی</div>

      <div class="jz-tilt-card" data-tilt data-tilt-max="10" data-tilt-speed="420"
           data-tilt-glare="true" data-tilt-max-glare="0.1" data-tilt-scale="1.02">
        <div class="jz-card-bg-blob"></div>
        <div class="jz-card-phone">
          <div class="jz-phone-title">Jaz<span>baat</span></div>
          <div class="jz-phone-label">Roman Urdu Input</div>
          <div class="jz-phone-input-box">yaar aaj bohat khush hoon, result bohat acha aya 😄</div>
          <div class="jz-phone-detect-btn">Detect Emotion</div>
        </div>
        <div class="jz-card-floating">
          <div class="jz-floating-emoji">😄</div>
          <div class="jz-floating-name">Happy</div>
          <div class="jz-floating-urdu">خوشی</div>
          <div class="jz-floating-conf">94.2% confident</div>
          <div class="jz-floating-track"><div class="jz-floating-fill"></div></div>
        </div>
      </div>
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
    setTimeout(function() {
      var hc = pd.querySelector('.jz-hero-content');
      var hv = pd.querySelector('.jz-hero-visual');
      if (hc) {
        hc.style.transition = 'opacity 0.75s ease, transform 0.75s ease';
        hc.style.opacity = '1'; hc.style.transform = 'translateY(0)';
      }
      if (hv) {
        setTimeout(function() {
          hv.style.transition = 'opacity 0.75s ease, transform 0.75s ease';
          hv.style.opacity = '1'; hv.style.transform = 'translateX(0)';
        }, 150);
      }
    }, delay);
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

  loadScript('https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/gsap.min.js', function() {
    loadScript('https://cdnjs.cloudflare.com/ajax/libs/gsap/3.12.5/ScrollTrigger.min.js', function() {
      loadScript('https://unpkg.com/vanilla-tilt@1.8.1/dist/vanilla-tilt.min.js', function() {
        loadScript('https://cdn.jsdelivr.net/npm/lenis@1.1.14/dist/lenis.min.js', function() {
          initEnhancements();
        });
      });
    });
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

    // ---- Text scramble ----
    var scrambleEl = pd.querySelector('.jz-scramble');
    if (scrambleEl) {
      var orig  = scrambleEl.getAttribute('data-text') || scrambleEl.textContent;
      var chars = 'ABCDEFGHJKMNPQRSTVWXYZabcdefghjkmnpqrstvwxyz';
      var frame = 0, total = 30;
      function doScramble() {
        if (frame >= total) { scrambleEl.textContent = orig; return; }
        var prog = frame / total, rev = Math.floor(prog * orig.length), out = '';
        for (var i = 0; i < orig.length; i++)
          out += (i < rev) ? orig[i] : chars[Math.floor(Math.random()*chars.length)];
        scrambleEl.textContent = out; frame++;
        pw.setTimeout(doScramble, 36);
      }
      pw.setTimeout(doScramble, (ps.getItem('_jz_s') === pw.location.href) ? 300 : 3350);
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

    // ---- vanilla-tilt ----
    var VT = pw.VanillaTilt;
    if (VT) {
      VT.init(pd.querySelectorAll('.jz-tilt-card'), { max:10, speed:420, glare:true, 'max-glare':0.1, scale:1.02 });
      VT.init(pd.querySelectorAll('.jz-step-card[data-tilt]'), { max:5, speed:600, glare:false, scale:1.01 });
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
    st.markdown('<div style="padding:1rem 0 0.5rem;"><span style="font-family:\'Baloo 2\',sans-serif;font-size:1.3rem;font-weight:800;color:#1E1C2E;">Jaz<span style=\'color:#A0695F\'>baat</span></span></div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.82rem;color:#9B9AAA;margin:0 0 1rem;">Roman Urdu Emotion AI</p>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<p style="font-size:0.82rem;font-weight:700;color:#9B9AAA;letter-spacing:0.06em;text-transform:uppercase;margin:0 0 0.5rem;">Model</p>', unsafe_allow_html=True)
    model_name = st.radio(
        "Prediction model", list(MODELS), index=0, label_visibility="collapsed",
        captions=["Best accuracy (96.6%)", "Fast backup (91.9%)"]
    )
    st.divider()
    st.markdown('<p style="font-size:0.82rem;font-weight:700;color:#9B9AAA;letter-spacing:0.06em;text-transform:uppercase;margin:0 0 0.5rem;">Feedback</p>', unsafe_allow_html=True)
    feedback_slot = st.container()
    st.divider()
    st.markdown(
        '<p style="font-size:0.78rem;color:#9B9AAA;line-height:1.6;">'
        'ML Fundamentals (AIC354)<br>COMSATS Lahore<br>'
        '<strong style="color:#6E7889;">Ebbad Ur Rehman</strong> (FA24-BSE-032)<br>'
        'Dr. Rao Muhammad Adeel Nawab</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<p style="font-size:0.78rem;color:#9B9AAA;margin-top:0.4rem;">'
        f'<a href="https://huggingface.co/{MODEL_ID}" target="_blank" style="color:#A0695F;text-decoration:none;">'
        f'Model on Hugging Face &#8599;</a> &nbsp;·&nbsp; '
        f'<a href="https://jazbaat.streamlit.app/" target="_blank" style="color:#A0695F;text-decoration:none;">'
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
        <div class="jz-bubble-title">Why this emotion?</div>
        <div class="jz-bubble-text">{" ".join(spans)}</div>
        <div class="jz-bubble-note">Highlighted words drove the prediction. Hover to see the confidence impact.</div>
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
