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
    "anger":    ("Anger",    "غصہ",   "😡", "#C2513D"),
    "disgust":  ("Disgust",  "کراہت", "🤢", "#6E8B3D"),
    "fear":     ("Fear",     "خوف",   "😨", "#7158A6"),
    "happy":    ("Happy",    "خوشی",  "😄", "#C8901E"),
    "neutral":  ("Neutral",  "سادہ",  "😐", "#7C8591"),
    "sad":      ("Sad",      "اداسی", "😢", "#3F74B5"),
    "surprise": ("Surprise", "حیرت",  "😲", "#B84D7F"),
}
TINT = {
    "anger": "#F8E9E5", "disgust": "#EEF2E6", "fear": "#EEEAF5", "happy": "#FAF2E1",
    "neutral": "#EFF0F2", "sad": "#E7EEF7", "surprise": "#F6E8EF",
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
    page_title="Jazbaat · Roman Urdu emotion",
    page_icon=":material/forum:",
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
ss.setdefault("typed_text", None)
ss.setdefault("voice", None)
ss.setdefault("bulk", None)
ss.setdefault("nav", "Analyze")
ss.setdefault("model_short", "XLM-RoBERTa")

MODEL_FULL = {"XLM-RoBERTa": "Fine-tuned XLM-RoBERTa", "TF-IDF": "TF-IDF + Logistic Regression"}
MODEL_NOTE = {"XLM-RoBERTa": "96.6% test accuracy · best quality", "TF-IDF": "91.9% test accuracy · instant"}
EX_BY_LABEL = {
    "happy": EXAMPLES[0], "sad": EXAMPLES[1], "anger": EXAMPLES[2], "disgust": EXAMPLES[3],
    "fear": EXAMPLES[4], "surprise": EXAMPLES[5], "neutral": EXAMPLES[6],
}
PAGES = {
    "Analyze": ":material/edit_note:",
    "Voice": ":material/mic:",
    "Batch": ":material/table_rows:",
    "History": ":material/history:",
    "About": ":material/info:",
}


def html_block(s):
    """Render custom HTML. Lines are stripped and joined so Markdown never sees indented code blocks."""
    st.markdown(" ".join(line.strip() for line in s.splitlines() if line.strip()), unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Design system — "Ink & Paper" (see DESIGN_PROMPT.md)
# --------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Geist+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&family=Noto+Nastaliq+Urdu:wght@400;600&display=swap');

:root {
  --paper: #F7F6F3; --card: #FFFFFF; --ink: #1A1916; --ink-2: #55534E; --ink-3: #8E8C86;
  --line: #E6E4DF; --wash: #EFEDE8; --henna: #B4532A;
  --serif: 'Instrument Serif', Georgia, serif;
  --sans: 'Geist', system-ui, -apple-system, sans-serif;
  --mono: 'Geist Mono', ui-monospace, Menlo, monospace;
  --urdu: 'Noto Nastaliq Urdu', serif;
  --ease: cubic-bezier(.2,.8,.2,1);
}

/* Streamlit chrome */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], footer, .stDeployButton, [data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"], [data-testid="stHeaderActionElements"] { display: none !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--paper); }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1160px !important; padding: 1.1rem 2rem 2.5rem !important;
}
.stMarkdown p, .stMarkdown li { color: var(--ink-2); line-height: 1.65; }

/* Cards: any container keyed card_* */
[class*="st-key-card_"] {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  padding: 20px 22px 22px; box-shadow: 0 1px 2px rgba(26,25,22,.04);
}

/* Top bar */
.st-key-topbar { border-bottom: 1px solid var(--line); padding: 4px 0 16px; margin-bottom: 26px; }
.jz-brand { display: flex; align-items: center; gap: 12px; }
.jz-mark {
  display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  background: var(--ink); color: var(--paper); font-family: var(--urdu); line-height: 1;
}
.jz-mark span { display: block; transform: translateY(-26%); }
.jz-brand .jz-mark { width: 36px; height: 36px; border-radius: 10px; font-size: 17px; }
.jz-brand-name { font-family: var(--serif); font-size: 27px; line-height: 1; color: var(--ink); letter-spacing: -.01em; }
.jz-brand-tag { font-family: var(--mono); font-size: 11px; color: var(--ink-3); letter-spacing: .02em; margin-top: 4px; }

/* Page header */
.jz-ph { margin: 2px 0 24px; }
.jz-eyebrow { font-family: var(--mono); font-size: 11.5px; letter-spacing: .08em; text-transform: uppercase; color: var(--ink-3); }
.jz-title { font-family: var(--serif); font-size: 46px; line-height: 1.04; letter-spacing: -.015em; color: var(--ink); margin: 8px 0 10px; }
.jz-title em { font-style: italic; color: var(--henna); }
.jz-sub { font-size: 15px; color: var(--ink-2); max-width: 64ch; margin: 0; line-height: 1.6; }
.jz-label { font-size: 12px; font-weight: 500; color: var(--ink-3); letter-spacing: .06em; text-transform: uppercase; margin: 0 0 2px; }
.jz-hint { font-size: 12.5px; color: var(--ink-3); margin-top: 2px; }

/* Segmented controls (nav + model): soft track, white selected pill */
[data-testid="stButtonGroup"] [role="radiogroup"]:has(> button[data-variant="segmented_control"]) {
  background: var(--wash); padding: 3px; border-radius: 11px; gap: 2px; border: 1px solid var(--line);
}
button[data-variant="segmented_control"] {
  background: transparent !important; border: none !important; border-radius: 8px !important;
  color: var(--ink-2) !important; box-shadow: none !important; margin: 0 !important; min-height: 34px;
  transition: background .15s var(--ease), color .15s var(--ease);
}
button[data-variant="segmented_control"]:hover { color: var(--ink) !important; background: rgba(255,255,255,.55) !important; }
button[data-variant="segmented_control"][aria-checked="true"] {
  background: var(--card) !important; color: var(--ink) !important; font-weight: 500;
  box-shadow: 0 1px 2px rgba(26,25,22,.08), 0 0 0 1px var(--line) !important;
}
button[data-variant="segmented_control"] p { font-size: 14px; }
button[data-variant="pills"] { background: var(--card) !important; }
button[data-variant="pills"]:hover { border-color: #CFCBC3 !important; color: var(--ink) !important; }

/* Inputs */
.stTextArea textarea { font-size: 16px !important; line-height: 1.6 !important; background: #FCFBF9 !important; }
[data-testid="stBaseButton-primary"] { min-height: 44px; font-weight: 500; }

/* Result card */
.jz-result {
  background: var(--card); border: 1px solid var(--line); border-radius: 14px;
  box-shadow: 0 1px 2px rgba(26,25,22,.04); overflow: hidden;
  animation: jzRise .35s var(--ease) both;
}
.jz-r-head {
  display: flex; align-items: center; gap: 16px; padding: 22px 24px;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(180deg, var(--tint) 0%, var(--card) 100%);
}
.jz-r-emoji {
  width: 58px; height: 58px; border-radius: 16px; background: var(--card); border: 1px solid var(--line);
  display: flex; align-items: center; justify-content: center; font-size: 29px; flex-shrink: 0;
}
.jz-r-namewrap { flex: 1; min-width: 0; }
.jz-r-name { font-family: var(--serif); font-size: 42px; line-height: 1; color: var(--ink); display: flex; align-items: center; gap: 14px; margin-top: 6px; }
.jz-r-urdu { font-family: var(--urdu); font-size: 19px; color: var(--ink-2); line-height: 1.7; direction: rtl; }
.jz-r-score { text-align: right; flex-shrink: 0; }
.jz-r-pct { font-family: var(--mono); font-size: 34px; font-weight: 500; color: var(--ink); line-height: 1; letter-spacing: -.03em; }
.jz-r-pct span { font-size: 16px; color: var(--ink-3); margin-left: 1px; }
.jz-chip {
  display: inline-flex; align-items: center; gap: 6px; margin-top: 9px; padding: 3px 10px;
  border-radius: 999px; background: var(--card); border: 1px solid var(--line);
  color: var(--tone); font-size: 12px; font-weight: 600;
}
.jz-chip::before { content: ''; width: 6px; height: 6px; border-radius: 50%; background: var(--tone); }
.jz-r-sec { padding: 18px 24px; border-bottom: 1px solid var(--line); }
.jz-r-sec .jz-label { margin-bottom: 12px; }

.jz-bars { display: flex; flex-direction: column; gap: 9px; }
.jz-bar { display: grid; grid-template-columns: 108px 1fr 44px; align-items: center; gap: 12px; font-size: 13.5px; color: var(--ink-2); }
.jz-bar-name { display: flex; align-items: center; gap: 8px; }
.jz-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; display: inline-block; }
.jz-bar-track { height: 6px; background: var(--wash); border-radius: 999px; overflow: hidden; }
.jz-bar-fill { height: 100%; border-radius: 999px; transform-origin: left; animation: jzGrow .6s var(--ease) both; }
.jz-bar-val { font-family: var(--mono); font-size: 12.5px; text-align: right; color: var(--ink-3); }
.jz-bar.is-top { color: var(--ink); font-weight: 600; }
.jz-bar.is-top .jz-bar-val { color: var(--ink); }

.jz-spot { font-size: 16px; line-height: 2.05; color: var(--ink); word-break: break-word; }
.jz-w { padding: 2px 4px; border-radius: 5px; }

.jz-ai { display: flex; gap: 12px; padding: 16px 24px; border-bottom: 1px solid var(--line); background: #FBFAF8; }
.jz-ai-icon { color: var(--henna); font-size: 15px; line-height: 1.55; flex-shrink: 0; }
.jz-ai-text { font-size: 14.5px; color: var(--ink-2); line-height: 1.6; }
.jz-ai-text b { color: var(--ink); font-weight: 600; }
.jz-r-foot { display: flex; justify-content: space-between; gap: 12px; padding: 12px 24px; font-family: var(--mono); font-size: 12px; color: var(--ink-3); }

/* Empty state */
.jz-empty {
  background: var(--card); border: 1px dashed #D8D5CE; border-radius: 14px; min-height: 440px;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 12px; text-align: center; padding: 32px;
}
.jz-empty-dots { display: flex; gap: 8px; margin-bottom: 6px; }
.jz-empty-title { font-family: var(--serif); font-size: 28px; color: var(--ink); line-height: 1.1; }
.jz-empty-sub { font-size: 14px; color: var(--ink-3); max-width: 38ch; line-height: 1.6; }

/* Stat tiles */
.jz-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }
.jz-stat { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px 20px; }
.jz-stat-k { font-size: 12px; color: var(--ink-3); text-transform: uppercase; letter-spacing: .06em; }
.jz-stat-v { font-family: var(--serif); font-size: 36px; color: var(--ink); line-height: 1.1; margin-top: 6px; display: flex; align-items: center; gap: 10px; }
.jz-stat-s { font-size: 12.5px; color: var(--ink-3); margin-top: 2px; font-family: var(--mono); }

/* Timeline */
.jz-tl-row { display: grid; grid-template-columns: 48px 12px 1fr auto; gap: 14px; align-items: start; padding: 13px 0; border-bottom: 1px solid var(--line); }
.jz-tl-row:last-child { border-bottom: none; }
.jz-tl-time { font-family: var(--mono); font-size: 12px; color: var(--ink-3); padding-top: 3px; }
.jz-tl-dot { width: 10px; height: 10px; border-radius: 50%; margin-top: 6px; }
.jz-tl-text { font-size: 14.5px; color: var(--ink); line-height: 1.5; }
.jz-tl-meta { font-size: 12.5px; color: var(--ink-3); margin-top: 2px; }
.jz-tl-pct { font-family: var(--mono); font-size: 13px; color: var(--ink-2); padding-top: 2px; }

/* Voice transcript */
.jz-transcript { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px 22px; margin-bottom: 14px; }
.jz-ur { font-family: var(--urdu); font-size: 21px; line-height: 2.3; direction: rtl; text-align: right; color: var(--ink); }
.jz-roman { font-size: 15px; color: var(--ink-2); margin-top: 6px; padding-top: 10px; border-top: 1px solid var(--line); }

/* About */
.jz-prose h3 { font-family: var(--serif); font-weight: 400; font-size: 24px; color: var(--ink); margin: 20px 0 2px; padding: 0; }
.jz-prose p { font-size: 15px; color: var(--ink-2); line-height: 1.65; margin: 0 0 6px; }
.jz-prose em { color: var(--ink); }

/* Footer */
.jz-foot {
  margin-top: 44px; padding-top: 16px; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  font-size: 12.5px; color: var(--ink-3);
}
.jz-foot a { color: var(--ink-2); text-decoration: none; margin-left: 16px; }
.jz-foot a:hover { color: var(--henna); }

/* Splash — once per session, CSS only, never blocks input */
.jz-splash {
  position: fixed; inset: 0; z-index: 1000000; background: var(--paper);
  display: flex; align-items: center; justify-content: center; pointer-events: none;
  animation: jzOut .55s var(--ease) 1.8s forwards;
}
.jz-splash-inner { display: flex; flex-direction: column; align-items: center; }
.jz-splash .jz-mark { width: 68px; height: 68px; border-radius: 20px; font-size: 32px; animation: jzMarkIn .6s var(--ease) both; }
.jz-splash-word { font-family: var(--serif); font-size: 48px; letter-spacing: -.015em; color: var(--ink); margin-top: 18px; line-height: 1; animation: jzRise .6s var(--ease) .2s both; }
.jz-splash-urdu { font-family: var(--urdu); font-size: 18px; color: var(--ink-3); line-height: 2.2; direction: rtl; animation: jzFade .5s ease .45s both; }
.jz-splash-bar { width: 120px; height: 2px; background: var(--line); border-radius: 2px; overflow: hidden; margin-top: 10px; animation: jzFade .3s ease .5s both; }
.jz-splash-bar span { display: block; height: 100%; background: var(--ink); transform-origin: left; transform: scaleX(0); animation: jzFill 1.15s var(--ease) .55s forwards; }

@keyframes jzOut { to { opacity: 0; visibility: hidden; } }
@keyframes jzMarkIn { from { opacity: 0; transform: scale(.9); } to { opacity: 1; transform: none; } }
@keyframes jzRise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
@keyframes jzFade { from { opacity: 0; } to { opacity: 1; } }
@keyframes jzFill { to { transform: scaleX(1); } }
@keyframes jzGrow { from { transform: scaleX(0); } to { transform: scaleX(1); } }

@media (prefers-reduced-motion: reduce) {
  .jz-splash { animation: jzOut .2s ease .5s forwards; }
  .jz-splash *, .jz-result, .jz-bar-fill { animation: none !important; }
  .jz-splash-bar span { transform: none; }
}
@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1rem 1rem 2rem !important; }
  .jz-title { font-size: 34px; }
  .jz-r-name { font-size: 32px; }
  .jz-r-head { flex-wrap: wrap; }
  .jz-stats { grid-template-columns: 1fr; }
  .jz-bar { grid-template-columns: 92px 1fr 40px; }
  .st-key-nav [role="radiogroup"] { flex-wrap: nowrap !important; overflow-x: auto; max-width: calc(100vw - 2rem); scrollbar-width: none; }
  .st-key-nav button { flex-shrink: 0; }
}
</style>
"""

SPLASH = """
<div class="jz-splash" aria-hidden="true">
  <div class="jz-splash-inner">
    <div class="jz-mark"><span>ج</span></div>
    <div class="jz-splash-word">Jazbaat</div>
    <div class="jz-splash-urdu">جذبات</div>
    <div class="jz-splash-bar"><span></span></div>
  </div>
</div>
"""

st.html(CSS)
if not ss.get("splashed"):
    html_block(SPLASH)
    ss.splashed = True


# --------------------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------------------
def page_header(eyebrow, title_html, sub):
    html_block(
        f'<div class="jz-ph"><div class="jz-eyebrow">{eyebrow}</div>'
        f'<div class="jz-title">{title_html}</div><p class="jz-sub">{sub}</p></div>'
    )


def label(text, extra_style=""):
    html_block(f'<div class="jz-label" style="{extra_style}">{text}</div>')


def empty_state(title, sub):
    dots = "".join(f'<span class="jz-dot" style="background:{META[l][3]};width:10px;height:10px"></span>' for l in LABELS)
    html_block(
        f'<div class="jz-empty"><div class="jz-empty-dots">{dots}</div>'
        f'<div class="jz-empty-title">{title}</div><div class="jz-empty-sub">{sub}</div></div>'
    )


def footer():
    html_block(
        '<div class="jz-foot">'
        '<span>Jazbaat · ML Fundamentals (AIC354) · COMSATS Lahore · Ebbad Ur Rehman (FA24-BSE-032)</span>'
        '<span>'
        f'<a href="https://huggingface.co/{MODEL_ID}" target="_blank">Model</a>'
        '<a href="https://github.com/ebbad-dev/jazbaat" target="_blank">GitHub</a>'
        '</span></div>'
    )


def emotion_chart(names, counts, colours, height=240):
    df = pd.DataFrame({"Emotion": names, "Count": counts, "colour": colours})
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            x=alt.X("Count:Q", title=None, axis=alt.Axis(
                tickMinStep=1, gridColor="#EFEDE8", domain=False, ticks=False,
                labelColor="#8E8C86", labelFontSize=11)),
            y=alt.Y("Emotion:N", sort=names, title=None, axis=alt.Axis(
                labelColor="#55534E", labelFontSize=13, domain=False, ticks=False, labelPadding=10)),
            color=alt.Color("colour:N", scale=None),
            tooltip=["Emotion", "Count"],
        )
        .properties(height=height)
        .configure_view(strokeOpacity=0)
        .configure(background="transparent", font="Geist")
    )
    st.altair_chart(chart, width="stretch", theme=None)


def get_proba_fn():
    name = MODEL_FULL[ss.model_short]
    if name == "Fine-tuned XLM-RoBERTa":
        try:
            load_transformer()
            return proba_transformer, name
        except Exception as e:
            st.warning(f"The transformer failed to load ({type(e).__name__}), so TF-IDF is being used instead.")
    return proba_tfidf, "TF-IDF + Logistic Regression"


# --------------------------------------------------------------------------------------
# Result card
# --------------------------------------------------------------------------------------
def render_result(text, key_prefix):
    proba_fn, used = get_proba_fn()
    start = time.time()
    with st.spinner("Reading the emotion…"):
        base, pred, words, drops = explain(text, proba_fn)
    elapsed = time.time() - start
    label_ = LABELS[pred]
    name, urdu_name, face, tone = META[label_]
    tint = TINT[label_]
    conf_pct = int(round(base[pred] * 100))
    prefix = intensity_label(conf_pct)

    # Session journal (deduplicated so re-renders don't log twice)
    jkey = f"{used}|{text[:100]}"
    if jkey not in ss.journaled:
        ss.journal.append({
            "face": face, "name": name, "label": label_, "urdu": urdu_name,
            "conf": conf_pct, "prefix": prefix, "colour": tone,
            "text": text[:90] + ("…" if len(text) > 90 else ""),
            "ts": time.strftime("%H:%M"), "model": used,
        })
        ss.journaled.add(jkey)

    # AI explanation (cached per text + label)
    ai_exp = None
    if groq_key():
        exp_key = f"_jz_exp_{hash(text + label_)}"
        if exp_key not in ss:
            top_words = [words[i] for i, d in sorted(drops.items(), key=lambda x: -x[1])[:5] if d > 0.02]
            with st.spinner("Writing a short explanation…"):
                ss[exp_key] = get_ai_explanation(text, label_, conf_pct, top_words)
        ai_exp = ss.get(exp_key)

    # Distribution bars, sorted high to low
    bars = ""
    for rank, i in enumerate(np.argsort(-base)):
        l = LABELS[i]
        en, _, _, col = META[l]
        pct = float(base[i] * 100)
        top = int(i) == pred
        val = f"{pct:.0f}%" if pct >= 1 else "&lt;1%"
        bars += (
            f'<div class="jz-bar{" is-top" if top else ""}">'
            f'<div class="jz-bar-name"><span class="jz-dot" style="background:{col}"></span>{en}</div>'
            f'<div class="jz-bar-track"><div class="jz-bar-fill" style="width:{max(pct, 0.8):.1f}%;'
            f'background:{col};opacity:{1 if top else 0.38};animation-delay:{rank * 45}ms"></div></div>'
            f'<div class="jz-bar-val">{val}</div></div>'
        )

    # Word spotlight
    top_drop = max(drops.values()) if drops else 0
    spans = []
    for i, w in enumerate(words):
        d = drops.get(i, 0)
        if top_drop > 0 and d > 0.02:
            alpha = int(36 + 90 * min(1.0, d / top_drop))
            spans.append(
                f'<span class="jz-w" style="background:{tone}{alpha:02x}" '
                f'title="Removing this word lowers confidence by {d:.0%}">{html.escape(w)}</span>'
            )
        else:
            spans.append(f'<span class="jz-w">{html.escape(w)}</span>')
    spot_hint = ("Highlighted words moved the prediction most. Hover a word to see by how much."
                 if top_drop > 0 else "No single word stood out; the emotion comes from the message as a whole.")

    ai_html = ""
    if ai_exp:
        ai_html = (f'<div class="jz-ai"><div class="jz-ai-icon">✦</div>'
                   f'<div class="jz-ai-text"><b>Why {name.lower()}?</b> {html.escape(ai_exp)}</div></div>')

    html_block(f"""
<div class="jz-result" style="--tone:{tone};--tint:{tint}">
  <div class="jz-r-head">
    <div class="jz-r-emoji">{face}</div>
    <div class="jz-r-namewrap">
      <div class="jz-eyebrow">Detected emotion</div>
      <div class="jz-r-name">{name}<span class="jz-r-urdu">{urdu_name}</span></div>
    </div>
    <div class="jz-r-score">
      <div class="jz-r-pct">{conf_pct}<span>%</span></div>
      <div class="jz-chip">{prefix}</div>
    </div>
  </div>
  <div class="jz-r-sec">
    <div class="jz-label">All seven emotions</div>
    <div class="jz-bars">{bars}</div>
  </div>
  <div class="jz-r-sec">
    <div class="jz-label">Word spotlight</div>
    <div class="jz-spot">{" ".join(spans)}</div>
    <div class="jz-hint">{spot_hint}</div>
  </div>
  {ai_html}
  <div class="jz-r-foot"><span>{used}</span><span>{elapsed * 1000:.0f} ms</span></div>
</div>
""")

    # Feedback
    fid = f"{key_prefix}_{abs(hash(text)) % 10**8}"
    c1, c2, c3 = st.columns([1.3, 1.5, 0.8], vertical_alignment="bottom")
    verdict = c1.segmented_control(
        "Was this right?", ["Correct", "Wrong"], key=f"{fid}_verdict",
        format_func=lambda v: f":material/thumb_up: {v}" if v == "Correct" else f":material/thumb_down: {v}",
    )
    if verdict == "Correct" and not ss.get(f"{fid}_saved"):
        ss.feedback.append({"message": text, "predicted": label_, "correct": label_, "model": used})
        ss[f"{fid}_saved"] = True
        st.toast("Thanks. Saved as correct.")
    elif verdict == "Wrong":
        right = c2.selectbox("The right emotion", LABELS, key=f"{fid}_fix",
                             format_func=lambda l: f"{META[l][2]}  {META[l][0]}")
        if c3.button("Save", key=f"{fid}_save", width="stretch"):
            ss.feedback.append({"message": text, "predicted": label_, "correct": right, "model": used})
            st.toast("Thanks. Correction saved.")


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def _pick_example():
    l = ss.get("ex_pick")
    if l:
        ss.msg = EX_BY_LABEL[l]
        ss.typed_text = ss.msg
    ss.ex_pick = None


def page_analyze():
    page_header(
        "Workspace", "What does this message <em>feel</em> like?",
        "Type a message in Roman Urdu, the way you would on WhatsApp. Jazbaat shows the emotion, "
        "how strong it is, and which words gave it away.",
    )
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(key="card_input"):
            label("Message")
            text = st.text_area("Message", key="msg", height=128, label_visibility="collapsed",
                                placeholder="yaar aaj bohat bura din tha, kuch acha nahi hua")
            label("Try an example", "margin-top:4px")
            st.pills("Examples", list(EX_BY_LABEL), key="ex_pick", label_visibility="collapsed",
                     format_func=lambda l: f"{META[l][2]} {META[l][0]}", on_change=_pick_example)
            label("Model", "margin-top:4px")
            st.segmented_control("Model", list(MODEL_FULL), key="model_short", required=True,
                                 label_visibility="collapsed", width="stretch")
            html_block(f'<div class="jz-hint">{MODEL_NOTE[ss.model_short]}</div>')
            if st.button("Analyze", type="primary", width="stretch",
                         icon=":material/arrow_forward:", icon_position="right"):
                if text.strip():
                    ss.typed_text = text.strip()
                else:
                    st.toast("Write a message first, or pick an example.")
    with right:
        if ss.typed_text:
            render_result(ss.typed_text, "typed")
        else:
            empty_state("Results appear here.",
                        "Write a message or tap an example. You'll see all seven emotion scores, "
                        "the words that mattered, and a short explanation.")


def page_voice():
    page_header(
        "Voice", "Say it <em>out loud</em>.",
        "Record a sentence in Urdu or upload a WhatsApp voice note. Whisper transcribes it, an LLM writes it "
        "in Roman Urdu, and Jazbaat reads the emotion.",
    )
    if not groq_key():
        st.info("Voice needs a Groq API key. Add `GROQ_API_KEY` under Settings → Secrets on Streamlit Cloud. "
                "Typing still works without it.")
        return
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(key="card_voice"):
            label("Record")
            audio = st.audio_input("Record", label_visibility="collapsed")
            label("Or upload a file", "margin-top:4px")
            upload = st.file_uploader("Upload", label_visibility="collapsed",
                                      type=["wav", "mp3", "m4a", "ogg", "opus", "webm", "flac"])
            source = audio or upload
            if st.button("Analyze voice", type="primary", width="stretch", disabled=source is None,
                         icon=":material/arrow_forward:", icon_position="right"):
                try:
                    with st.spinner("Listening…"):
                        raw = transcribe(source.getvalue(), getattr(source, "name", None) or "voice.wav")
                    with st.spinner("Writing it in Roman Urdu…"):
                        roman = to_roman_urdu(raw)
                    ss.voice = {"raw": raw, "roman": roman}
                except Exception as e:
                    st.error(f"{e}. Check the Groq key and try a shorter clip, or type it on the Analyze page.")
    with right:
        if ss.get("voice"):
            html_block(
                f'<div class="jz-transcript"><div class="jz-label">Whisper heard</div>'
                f'<div class="jz-ur">{html.escape(ss.voice["raw"])}</div>'
                f'<div class="jz-roman"><span class="jz-label" style="margin-right:8px">Roman Urdu</span>'
                f'{html.escape(ss.voice["roman"])}</div></div>'
            )
            render_result(ss.voice["roman"], "voice")
        else:
            empty_state("Your transcript appears here.",
                        "Speak naturally in Urdu. Short sentences of 3–10 seconds work best.")


def page_batch():
    page_header(
        "Batch", "Read a whole <em>conversation</em>.",
        f"Paste up to {MAX_BULK} messages, one per line, or upload a CSV. Useful for group chats, "
        "comment sections and survey replies.",
    )
    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(key="card_batch"):
            label("Messages, one per line")
            pasted = st.text_area("Messages", height=170, key="bulk_text", label_visibility="collapsed",
                                  placeholder="bohat maza aaya aaj\nyeh kya bakwas hai\nkal milte hain")
            label("Or upload a CSV", "margin-top:4px")
            csv_file = st.file_uploader("CSV", type=["csv"], key="bulk_csv", label_visibility="collapsed")
            messages = [l.strip() for l in pasted.split("\n") if l.strip()]
            if csv_file is not None:
                cdf = pd.read_csv(csv_file)
                col = st.selectbox("Column with the messages", list(cdf.columns))
                messages = cdf[col].dropna().astype(str).tolist()
            label("Model", "margin-top:4px")
            st.segmented_control("Model ", list(MODEL_FULL), key="model_short", required=True,
                                 label_visibility="collapsed", width="stretch")
            if st.button(f"Analyze {len(messages) or ''} messages".replace("  ", " "), type="primary",
                         width="stretch", disabled=not messages,
                         icon=":material/arrow_forward:", icon_position="right"):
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
    with right:
        res = ss.get("bulk")
        if res is None:
            empty_state("The breakdown appears here.",
                        "You'll get the emotion mix across all messages, plus a table you can download.")
        else:
            counts = res["Emotion"].value_counts().reindex([META[l][0] for l in LABELS], fill_value=0)
            top_name = counts.idxmax()
            top_label = next(l for l in LABELS if META[l][0] == top_name)
            html_block(
                f'<div class="jz-stats">'
                f'<div class="jz-stat"><div class="jz-stat-k">Messages</div><div class="jz-stat-v">{len(res)}</div>'
                f'<div class="jz-stat-s">{html.escape(ss.bulk_model.split(" ")[0])}</div></div>'
                f'<div class="jz-stat"><div class="jz-stat-k">Most common</div>'
                f'<div class="jz-stat-v">{META[top_label][2]} {top_name}</div>'
                f'<div class="jz-stat-s">{counts.max() / len(res):.0%} of messages</div></div>'
                f'<div class="jz-stat"><div class="jz-stat-k">Avg confidence</div>'
                f'<div class="jz-stat-v">{res["Confidence"].mean():.0%}</div>'
                f'<div class="jz-stat-s">across all predictions</div></div></div>'
            )
            with st.container(key="card_batchchart"):
                label("Emotion mix")
                order = counts.sort_values(ascending=False)
                emotion_chart(list(order.index), list(order.values),
                              [META[next(l for l in LABELS if META[l][0] == n)][3] for n in order.index])
    if ss.get("bulk") is not None:
        st.write("")
        with st.container(key="card_batchtable"):
            t1, t2 = st.columns([3, 1], vertical_alignment="center")
            with t1:
                label("All messages")
            with t2:
                st.download_button("Download CSV", ss.bulk.to_csv(index=False).encode(), "jazbaat_results.csv",
                                   "text/csv", width="stretch", icon=":material/download:")
            st.dataframe(ss.bulk, width="stretch", hide_index=True, height=320,
                         column_config={"Confidence": st.column_config.ProgressColumn(
                             "Confidence", min_value=0, max_value=1, format="percent")})


def page_history():
    page_header(
        "History", "This <em>session</em>, so far.",
        "Every message you analyze is listed here until you close the tab. Nothing is stored on a server.",
    )
    J = ss.journal
    if not J:
        empty_state("Nothing here yet.", "Analyze a message on the Analyze or Voice page and it will show up here.")
        return
    names = [e["name"] for e in J]
    counts = pd.Series(names).value_counts()
    top = counts.idxmax()
    top_label = next(l for l in LABELS if META[l][0] == top)
    html_block(
        f'<div class="jz-stats">'
        f'<div class="jz-stat"><div class="jz-stat-k">Predictions</div><div class="jz-stat-v">{len(J)}</div>'
        f'<div class="jz-stat-s">{len(ss.feedback)} rated</div></div>'
        f'<div class="jz-stat"><div class="jz-stat-k">Most frequent</div>'
        f'<div class="jz-stat-v">{META[top_label][2]} {top}</div>'
        f'<div class="jz-stat-s">{counts.max()} of {len(J)}</div></div>'
        f'<div class="jz-stat"><div class="jz-stat-k">Avg confidence</div>'
        f'<div class="jz-stat-v">{np.mean([e["conf"] for e in J]):.0f}%</div>'
        f'<div class="jz-stat-s">across this session</div></div></div>'
    )
    left, right = st.columns([7, 5], gap="large")
    with left:
        with st.container(key="card_timeline"):
            label("Timeline · newest first")
            rows = ""
            for e in reversed(J[-25:]):
                rows += (
                    f'<div class="jz-tl-row"><div class="jz-tl-time">{e["ts"]}</div>'
                    f'<div class="jz-tl-dot" style="background:{e["colour"]}"></div>'
                    f'<div><div class="jz-tl-text">{html.escape(e["text"])}</div>'
                    f'<div class="jz-tl-meta">{e["face"]} {e["prefix"]} {e["name"].lower()} · '
                    f'{html.escape(e.get("model", "").split(" ")[0])}</div></div>'
                    f'<div class="jz-tl-pct">{e["conf"]}%</div></div>'
                )
            html_block(f'<div class="jz-tl">{rows}</div>')
    with right:
        with st.container(key="card_histchart"):
            label("Emotion mix")
            order = counts.sort_values(ascending=False)
            emotion_chart(list(order.index), list(order.values),
                          [META[next(l for l in LABELS if META[l][0] == n)][3] for n in order.index],
                          height=max(90, 34 * len(order)))
        st.write("")
        b1, b2 = st.columns(2)
        if ss.feedback:
            b1.download_button("Feedback CSV", pd.DataFrame(ss.feedback).to_csv(index=False).encode(),
                               "jazbaat_feedback.csv", "text/csv", width="stretch", icon=":material/download:")
        if b2.button("Clear history", width="stretch", icon=":material/delete:"):
            ss.journal.clear()
            ss.journaled.clear()
            st.rerun()


def page_about():
    page_header(
        "About", "How Jazbaat <em>reads</em> Roman Urdu.",
        "A semester project for Machine Learning Fundamentals (AIC354) at COMSATS University Islamabad, Lahore Campus.",
    )
    left, right = st.columns([6, 6], gap="large")
    with left:
        html_block("""
<div class="jz-prose">
<h3 style="margin-top:0">The problem</h3>
<p>Most Pakistanis write Urdu online in English letters, with no fixed spelling and plenty of English mixed in
(<em>khush</em>, <em>khushh</em>, <em>khuch</em>). Emotion models trained on English can't read it.</p>
<h3>The data</h3>
<p>RUEmoCorp (2026): 28,002 human-annotated Roman Urdu messages across 7 emotions. After removing duplicates and
empty messages, 27,914 remain, split 80 / 10 / 10 (stratified) into training, validation and test sets.</p>
<h3>The method</h3>
<p>The main model is XLM-RoBERTa-base, fine-tuned on the training set. A TF-IDF (word and character n-grams) plus
logistic regression model serves as a fast baseline. The word spotlight uses a <em>leave-one-word-out</em> test:
each word is removed in turn, and the words whose removal lowers the predicted emotion's probability the most are
highlighted. Intensity labels map confidence to Mild, Moderate, Strong or Intense.</p>
<h3>Voice</h3>
<p>Speech is transcribed by Whisper through the Groq API. Whisper writes Urdu in Urdu script, so an LLM converts it
to Roman Urdu before the classifier reads it. The same LLM writes the one-line explanation under each result.</p>
<h3>Limits</h3>
<p>The test messages were labelled by the same team that labelled the training data (Fleiss' κ = 0.66), so accuracy
on other people's messages will be lower. Sarcasm, and the line between anger and disgust, are the hardest cases.</p>
</div>
""")
    with right:
        with st.container(key="card_results"):
            label("Model comparison · same test set")
            results_path = os.path.join(os.path.dirname(__file__), "results.json")
            if os.path.exists(results_path):
                R = json.load(open(results_path, encoding="utf-8"))
                st.dataframe(
                    pd.DataFrame(R["table"]), width="stretch", hide_index=True,
                    column_order=["Approach", "Accuracy"],
                    column_config={
                        "Approach": st.column_config.TextColumn("Approach", width="large"),
                        "Accuracy": st.column_config.NumberColumn("Accuracy", format="percent", width="small"),
                        "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.3f", width="small"),
                    },
                )
                if R.get("note"):
                    html_block(f'<div class="jz-hint">{html.escape(R["note"])}</div>')
        st.write("")
        with st.container(key="card_credits"):
            label("Credits")
            html_block(
                '<div class="jz-prose"><p style="margin:6px 0 2px"><em>Ebbad Ur Rehman</em> · FA24-BSE-032</p>'
                '<p>Instructor: Dr. Rao Muhammad Adeel Nawab<br>COMSATS University Islamabad, Lahore Campus</p>'
                f'<p><a href="https://huggingface.co/{MODEL_ID}" target="_blank">Model on Hugging Face</a> · '
                '<a href="https://github.com/ebbad-dev/jazbaat" target="_blank">Code on GitHub</a></p></div>'
            )


# --------------------------------------------------------------------------------------
# Top bar + routing
# --------------------------------------------------------------------------------------
with st.container(key="topbar"):
    brand_col, nav_col = st.columns([1, 1.7], vertical_alignment="center")
    with brand_col:
        html_block(
            '<div class="jz-brand"><div class="jz-mark"><span>ج</span></div>'
            '<div><div class="jz-brand-name">Jazbaat</div>'
            '<div class="jz-brand-tag">Roman Urdu emotion reader</div></div></div>'
        )
    with nav_col:
        with st.container(horizontal_alignment="right"):
            st.segmented_control("Navigate", list(PAGES), key="nav", required=True, label_visibility="collapsed",
                                 format_func=lambda p: f"{PAGES[p]} {p}")

{"Analyze": page_analyze, "Voice": page_voice, "Batch": page_batch,
 "History": page_history, "About": page_about}[ss.nav]()
footer()
