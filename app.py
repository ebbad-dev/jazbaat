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
TFIDF_FILE = "tfidf/jazbaat_tfidf_lr.joblib"            # inside MODEL_ID on the Hub
TFIDF_LOCAL = os.environ.get("JAZBAAT_TFIDF_PATH")       # optional local override (testing)
DATA_REPO, DATA_FILE = "Khubaib01/RUEmoCorp", "RUEmoCorpus.csv"
MAX_LEN, MAX_BULK, MAX_EXPLAIN_WORDS = 128, 500, 40

LABELS = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# label -> (English name, Urdu name, emoji, colour)
META = {
    "anger":    ("Anger",    "غصہ",   "😡", "#C8442E"),
    "disgust":  ("Disgust",  "کراہت", "🤢", "#5E7F2A"),
    "fear":     ("Fear",     "خوف",   "😨", "#6A4C93"),
    "happy":    ("Happy",    "خوشی",  "😄", "#E09B00"),
    "neutral":  ("Neutral",  "سادہ",  "😐", "#6E7889"),
    "sad":      ("Sad",      "اداسی", "😢", "#2F6DB5"),
    "surprise": ("Surprise", "حیرت",  "😲", "#C94F8A"),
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
# Text cleaning – identical to Step 3 of the notebook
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
@st.cache_resource(show_spinner="Loading the fine-tuned XLM-RoBERTa model (about 1 minute the first time)…")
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
    """Used only if the saved pipeline cannot be loaded (e.g. a scikit-learn version mismatch)."""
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
            reordered[:, order] = probs          # model index i -> LABELS position order[i]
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
    """Leave-one-word-out: how much does the predicted emotion's probability drop without each word?"""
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
        except Exception as e:      # model retired or temporary error: try the next one
            last = e
    raise RuntimeError(f"Speech recognition failed: {last}")


def to_roman_urdu(text):
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) > 0.7:
        return text                       # already Roman Urdu / English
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
# Page
# --------------------------------------------------------------------------------------
