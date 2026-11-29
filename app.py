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
