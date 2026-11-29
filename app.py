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
st.set_page_config(page_title="Jazbaat – Roman-Urdu emotion detector", page_icon="💬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@500;700;800&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap');
:root { --ink:#1D2433; --slate:#5B6578; --mist:#E8ECF1; }
h1, h2, h3, .jz-title { font-family:'Baloo 2', sans-serif !important; color:var(--ink); }
.jz-head { display:flex; align-items:baseline; gap:.9rem; flex-wrap:wrap; margin-bottom:.1rem; }
.jz-title { font-size:3.1rem; font-weight:800; line-height:1; letter-spacing:-.01em; }
.jz-urdu { font-family:'Noto Nastaliq Urdu', serif; font-size:1.9rem; color:var(--slate); line-height:1.6; }
.jz-sub { color:var(--slate); font-size:1.02rem; max-width:62ch; margin:.2rem 0 1rem; }
.jz-bubble { background:#fff; border:1px solid var(--mist); border-radius:18px 18px 18px 4px;
             padding:1rem 1.2rem; font-size:1.25rem; line-height:2.1; color:var(--ink); }
.jz-bubble span.w { padding:.1rem .28rem; border-radius:6px; }
.jz-card { border-radius:22px; padding:1.4rem 1.6rem 1.2rem; color:#fff; position:relative; overflow:hidden; }
.jz-card .emo { font-family:'Baloo 2', sans-serif; font-size:3.4rem; font-weight:800; line-height:1; }
.jz-card .ur { font-family:'Noto Nastaliq Urdu', serif; font-size:2.3rem; line-height:1.9; opacity:.95; }
.jz-card .face { position:absolute; right:1.1rem; top:.6rem; font-size:4.6rem; opacity:.9; }
.jz-card .conf { font-size:1.05rem; opacity:.95; margin-top:.2rem; }
.jz-note { color:var(--slate); font-size:.92rem; }
.jz-transcript { font-family:'Noto Nastaliq Urdu', serif; font-size:1.5rem; line-height:2.2; direction:rtl; text-align:right;
                 background:#fff; border:1px solid var(--mist); border-radius:14px; padding:.6rem 1rem; }
@media (prefers-reduced-motion: no-preference) {
  .jz-card { animation: jz-pop .35s ease-out; }
  @keyframes jz-pop { from { transform:scale(.97); opacity:.4; } to { transform:none; opacity:1; } }
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="jz-head"><span class="jz-title">Jazbaat</span><span class="jz-urdu">جذبات</span></div>'
    '<p class="jz-sub">Type or speak a message in Roman Urdu – the way you write on WhatsApp – and see which '
    'of seven emotions it carries, and which words gave it away.</p>', unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("feedback", [])
ss.setdefault("msg", "")

with st.sidebar:
    st.subheader("Model")
    model_name = st.radio("Prediction model", list(MODELS), index=0, label_visibility="collapsed",
                          captions=["Best accuracy (96.6% on the test set)", "Fast backup (91.9% on the test set)"])
    st.divider()
    st.subheader("Your feedback")
    feedback_slot = st.container()          # filled at the end of the script, after any new rating
    st.divider()
    st.caption("Machine Learning Fundamentals (AIC354), COMSATS Lahore  \n"
               "Ebbad Ur Rehman (FA24-BSE-032)  \nInstructor: Dr. Rao Muhammad Adeel Nawab")
    st.caption(f"[Model on Hugging Face](https://huggingface.co/{MODEL_ID})")


def get_proba_fn():
    """Return the chosen model; fall back to TF-IDF if the transformer cannot load (e.g. out of memory)."""
    if model_name == "Fine-tuned XLM-RoBERTa":
        try:
            load_transformer()
            return proba_transformer, model_name
        except Exception as e:
            st.warning(f"The transformer could not be loaded ({type(e).__name__}), so the TF-IDF model is used instead.")
    return proba_tfidf, "TF-IDF + Logistic Regression"


def render_result(text, key_prefix):
    proba_fn, used = get_proba_fn()
    start = time.time()
    with st.spinner("Reading the emotion…"):
        base, pred, words, drops = explain(text, proba_fn)
    elapsed = time.time() - start
    label = LABELS[pred]
    name, urdu, face, colour = META[label]

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(
            f'<div class="jz-card" style="background:{colour}"><div class="face">{face}</div>'
            f'<div class="emo">{name}</div><div class="ur">{urdu}</div>'
            f'<div class="conf">{base[pred]:.0%} confident ({used})</div></div>', unsafe_allow_html=True)
        st.write("")
        top = max(drops.values()) if drops else 0
        spans = []
        for i, w in enumerate(words):
            d = drops.get(i, 0)
            if top > 0 and d > 0.02:
                alpha = int(40 + 110 * min(1.0, d / top))
                spans.append(f'<span class="w" style="background:{colour}{alpha:02x}" '
                             f'title="−{d:.0%} without this word">{html.escape(w)}</span>')
            else:
                spans.append(html.escape(w))
        st.markdown(f'<div class="jz-bubble">{" ".join(spans)}</div>', unsafe_allow_html=True)
        st.markdown('<p class="jz-note">Highlighted words pushed the model towards this emotion: removing them '
                    'lowers its probability the most.</p>', unsafe_allow_html=True)
    with right:
        df = pd.DataFrame({"Emotion": [META[l][0] for l in LABELS], "Probability": base,
                           "colour": [META[l][3] for l in LABELS]})
        chart = alt.Chart(df).mark_bar(cornerRadiusEnd=6, height=24).encode(
            x=alt.X("Probability:Q", axis=alt.Axis(format="%", title=None), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Emotion:N", sort=None, title=None, axis=alt.Axis(labelFontSize=14)),
            color=alt.Color("colour:N", scale=None),
            tooltip=[alt.Tooltip("Emotion:N"), alt.Tooltip("Probability:Q", format=".1%")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")
        st.caption(f"Predicted in {elapsed * 1000:.0f} ms (including the word explanation).")

    # feedback
    c1, c2, c3 = st.columns([1, 1, 2])
    if c1.button("👍 Correct", key=f"{key_prefix}_ok"):
        ss.feedback.append({"message": text, "predicted": label, "correct": label, "model": used})
        st.toast("Thanks – saved as correct.")
    wrong = c2.toggle("👎 Wrong", key=f"{key_prefix}_wrong")
    if wrong:
        right_label = c3.selectbox("What is the right emotion?", LABELS, key=f"{key_prefix}_fix",
                                   format_func=lambda l: f"{META[l][2]} {META[l][0]}")
        if c3.button("Save correction", key=f"{key_prefix}_save"):
            ss.feedback.append({"message": text, "predicted": label, "correct": right_label, "model": used})
            st.toast("Thanks – correction saved.")


tab_type, tab_voice, tab_bulk, tab_about = st.tabs(["✍️ Type", "🎙️ Speak", "📋 Many messages", "ℹ️ How it works"])

# ---- Type ---------------------------------------------------------------------------
with tab_type:
    def use_example(t):
        ss.msg = t
        ss.typed_go = True

    st.write("Try an example:")
    cols = st.columns(4)
    for i, ex in enumerate(EXAMPLES):
        cols[i % 4].button(ex if len(ex) < 34 else ex[:32] + "…", key=f"ex{i}", on_click=use_example, args=(ex,),
                           width="stretch")
    text = st.text_area("Your message in Roman Urdu", key="msg", height=90,
                        placeholder="e.g. yaar aaj bohat bura din tha, kuch acha nahi hua")
    go = st.button("Detect emotion", type="primary")
    if (go or ss.pop("typed_go", False)) and text.strip():
        ss.typed_text = text.strip()
    elif go:
        st.info("Write a message first, or pick an example above.")
    if ss.get("typed_text"):
        render_result(ss.typed_text, "typed")

# ---- Speak --------------------------------------------------------------------------
with tab_voice:
    if not groq_key():
        st.info("Voice input needs a Groq API key. Add `GROQ_API_KEY` in the app's Secrets on Streamlit Cloud "
                "(Settings → Secrets). Typing still works without it.")
    else:
        st.write("Record a short sentence in Urdu (or upload a WhatsApp voice note). Whisper writes it down, "
                 "it is converted to Roman Urdu, and the emotion model reads it.")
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
                st.error(f"{e}. Check the Groq key and try a shorter clip, or type the sentence in the Type tab.")
        if ss.get("voice"):
            st.markdown("**What Whisper heard**")
            st.markdown(f'<div class="jz-transcript">{html.escape(ss.voice["raw"])}</div>', unsafe_allow_html=True)
            st.markdown(f"**In Roman Urdu:** {ss.voice['roman']}")
            render_result(ss.voice["roman"], "voice")

# ---- Many messages ------------------------------------------------------------------
with tab_bulk:
    st.write(f"Paste up to {MAX_BULK} messages – comments under a YouTube video, a WhatsApp group export, "
             "customer reviews – one per line, or upload a CSV file.")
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
        ss.bulk = pd.DataFrame({"Message": msgs,
                                "Emotion": [META[LABELS[i]][0] for i in P.argmax(1)],
                                "Confidence": P.max(1).round(3)})
        ss.bulk_model = used
    if ss.get("bulk") is not None:
        res = ss.bulk
        counts = res["Emotion"].value_counts().reindex([META[l][0] for l in LABELS], fill_value=0).reset_index()
        counts.columns = ["Emotion", "Messages"]
        counts["colour"] = [META[l][3] for l in LABELS]
        counts["Share"] = counts["Messages"] / counts["Messages"].sum()
        top = counts.sort_values("Messages", ascending=False).iloc[0]
        st.markdown(f"**{len(res)} messages** – the most common emotion is **{top['Emotion']}** "
                    f"({top['Share']:.0%}). Model: {ss.bulk_model}.")
        chart = alt.Chart(counts).mark_bar(cornerRadiusEnd=6, height=24).encode(
            x=alt.X("Messages:Q", title="Number of messages"),
            y=alt.Y("Emotion:N", sort=None, title=None),
            color=alt.Color("colour:N", scale=None),
            tooltip=["Emotion", "Messages", alt.Tooltip("Share:Q", format=".0%")]).properties(height=280)
        st.altair_chart(chart, width="stretch")
        st.dataframe(res, width="stretch", hide_index=True)
        st.download_button("Download results (CSV)", res.to_csv(index=False).encode(), "jazbaat_results.csv", "text/csv")

# ---- How it works -------------------------------------------------------------------
with tab_about:
    st.markdown("""
**The problem.** Most Pakistanis write Urdu online in English letters, with no fixed spelling and mixed with
English (*khush / khushh / khuch*). Emotion models trained on English cannot read it.

**The data.** RUEmoCorp (2026), 28,002 human-annotated Roman-Urdu messages in 7 emotions – 27,914 after removing
duplicates and empty messages, split 80 / 10 / 10 (stratified) into training, validation and testing sets.

**What was compared** (same testing data for every model):
""")
    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    if os.path.exists(results_path):
        R = json.load(open(results_path, encoding="utf-8"))
        st.dataframe(pd.DataFrame(R["table"]), width="stretch", hide_index=True)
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
""")


# ---- Sidebar feedback summary (drawn last so it includes ratings made in this run) ---
with feedback_slot:
    st.write(f"{len(ss.feedback)} prediction(s) rated in this session.")
    if ss.feedback:
        st.download_button("Download feedback (CSV)", pd.DataFrame(ss.feedback).to_csv(index=False).encode(),
                           "jazbaat_feedback.csv", "text/csv")
