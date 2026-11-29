# Jazbaat – Emotion Prediction from Roman-Urdu Text and Speech

**Live app:** https://YOUR-APP-NAME.streamlit.app
**Fine-tuned model:** https://huggingface.co/Ebbad73/jazbaat-xlmr-roman-urdu-emotion

Semester project for *Machine Learning Fundamentals (AIC354)*, Fall 2026, COMSATS University Islamabad, Lahore Campus.
Developed by **Ebbad Ur Rehman (FA24-BSE-032)**. Instructor: **Dr. Rao Muhammad Adeel Nawab**.

Jazbaat (جذبات, *emotions*) predicts which of seven emotions – anger, disgust, fear, happy, neutral, sad, surprise –
a Roman-Urdu message carries, and highlights the words that caused the prediction. It accepts typed text, spoken
Urdu (through Whisper), or a batch of messages.

## Results (held-out test set, 2,792 messages)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Fine-tuned XLM-RoBERTa-base | 0.966 | 0.966 |
| TF-IDF (word 1–2 + char 3–5 grams) + Linear SVM | 0.927 | 0.927 |
| TF-IDF (word 1–2 + char 3–5 grams) + Logistic Regression (app backup) | 0.919 | 0.919 |
| TF-IDF (word uni-grams, course baseline) + Linear SVM | 0.870 | 0.871 |
| Zero-shot mDeBERTa-v3, no training (350-message benchmark subset) | 0.357 | 0.323 |

Dataset: [RUEmoCorp](https://huggingface.co/datasets/Khubaib01/RUEmoCorp) (2026), 28,002 human-annotated messages.

## Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit web app |
| `requirements.txt` | Python packages (CPU-only PyTorch to keep the app small) |
| `results.json` | Comparison table shown in the app's *How it works* tab |
| `.streamlit/config.toml` | Colours of the app |

The app downloads both models from the Hugging Face Hub when it starts, so no model files are stored here.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Voice input needs a free Groq API key: create `.streamlit/secrets.toml` with `GROQ_API_KEY = "..."`
(on Streamlit Cloud: *App settings → Secrets*). Never commit this file.
