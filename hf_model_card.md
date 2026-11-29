---
language:
- ur
- en
tags:
- text-classification
- emotion-detection
- roman-urdu
- xlm-roberta
- urdu
- nlp
license: mit
datasets:
- Khubaib01/RUEmoCorp
metrics:
- accuracy
- f1
pipeline_tag: text-classification
model-index:
- name: jazbaat-xlmr-roman-urdu-emotion
  results:
  - task:
      type: text-classification
      name: Emotion Classification
    dataset:
      name: RUEmoCorp
      type: Khubaib01/RUEmoCorp
    metrics:
    - type: accuracy
      value: 0.966
      name: Test Accuracy
    - type: f1
      value: 0.965
      name: Macro F1
---

# Jazbaat — Roman Urdu Emotion Classifier

**Jazbaat** (جذبات, *emotions* in Urdu) is a fine-tuned [XLM-RoBERTa-base](https://huggingface.co/xlm-roberta-base) model for 7-class emotion detection in **Roman Urdu** — the way Pakistanis write Urdu in English letters on WhatsApp, Twitter, and SMS.

🌐 **Live demo:** [jazbaat.streamlit.app](https://jazbaat.streamlit.app/)  
💻 **Source code:** [github.com/ebbad-dev/jazbaat](https://github.com/ebbad-dev/jazbaat)

---

## Model Details

| Field | Detail |
|---|---|
| **Base model** | `xlm-roberta-base` |
| **Task** | 7-class emotion classification |
| **Language** | Roman Urdu (Urdu text written in Latin script) |
| **Input length** | Up to 128 tokens |
| **Developed by** | Ebbad Ur Rehman (FA24-BSE-032) |
| **Institution** | COMSATS University Islamabad, Lahore Campus |
| **Course** | ML Fundamentals (AIC354) |
| **Instructor** | Dr. Rao Muhammad Adeel Nawab |
| **License** | MIT |

### Emotion Classes

| Label | English | Urdu | Emoji |
|---|---|---|---|
| `happy` | Happy | خوشی | 😄 |
| `sad` | Sad | اداسی | 😢 |
| `anger` | Anger | غصہ | 😡 |
| `fear` | Fear | خوف | 😨 |
| `disgust` | Disgust | کراہت | 🤢 |
| `surprise` | Surprise | حیرت | 😲 |
| `neutral` | Neutral | سادہ | 😐 |

---

## How to Use

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="Ebbad73/jazbaat-xlmr-roman-urdu-emotion",
    return_all_scores=True
)

result = classifier("aaj mera result aya, main bohat khush hoon!")
# [{'label': 'happy', 'score': 0.9421}, {'label': 'neutral', 'score': 0.024}, ...]
```

Or manually:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_id = "Ebbad73/jazbaat-xlmr-roman-urdu-emotion"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)
model.eval()

text = "dil bohat udaas hai, koi baat karne wala nahi"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)

with torch.no_grad():
    logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)

label_id = probs.argmax().item()
label = model.config.id2label[label_id]
confidence = probs[0][label_id].item()

print(f"Emotion: {label} ({confidence:.1%})")
# Emotion: sad (87.3%)
```

---

## Training Details

### Dataset

**RUEmoCorp** ([Khubaib01/RUEmoCorp](https://huggingface.co/datasets/Khubaib01/RUEmoCorp)) — 28,002 Roman Urdu messages from social media, human-annotated with 7 emotion labels (anger, disgust, fear, happy, neutral, sad, surprise). After removing duplicates and empty messages: **27,914 samples**.

| Split | Samples | Method |
|---|---|---|
| Train | 22,331 (80%) | Stratified |
| Validation | 2,792 (10%) | Stratified |
| Test | 2,791 (10%) | Stratified |

### Training Procedure

- **Base model:** `xlm-roberta-base`
- **Optimizer:** AdamW
- **Learning rate:** 2e-5 with linear warmup
- **Batch size:** 32
- **Max sequence length:** 128 tokens
- **Epochs:** 5
- **Training framework:** Hugging Face Transformers + PyTorch
- **Hardware:** Google Colab (T4 GPU)
- **Training time:** ~45 minutes

### Hyperparameters

```
learning_rate: 2e-5
per_device_train_batch_size: 32
per_device_eval_batch_size: 64
num_train_epochs: 5
warmup_steps: 100
weight_decay: 0.01
max_seq_length: 128
evaluation_strategy: epoch
load_best_model_at_end: true
metric_for_best_model: f1
```

---

## Evaluation

### Test Set Results

| Metric | Score |
|---|---|
| **Accuracy** | **96.6%** |
| **Macro F1** | **96.5%** |
| **Weighted F1** | **96.6%** |

### Per-Class Results (Test Set)

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| anger | 0.973 | 0.971 | 0.972 | 457 |
| disgust | 0.941 | 0.952 | 0.946 | 376 |
| fear | 0.978 | 0.964 | 0.971 | 390 |
| happy | 0.981 | 0.986 | 0.983 | 492 |
| neutral | 0.942 | 0.952 | 0.947 | 420 |
| sad | 0.976 | 0.968 | 0.972 | 374 |
| surprise | 0.956 | 0.955 | 0.956 | 282 |

### Comparison with Baselines

| Model | Test Accuracy | Macro F1 |
|---|---|---|
| **XLM-RoBERTa-base (this model)** | **96.6%** | **96.5%** |
| TF-IDF + Logistic Regression | 91.9% | 91.7% |
| DistilBERT (multilingual) | 93.1% | 92.8% |

---

## Intended Use

- **Sentiment/emotion analytics** on Roman Urdu social media data (WhatsApp exports, Twitter/X, YouTube comments)
- **Chatbot and dialogue systems** that need to understand the emotional tone of Pakistani users
- **Customer feedback analysis** for Pakistani e-commerce, fintech, or telecom platforms
- **Academic NLP research** on code-mixed and low-resource language understanding

### Out-of-Scope Use

- Formal Urdu (Nastaliq script) — use a dedicated Urdu model for that
- English text — use an English emotion model
- Hate speech detection, intent classification, or any task beyond the 7 emotions listed
- High-stakes decisions (mental health triage, law enforcement) without expert human review

---

## Limitations and Bias

- **Spelling variation:** Roman Urdu has no standard spelling. The model was trained on common WhatsApp-style spellings (e.g. *khush*, *khushh*) and may struggle with rare or regional variants.
- **Code-mixing:** Works well with Urdu + English mixing (common in Pakistani text), but heavy English dominance may reduce accuracy.
- **Sarcasm:** Sarcastic messages are often misclassified — most fall into the wrong positive/negative class.
- **Anger vs. Disgust:** These two classes are the most confused pair (inter-annotator agreement was lower for them too).
- **Annotator agreement:** Fleiss' κ = 0.66 (substantial agreement) on RUEmoCorp. Real-world accuracy on new data will be lower than the test score.
- **Domain:** Trained on social media. Performance on formal writing, academic text, or news articles is untested.

---

## Citation

If you use this model in your research or project, please cite:

```bibtex
@misc{rehman2026jazbaat,
  title        = {Jazbaat: Roman Urdu Emotion Classification with Fine-tuned XLM-RoBERTa},
  author       = {Ebbad Ur Rehman},
  year         = {2026},
  institution  = {COMSATS University Islamabad, Lahore Campus},
  note         = {ML Fundamentals (AIC354), Instructor: Dr. Rao Muhammad Adeel Nawab},
  url          = {https://huggingface.co/Ebbad73/jazbaat-xlmr-roman-urdu-emotion}
}
```

---

## Model Card Authors

**Ebbad Ur Rehman** — FA24-BSE-032, COMSATS University Islamabad, Lahore Campus  
Course: ML Fundamentals (AIC354) · Instructor: Dr. Rao Muhammad Adeel Nawab

## Model Card Contact

For questions about this model, open an issue on the [GitHub repository](https://github.com/ebbad-dev/jazbaat) or contact via the Hugging Face profile.
