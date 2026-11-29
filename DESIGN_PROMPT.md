# Jazbaat — Design Master Prompt

> Act as a senior product designer who has shipped AI tools in the style of Google AI Studio, Stitch, Lovable, Replit and Linear. Redesign **Jazbaat**, a Roman Urdu emotion-detection web app, into a calm, polished, light-mode product with a clear brand identity. The app runs on **Streamlit**, so every decision below has to be achievable with Streamlit's theme config, native widgets and scoped CSS. No custom cursors, no scroll-jacking, no JavaScript animation libraries.

---

## 1. Product framing

- **What it is:** a small AI workspace. You type (or speak) a message in Roman Urdu and see which of 7 emotions it carries, how strongly, and why.
- **Who it's for:** a university examiner watching a live demo, classmates, and anyone curious about Urdu NLP.
- **What it should feel like:** a tool, not a landing page. Quiet, confident, editorial. "Paper and ink with a touch of henna."
- **What it must not feel like:** a dark crypto site, a template with gradients everywhere, or a long marketing scroll.

## 2. Brand identity — "Ink & Paper"

| Element | Decision |
|---|---|
| **Name / wordmark** | *Jazbaat* in a display serif, with *جذبات* in Nastaliq beside or below it |
| **Mark** | A rounded square holding the Urdu letter **ج**, ink on paper |
| **Personality** | Literate, warm, precise. Like a well-made notebook |
| **Voice** | Short, plain sentences. Sentence case everywhere. No exclamation marks |

### Colour (light, neutral, one accent)

| Token | Hex | Use |
|---|---|---|
| `--paper` | `#F7F6F3` | App background (warm off-white) |
| `--card` | `#FFFFFF` | Cards, panels, inputs |
| `--ink` | `#1A1916` | Primary text, primary buttons |
| `--ink-2` | `#55534E` | Secondary text |
| `--ink-3` | `#8E8C86` | Captions, metadata, placeholders |
| `--line` | `#E6E4DF` | Borders, dividers |
| `--wash` | `#EFEDE8` | Hover fills, segmented-control track |
| `--henna` | `#B4532A` | The single brand accent: focus rings, active nav dot, links. Never large fills |

Emotion colours are **muted, desaturated** so they sit calmly on paper. Each has a solid tone (bars, dots) and a 10% tint (chips, highlights):

| Emotion | Tone | Tint |
|---|---|---|
| Anger | `#C2513D` | `#F8E9E5` |
| Disgust | `#6E8B3D` | `#EEF2E6` |
| Fear | `#7158A6` | `#EEEAF5` |
| Happy | `#C8901E` | `#FAF2E1` |
| Neutral | `#7C8591` | `#EFF0F2` |
| Sad | `#3F74B5` | `#E7EEF7` |
| Surprise | `#B84D7F` | `#F6E8EF` |

Rule: **90% neutral, 8% emotion colour, 2% henna.**

### Typography

| Role | Font | Notes |
|---|---|---|
| Display (page titles, the emotion name, the wordmark) | **Instrument Serif** | 400 weight, slight negative tracking, used large and sparingly |
| UI and body | **Geist** | 400 / 500 / 600. All widgets, labels, paragraphs |
| Data and metadata | **Geist Mono** | Percentages, latency, model names, timestamps |
| Urdu | **Noto Nastaliq Urdu** | Line-height 2+, always `dir="rtl"` |
| Roman Urdu input | Geist, 1.05rem | People type here, so it should read like a chat message |

Scale: 12 / 13 / 14 / 16 / 20 / 28 / 44 / 64 px. Body 15px with 1.6 line height. Labels 12px, uppercase, 0.06em tracking, `--ink-3`.

### Shape, depth and spacing

- Radius: 10px for inputs and buttons, 14px for cards, 999px only for chips.
- Borders do the work, not shadows: 1px `--line`. One soft shadow (`0 1px 2px rgba(0,0,0,.04)`) on cards.
- 8px spacing grid. Cards have 24px padding. 24px gutters between columns.
- Content width capped at 1160px and centred.

## 3. Information architecture — pages, not a scroll

A fixed **top bar** holds the brand on the left and a **segmented control** for page navigation on the right. Each page fits roughly one screen.

| Page | Purpose |
|---|---|
| **Analyze** (default) | The workspace: input on the left, result on the right |
| **Voice** | Record or upload audio → transcript → Roman Urdu → result |
| **Batch** | Paste many lines or upload a CSV → distribution chart + table + download |
| **History** | This session's predictions as a timeline, plus an emotion distribution |
| **About** | Problem, data, model comparison table, method, limits, credits |

## 4. Splash screen

- Shows **once per session**, about 1.8 seconds, built entirely in CSS.
- Paper background. The ج mark scales in from 0.92 → 1 with a fade. The wordmark *Jazbaat* rises 8px into place. *جذبات* fades in under it. A 120px hairline progress bar fills underneath in ink.
- The whole layer fades out and stops catching clicks (`pointer-events: none`). No "click to enter".
- Respects `prefers-reduced-motion`: show the static mark and dismiss quickly.

## 5. Page layouts

### Analyze (the hero of the demo)
- **Page header:** small label "Workspace", then a serif title *"What does this message feel like?"* and one line of supporting text.
- **Left column (5/12) — Input card:**
  - Text area, 5 rows, placeholder in Roman Urdu.
  - "Try an example" as a row of small **pills** (one per emotion).
  - Model picker as a compact segmented control: `XLM-RoBERTa` / `TF-IDF`.
  - Full-width ink primary button: **Analyze**.
- **Right column (7/12) — Result card:**
  - Empty state before any input: a quiet illustration made of the 7 emotion dots and the line "Results appear here."
  - **Result header:** emoji in a tinted circle, the emotion name in large serif, the Urdu name, and an intensity chip (Mild / Moderate / Strong / Intense) beside a big mono confidence number.
  - **Distribution:** 7 thin horizontal bars sorted by probability. The winner is solid, the others use their tint.
  - **Word spotlight:** the message rendered with influential words highlighted in the emotion's tint, and a tooltip showing the confidence impact.
  - **AI note:** a small card with a henna sparkle glyph and a one-sentence explanation from the LLM.
  - **Footer row:** model and latency in mono on the left, a "Correct / Wrong" feedback control on the right.

### Voice
Two columns: recorder and upload on the left; transcript (Urdu Nastaliq block, then the Roman Urdu line) and the same result card on the right.

### Batch
A full-width input card, then a two-column result: a distribution chart (left) and summary stats (right: total, top emotion, average confidence), then the table and a download button.

### History
Summary metrics across the top (predictions, most frequent emotion, average confidence), then a vertical timeline of entries (time, emotion dot, text, intensity, confidence) and a distribution chart. A "Clear history" button.

### About
Editorial layout with a narrow reading column: problem → data → model comparison table → method (leave-one-word-out explanation, voice pipeline) → limits → credits.

## 6. Interaction and motion

- Motion is short and purposeful: 150–250ms, `cubic-bezier(.2,.8,.2,1)`.
- Results fade and rise 6px on arrival. Bars grow from the left with a 40ms stagger. Nothing loops except the loading state.
- Hover: buttons darken slightly; cards don't move. Focus: a 3px henna ring at 25% opacity.
- Default system cursor everywhere.
- Loading: Streamlit spinner with a plain message ("Reading the emotion…").

## 7. Streamlit implementation rules

1. Set the theme in `.streamlit/config.toml`: light base, fonts loaded from Google Fonts, `baseRadius`, `borderColor` and `primaryColor = ink`. Native widgets should look on-brand before any CSS.
2. Use CSS only for custom HTML components (result card, bars, chips, timeline) and a few scoped widget tweaks. Never `cursor: none`.
3. Hide Streamlit chrome (header, toolbar, footer, deploy button). Hide the sidebar, since navigation lives in the top bar.
4. Navigation uses `st.segmented_control`, with its value stored in `session_state`, so switching pages is instant and keeps state.
5. The splash renders only on the first run of a session (`session_state` flag).
6. All custom HTML is rendered with blank lines stripped so Markdown never turns indented HTML into code blocks.
7. Keep every ML function as it is: models, explanation, Groq voice, AI note, intensity and journal logic.

## 8. Quality bar (check before shipping)

- [ ] Every page fits on one laptop screen (1440×900) without scrolling, except long tables.
- [ ] Text contrast meets WCAG AA. `--ink-3` is used only for non-essential text.
- [ ] No more than two type families visible at once on any card (serif + sans; mono only for numbers).
- [ ] Urdu text never clips: line height of 2 or more, RTL.
- [ ] Works at 390px wide: columns stack and the nav scrolls horizontally.
- [ ] Splash appears once, never blocks input, and never reappears on widget clicks.
- [ ] Nothing in the UI says "AI-powered", "revolutionary" or uses emoji as decoration in headings.
