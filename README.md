# App Intelligence Platform

Analyse any Google Play Store app in minutes.
Enter a Play Store URL → get market research, sentiment analysis, and complaint mining.

---

## What it does

| Module | Output |
|---|---|
| **Scraper** | App metadata + up to 500 reviews from Play Store |
| **Sentiment** | Positive / Negative / Neutral classification (HuggingFace + VADER fallback) |
| **Clustering** | Top complaint categories from negative reviews (LDA topic modeling) |
| **Market research** | Company info, valuation, market size, competitors, USP |

Supports **Hinglish and multilingual reviews** — non-English text is auto-translated before analysis.

---

## Folder structure

```
app_intelligence/
├── app.py            ← ENTRY POINT — run this
├── config.py         ← All settings and constants
├── scraper.py        ← Google Play Store fetcher
├── sentiment.py      ← HuggingFace + VADER classifier
├── clustering.py     ← LDA + KMeans complaint mining
├── market.py         ← LLM + web search market research
├── cache.py          ← Disk cache with TTL
├── utils.py          ← Logging + text cleaning
├── requirements.txt  ← Python dependencies
├── .env.example      ← Environment config template
└── README.md
```

---

## Setup (one time)

### Step 1 — Python version
Python 3.10 or 3.11 recommended.

```bash
python --version   # should print 3.10.x or 3.11.x
```

### Step 2 — Create and activate a virtual environment

```bash
# macOS / Linux
python -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs ~18 packages including Streamlit, Plotly, HuggingFace Transformers, and google-play-scraper.
**First install takes 2–5 minutes.**

### Step 4 — Configure environment (optional but recommended)

```bash
cp .env.example .env
```

Open `.env` and add your Anthropic API key for LLM-powered market research:
```
ANTHROPIC_API_KEY=sk-ant-...
```

Without the key, the app uses rule-based market estimates (still useful, just less rich).

---

## Run

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## Usage

1. Enter the **app name** (e.g. "WhatsApp")
2. Paste the **Play Store URL** (e.g. `https://play.google.com/store/apps/details?id=com.whatsapp`)
   — or just the package ID: `com.whatsapp`
3. Choose how many reviews to fetch (50–500)
4. Click **Analyse App**

**First run:** The HuggingFace sentiment model downloads (~500 MB) on first use.
This takes 1–3 minutes once, then it's cached locally forever.

**Subsequent runs:** Results are cached for 1 hour — re-analysis is instant.

---

## Anti-blocking (Play Store)

The scraper uses:
- Random delays of 1.5–4 seconds between page requests
- Page-size batching (200 reviews per request, never 500 at once)
- Exponential backoff with 3 retries on failures

If you hit rate limits, increase `MIN_DELAY` and `MAX_DELAY` in `config.py`.

---

## Scaling to production

| Need | Solution |
|---|---|
| Shared cache across users | Replace `diskcache` with Redis |
| Non-blocking NLP | Move sentiment/clustering to Celery background tasks |
| Faster sentiment | Use GPU (`device=0` in `sentiment.py`) |
| More reviews | Increase `MAX_REVIEWS` in `config.py` |
| Store history | Add SQLite/PostgreSQL to persist results |
| Deploy | Use `streamlit run app.py` behind nginx, or Streamlit Cloud |

---

## Troubleshooting

**`ModuleNotFoundError`** → Make sure your virtualenv is activated and `pip install -r requirements.txt` ran without errors.

**`ValueError: Cannot parse package ID`** → Check the URL — it must contain `?id=com.something`.

**Sentiment model slow on first run** → Normal — it downloads the HF model once. Subsequent runs use the local cache.

**Play Store returns 0 reviews** → The package ID might be wrong, or the app has very few reviews. Try a more popular app.

**Market research shows rule-based estimates** → Add `ANTHROPIC_API_KEY` to `.env` and restart.
