# SentimentIQ — Sentiment Analyzer Web App

> NLP Mini Project 2 (M-DAS) · Steps 11 & 12  
> Built from scratch with Flask + NumPy — **no sklearn**

---

## Features

- 🧠 **5 classifiers**: Logistic Regression, Naïve Bayes, Decision Tree, Random Forest, KNN
- 📐 **14 hand-crafted features** + 3 000-token TF-IDF
- 🎨 **Professional dark UI** with animated confidence bar, signal tags, and history
- ⚡ **REST API** at `/predict` — JSON in, JSON out
- 💚 **Health check** at `/health` for deployment monitoring

---

## Project structure

```
.
├── app.py                        ← Flask web application (Steps 11 & 12)
├── requirements.txt              ← pip dependencies
├── saved_model/
│   └── sentiment_model.pkl      ← trained model bundle (generate from notebook)
└── README.md
```

---

## Quick start (local)

```bash
# 1. Clone or download this repo
git clone https://github.com/YOUR_USERNAME/sentiment-analyzer.git
cd sentiment-analyzer

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put your trained model in place
#    Run Steps 1-10 of project2_final_complete.ipynb first,
#    then copy saved_model/sentiment_model.pkl here.

# 4. Start the server
python app.py
# → http://localhost:5000
```

---

## API usage

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely fantastic!"}'
```

Response:
```json
{
  "sentiment": "POSITIVE",
  "confidence": 0.9423,
  "text": "This product is absolutely fantastic!",
  "signals": {
    "pos_words_hit": 2,
    "neg_words_hit": 0,
    "has_negation": false,
    "has_intensifier": true,
    "exclaim": 1,
    "word_count": 6
  }
}
```

---

## Deploy to Render (free tier)

1. Push this repo to GitHub (include `saved_model/sentiment_model.pkl`)
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Set:
   - **Runtime**: Python 3
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `gunicorn app:app`
5. Click **Deploy** — live in ~2 minutes ✅

## Deploy to Railway

```bash
railway init
railway up
```

## Deploy to Fly.io

```bash
fly launch
fly deploy
```

---

## Model details

| Feature set | Dimension |
|-------------|-----------|
| Hand-crafted | 14 |
| TF-IDF (unigrams) | 3 000 |
| **Total** | **3 014** |

**Hand-crafted features:** pos_word_count, neg_word_count, has_no, pronoun_count, has_exclaim, log_length, has_negation, intensifier_count, exclaim_count, question_count, caps_ratio, pos_neg_ratio, avg_word_len, unique_ratio

---

*Built for M-DAS Assignment · No sklearn was harmed in the making of this project.*
