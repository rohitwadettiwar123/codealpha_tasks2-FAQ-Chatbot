# 🤖 Intelligent FAQ Chatbot

> NLP-powered FAQ assistant using TF-IDF vectorisation and cosine similarity — with a polished dark-mode web UI.

---

## ✨ Features

| Feature | Details |
|---|---|
| **NLP Pipeline** | Lowercasing · Tokenisation · Stopword removal · Lemmatisation |
| **Vectorisation** | TF-IDF with bigrams, sublinear TF, model persistence (pickle) |
| **Similarity** | Cosine similarity with configurable threshold |
| **Confidence Score** | Visual progress bar (0 – 100%) per response |
| **Matched FAQ** | Shows which stored question was matched |
| **User Feedback** | 👍 / 👎 per message, logged server-side |
| **Dark Mode** | Toggle with LocalStorage persistence |
| **Search History** | Sidebar panel; click to re-send |
| **Export Chat** | Download full conversation as `.txt` |
| **Conversation Log** | Timestamped JSONL log in `logs/chatbot.log` |
| **Evaluation Report** | Accuracy · Precision · Recall · F1 + bar chart |
| **CLI Mode** | Interactive terminal session |
| **100+ FAQs** | Covers account, billing, teams, API, security, and more |

---

## 📁 Project Structure

```
FAQ_CHATBOT/
├── app.py              # Flask web server + REST API
├── chatbot.py          # FAQChatbot class (NLP engine)
├── train.py            # Training & evaluation pipeline
├── faq.csv             # 100+ FAQ knowledge base
├── requirements.txt
│
├── templates/
│   └── index.html      # Single-page chat interface
│
├── static/
│   ├── css/style.css   # Design system + dark mode
│   └── js/chat.js      # Frontend logic
│
├── logs/
│   └── chatbot.log     # Timestamped conversation log
│
├── models/
│   └── tfidf_model.pkl # Persisted TF-IDF model
│
└── evaluation_report.txt  # Generated after training
```

---

## 🚀 Quick Start

### 1 · Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

### 3 · Train the model

```bash
python train.py
```

This will:
- Download NLTK resources on first run
- Preprocess and vectorise the FAQ dataset
- Save the model to `models/tfidf_model.pkl`
- Generate `evaluation_report.txt` and `static/evaluation_chart.png`

### 4 · Start the web server

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

### 5 · (Optional) Run the CLI

```bash
python -c "from chatbot import FAQChatbot; b = FAQChatbot(); b.load_data(); b.load_model(); b.run_cli()"
```

---

## ⚙️ Configuration

| Parameter | Default | Description |
|---|---|---|
| `threshold` | `0.20` | Minimum cosine-similarity score to return an answer |
| `csv_path` | `faq.csv` | Path to the FAQ knowledge base |
| `model_path` | `models/tfidf_model.pkl` | Persisted model location |

Adjust in `app.py` → `get_chatbot()` or pass via CLI args to `train.py`:

```bash
python train.py --threshold 0.30 --csv my_faqs.csv
```

---

## 🌐 REST API

| Method | Endpoint | Body / Params | Description |
|---|---|---|---|
| `POST` | `/api/chat` | `{ "message": "..." }` | Get chatbot response |
| `GET` | `/api/history` | — | Full conversation log |
| `GET` | `/api/search-history` | `?n=20` | Last N queries |
| `POST` | `/api/feedback` | `{ "message": "...", "rating": "up" }` | Submit feedback |
| `GET` | `/api/export` | — | Download chat as `.txt` |
| `POST` | `/api/clear` | — | Clear conversation |

---

## 🧠 How It Works

```
User Query
    │
    ▼
Text Preprocessing
(lower · tokenise · stop-words · lemmatise)
    │
    ▼
TF-IDF Vectorisation
    │
    ▼
Cosine Similarity vs all FAQ vectors
    │
    ▼
Best match ≥ threshold? ──Yes──▶ Return answer + confidence
    │ No
    ▼
"Sorry, I couldn't find a suitable answer."
```

---

## 📊 Evaluation

After running `python train.py` an evaluation report is generated:

```
============================================================
  FAQ Chatbot Evaluation Report
  Generated: 2024-01-15 10:30:00
============================================================

  Total FAQs evaluated :  104
  Accuracy             :  97.12%
  Precision            :  97.12%
  Recall               :  100.00%
  F1 Score             :  98.54%

============================================================
```

---

## 🚢 Deployment

### Gunicorn (production)

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
RUN python train.py --no-eval
EXPOSE 5000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "app:app"]
```

### Environment variables

```bash
SECRET_KEY=your-production-secret   # Flask session key
```

---

## 🔧 Extending the Knowledge Base

Simply add rows to `faq.csv`:

```csv
question,answer
How do I do X?,Here is how to do X…
```

Then retrain:

```bash
python train.py
```

The web server hot-reloads the model on the next request.


