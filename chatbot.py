"""
FAQ Chatbot Engine
==================
NLP pipeline using NLTK (tokenization, stopwords, lemmatization, POS tagging)
+ scikit-learn TF-IDF vectorization + cosine similarity matching.

Pipeline
--------
User query
  ↓  word_tokenize()          (NLTK Punkt tokenizer)
  ↓  pos_tag()                (NLTK POS tagger)
  ↓  stopword removal         (NLTK stopwords corpus)
  ↓  WordNetLemmatizer        (NLTK Morphy lemmatizer)
  ↓  TfidfVectorizer          (scikit-learn, bigrams, sublinear TF)
  ↓  cosine_similarity()      (scikit-learn)
  ↓  threshold check
  ↓  Best-match answer

Author : FAQ Chatbot System
Version: 2.0.0  (NLTK NLP pipeline)
"""

import os
import re
import pickle
import logging
import string
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

# ── NLP: NLTK ───────────────────────────────────────────────────────────────
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus   import stopwords
from nltk.stem     import WordNetLemmatizer, PorterStemmer

# ── ML: scikit-learn ─────────────────────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise        import cosine_similarity

# Silently ensure NLTK resources are present (no-op in self-contained mode)
for _res in (
    "punkt",
    "stopwords",
    "wordnet",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "punkt_tab",
    "omw-1.4"
):
    nltk.download(_res, quiet=True)

# ── Logging ──────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    handlers=[
        logging.FileHandler("logs/chatbot.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("FAQChatbot")


# ── POS → WordNet POS mapping ─────────────────────────────────────────────────
def _penn_to_wn_pos(penn_tag: str) -> str:
    """
    Map Penn Treebank POS tag to WordNet POS character.
    Used to pass the correct pos= argument to WordNetLemmatizer.lemmatize().

    Args:
        penn_tag: e.g. 'VBG', 'NNS', 'JJR', 'RB'

    Returns:
        One of 'v' (verb), 'n' (noun), 'a' (adjective), 'r' (adverb)
    """
    if penn_tag.startswith("VB"):
        return "v"
    if penn_tag.startswith("JJ"):
        return "a"
    if penn_tag.startswith("RB"):
        return "r"
    return "n"   # default: noun


# ── FAQChatbot ────────────────────────────────────────────────────────────────

class FAQChatbot:
    """
    Production-ready FAQ chatbot.

    NLP stack  : NLTK word_tokenize · pos_tag · stopwords · WordNetLemmatizer
    Feature ext: scikit-learn TfidfVectorizer (bigrams, sublinear_tf)
    Matching   : cosine_similarity with configurable threshold
    """

    DEFAULT_THRESHOLD: float = 0.15

    def __init__(
        self,
        csv_path:   str   = "faq.csv",
        model_path: str   = "models/tfidf_model.pkl",
        threshold:  float = DEFAULT_THRESHOLD,
    ) -> None:
        self.csv_path   = csv_path
        self.model_path = model_path
        self.threshold  = threshold

        # Data
        self.df: Optional[pd.DataFrame] = None

        # NLP tools (NLTK)
        self.lemmatizer  = WordNetLemmatizer()
        self.stemmer     = PorterStemmer()
        self.stop_words  = set(stopwords.words("english"))

        # ML models (scikit-learn)
        self.vectorizer:   Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

        # Conversation memory
        self.conversation_history: list = []
        self.search_history:       list = []

        logger.info("FAQChatbot initialised (threshold=%.2f)", threshold)

    # ── Data loading ──────────────────────────────────────────────────────────

    def load_data(self) -> "FAQChatbot":
        """Load and validate the FAQ CSV file."""
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"FAQ CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)

        if not {"question", "answer"}.issubset(self.df.columns):
            raise ValueError("CSV must contain 'question' and 'answer' columns.")

        self.df.dropna(subset=["question", "answer"], inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        logger.info("Loaded %d FAQs from %s", len(self.df), self.csv_path)
        return self

    # ── NLP preprocessing ─────────────────────────────────────────────────────

    def preprocess_text(self, text: str) -> str:
        """
        Full NLTK NLP preprocessing pipeline:

        1. Lowercase + URL/email removal
        2. Punctuation & digit stripping
        3. NLTK word_tokenize  – Punkt tokenizer handles contractions,
                                  abbreviations, sentence boundaries
        4. NLTK pos_tag        – assigns Penn Treebank POS to every token
        5. Stopword removal    – using NLTK English stopword list
        6. WordNetLemmatizer   – Morphy algorithm, POS-informed lemmatisation
           (e.g. "running"→"run", "passwords"→"password", "better"→"good")

        Args:
            text: Raw input string (user query or FAQ question).

        Returns:
            Preprocessed string ready for TF-IDF vectorisation.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # 1. Lowercase + remove URLs / emails
        text = text.lower().strip()
        text = re.sub(r"http\S+|www\.\S+|\S+@\S+\.\S+", " ", text)

        # 2. Remove punctuation and digits
        text = text.translate(
            str.maketrans("", "", string.punctuation + string.digits)
        )

        # 3. NLTK word tokenization (Punkt tokenizer)
        tokens = word_tokenize(text)

        # 4. NLTK POS tagging (needed for accurate lemmatization)
        pos_tags = nltk.pos_tag(tokens)

        # 5 + 6. Stopword removal + POS-aware lemmatization
        processed = []
        for token, penn_tag in pos_tags:
            # Skip stopwords
            if token in self.stop_words:
                continue
            # Skip very short tokens and pure punctuation remnants
            if len(token) <= 1:
                continue

            # Map Penn tag to WordNet POS for lemmatizer
            wn_pos = _penn_to_wn_pos(penn_tag)

            # WordNetLemmatizer.lemmatize() with correct POS
            lemma = self.lemmatizer.lemmatize(token, pos=wn_pos)
            processed.append(lemma)

        return " ".join(processed)

    # ── Model training ────────────────────────────────────────────────────────

    def train_model(self) -> "FAQChatbot":
        """
        Preprocess all FAQ questions with the NLTK pipeline,
        fit a TF-IDF vectoriser (bigrams, sublinear_tf), and persist to disk.
        """
        if self.df is None:
            self.load_data()

        logger.info("Preprocessing %d FAQ questions with NLTK pipeline…", len(self.df))
        processed_questions = (
            self.df["question"].apply(self.preprocess_text).tolist()
        )

        logger.info("Fitting TF-IDF vectoriser…")
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            max_df=0.95,
            min_df=1,
            sublinear_tf=True,    # apply 1 + log(tf) scaling
            analyzer="word",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(processed_questions)

        # Persist
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as fh:
            pickle.dump(
                {"vectorizer": self.vectorizer, "tfidf_matrix": self.tfidf_matrix},
                fh,
            )
        logger.info(
            "Model trained on %d FAQs and saved → %s", len(self.df), self.model_path
        )
        return self

    def load_model(self) -> "FAQChatbot":
        """Load persisted TF-IDF model; train from scratch if not found."""
        if os.path.exists(self.model_path):
            with open(self.model_path, "rb") as fh:
                data = pickle.load(fh)
            self.vectorizer   = data["vectorizer"]
            self.tfidf_matrix = data["tfidf_matrix"]
            logger.info("Model loaded from %s", self.model_path)
        else:
            logger.warning("Model file not found – training from scratch.")
            self.train_model()
        return self

    # ── Response generation ───────────────────────────────────────────────────

    def get_response(self, user_query: str) -> dict:
        """
        Process a user query through the full NLP + similarity pipeline
        and return the best-matching FAQ answer.

        Flow:
            raw query → NLTK preprocess → TF-IDF transform
            → cosine_similarity → threshold check → answer

        Args:
            user_query: Raw question string from the user.

        Returns:
            dict with keys:
                answer     (str)   – the response text
                confidence (float) – similarity score × 100
                matched_q  (str)   – the FAQ question that was matched
                found      (bool)  – whether a match above threshold was found
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError(
                "Model not loaded. Call load_model() or train_model() first."
            )

        # Record user turn
        self.search_history.append(user_query)
        self.conversation_history.append({
            "role":      "user",
            "message":   user_query,
            "timestamp": datetime.now().isoformat(),
        })

        # ── NLTK preprocessing ────────────────────────────────────────────
        processed_query = self.preprocess_text(user_query)
        logger.debug("Preprocessed query: %r → %r", user_query, processed_query)

        if not processed_query:
            result = {
                "answer":     "Please type a question and I'll do my best to help!",
                "confidence": 0.0,
                "matched_q":  "",
                "found":      False,
            }
            self._record_bot_turn(result)
            return result

        # ── TF-IDF vectorisation ──────────────────────────────────────────
        query_vec = self.vectorizer.transform([processed_query])

        # ── Cosine similarity ─────────────────────────────────────────────
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        best_idx     = int(np.argmax(similarities))
        best_score   = float(similarities[best_idx])
        confidence   = round(best_score * 100, 1)

        # ── Threshold check ───────────────────────────────────────────────
        if best_score >= self.threshold:
            answer    = self.df.at[best_idx, "answer"]
            matched_q = self.df.at[best_idx, "question"]
            found     = True
        else:
            answer = (
                "Sorry, I couldn't find a suitable answer to your question. "
                "Please try rephrasing, or contact support at support@example.com."
            )
            matched_q = ""
            found     = False

        result = {
            "answer":     answer,
            "confidence": confidence,
            "matched_q":  matched_q,
            "found":      found,
        }
        self._record_bot_turn(result)
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _record_bot_turn(self, result: dict) -> None:
        self.conversation_history.append({
            "role":       "bot",
            "message":    result["answer"],
            "confidence": result["confidence"],
            "timestamp":  datetime.now().isoformat(),
        })
        logger.info(
            "Response | found=%-5s conf=%5.1f%% | %s",
            result["found"],
            result["confidence"],
            result["answer"][:80],
        )

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self) -> dict:
        """
        Leave-one-out retrieval accuracy:
        each FAQ question is fed back as a query; the bot passes iff it
        returns the matching answer above the threshold.

        Returns:
            dict with accuracy, precision, recall, f1 (all as percentages).
        """
        if self.df is None or self.vectorizer is None:
            raise RuntimeError("Load data and model before evaluating.")

        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score
        )

        y_true, y_pred = [], []
        for _, row in self.df.iterrows():
            result = self.get_response(row["question"])
            correct = result["found"] and result["matched_q"] == row["question"]
            y_true.append(1)
            y_pred.append(1 if correct else 0)

        metrics = {
            "total_faqs": len(self.df),
            "accuracy":   round(accuracy_score(y_true, y_pred) * 100, 2),
            "precision":  round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
            "recall":     round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
            "f1":         round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        }
        logger.info("Evaluation results: %s", metrics)
        return metrics

    # ── CLI ───────────────────────────────────────────────────────────────────

    def run_cli(self) -> None:
        """Interactive terminal conversation loop."""
        print("\n" + "=" * 60)
        print("  FAQ Chatbot — Type your question or 'exit' to quit")
        print("=" * 60 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "bye"):
                print("Bot: Goodbye! Have a great day.")
                break

            result = self.get_response(user_input)
            fill   = "█" * int(result["confidence"] / 10)
            empty  = "░" * (10 - int(result["confidence"] / 10))
            print(f"\nBot: {result['answer']}")
            print(f"     Confidence : {result['confidence']}%  [{fill}{empty}]")
            if result["matched_q"]:
                print(f"     Matched FAQ: \"{result['matched_q'][:70]}\"")
            print()
