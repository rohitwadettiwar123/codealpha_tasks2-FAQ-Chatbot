"""
app.py – Flask Web Interface for the FAQ Chatbot
=================================================
Provides a REST API consumed by the single-page chat UI.

Endpoints:
    POST /api/chat          – submit a user message, get a response
    GET  /api/history       – retrieve full conversation log
    POST /api/feedback      – submit thumbs-up / thumbs-down feedback
    GET  /api/search-history – retrieve the last N queries
    GET  /api/export        – export conversation as plain text
    GET  /                  – serve the SPA

Usage:
    python app.py            # development server on http://127.0.0.1:5000
    python app.py --port 8080 --host 0.0.0.0
"""

import argparse
import json
import logging
import os
from datetime import datetime

from flask import Flask, jsonify, render_template, request, Response

from chatbot import FAQChatbot, logger as chatbot_logger

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")

# Instantiate chatbot (loads / trains model lazily on first request)
_chatbot: FAQChatbot | None = None


def get_chatbot() -> FAQChatbot:
    """Return the shared FAQChatbot instance, initialising it on first call."""
    global _chatbot
    if _chatbot is None:
        _chatbot = FAQChatbot()
        _chatbot.load_data()
        _chatbot.load_model()
    return _chatbot


# ---------------------------------------------------------------------------
# Routes – Static
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the chat interface."""
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Routes – API
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Handle a user message and return the chatbot's response.

    Request body (JSON):
        { "message": "How do I reset my password?" }

    Response (JSON):
        {
            "answer":      "...",
            "confidence":  94.2,
            "matched_q":   "How can I reset my password?",
            "found":       true,
            "timestamp":   "2024-01-15T10:30:00"
        }
    """
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400

    try:
        result = get_chatbot().get_response(user_message)
        result["timestamp"] = datetime.now().strftime("%H:%M")
        return jsonify(result)
    except Exception as exc:
        app.logger.error("Chat error: %s", exc, exc_info=True)
        return jsonify({"error": "Internal server error"}), 500


@app.route("/api/history", methods=["GET"])
def history():
    """Return the full conversation history."""
    try:
        return jsonify({"history": get_chatbot().conversation_history})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/search-history", methods=["GET"])
def search_history():
    """Return the last N user queries (default 20)."""
    n = request.args.get("n", 20, type=int)
    try:
        queries = get_chatbot().search_history[-n:]
        return jsonify({"queries": queries})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/feedback", methods=["POST"])
def feedback():
    """
    Record user feedback for a response.

    Request body (JSON):
        { "message": "original user query", "rating": "up" | "down" }
    """
    data   = request.get_json(silent=True) or {}
    rating = data.get("rating")
    msg    = data.get("message", "")

    if rating not in ("up", "down"):
        return jsonify({"error": "Rating must be 'up' or 'down'"}), 400

    chatbot_logger.info("Feedback [%s] for query: %s", rating, msg)
    return jsonify({"status": "ok", "message": "Thank you for your feedback!"})


@app.route("/api/export", methods=["GET"])
def export_chat():
    """Export the conversation history as a plain-text file download."""
    try:
        history = get_chatbot().conversation_history
        lines = [
            "FAQ Chatbot – Conversation Export",
            f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 50,
            "",
        ]
        for entry in history:
            role  = "You" if entry["role"] == "user" else "Bot"
            ts    = entry.get("timestamp", "")[:19].replace("T", " ")
            lines.append(f"[{ts}] {role}: {entry['message']}")
            if entry["role"] == "bot" and entry.get("confidence"):
                lines.append(f"         Confidence: {entry['confidence']}%")
            lines.append("")

        content = "\n".join(lines)
        return Response(
            content,
            mimetype="text/plain",
            headers={"Content-Disposition": "attachment; filename=chat_export.txt"},
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/clear", methods=["POST"])
def clear_history():
    """Clear the in-memory conversation and search history."""
    bot = get_chatbot()
    bot.conversation_history.clear()
    bot.search_history.clear()
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Run the FAQ Chatbot web server")
    parser.add_argument("--host",  default="127.0.0.1")
    parser.add_argument("--port",  default=5000, type=int)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app.run(host=args.host, port=args.port, debug=args.debug)
