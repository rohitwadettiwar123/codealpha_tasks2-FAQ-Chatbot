"""
train.py – Train and evaluate the FAQ Chatbot model
====================================================
Run this script once to preprocess the FAQ dataset, fit the TF-IDF
vectoriser, persist the model, and generate an evaluation report.

Usage:
    python train.py
    python train.py --csv faq.csv --threshold 0.25
"""

import argparse
import os
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")          # non-interactive backend for servers
import matplotlib.pyplot as plt
import numpy as np

from chatbot import FAQChatbot, logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the FAQ Chatbot model")
    parser.add_argument("--csv",       default="faq.csv",             help="Path to FAQ CSV")
    parser.add_argument("--model",     default="models/tfidf_model.pkl", help="Output model path")
    parser.add_argument("--threshold", type=float, default=0.20,      help="Similarity threshold")
    parser.add_argument("--no-eval",   action="store_true",           help="Skip evaluation")
    return parser.parse_args()


def save_evaluation_report(metrics: dict, out_path: str = "evaluation_report.txt") -> None:
    """Write a human-readable evaluation report to disk."""
    lines = [
        "=" * 60,
        "  FAQ Chatbot Evaluation Report",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        f"  Total FAQs evaluated : {metrics['total_faqs']}",
        f"  Accuracy             : {metrics['accuracy']}%",
        f"  Precision            : {metrics['precision']}%",
        f"  Recall               : {metrics['recall']}%",
        f"  F1 Score             : {metrics['f1']}%",
        "",
        "=" * 60,
    ]
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    logger.info("Evaluation report saved to %s", out_path)
    print("\n".join(lines))


def plot_metrics(metrics: dict, out_path: str = "static/evaluation_chart.png") -> None:
    """Generate a bar chart of evaluation metrics and save it."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    labels  = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values  = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"]]
    colours = ["#6C63FF", "#48CFAD", "#FC6E51", "#FFCE54"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colours, width=0.5, edgecolor="none", zorder=3)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val}%",
            ha="center", va="bottom", fontsize=13, fontweight="bold",
        )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("FAQ Chatbot Model Evaluation", fontsize=15, fontweight="bold", pad=16)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Metrics chart saved to %s", out_path)


def main() -> None:
    args = parse_args()

    logger.info("=" * 50)
    logger.info("Starting FAQ Chatbot training pipeline")
    logger.info("=" * 50)

    # Build & train
    bot = FAQChatbot(csv_path=args.csv, model_path=args.model, threshold=args.threshold)
    bot.load_data()
    bot.train_model()

    if not args.no_eval:
        logger.info("Running evaluation…")
        # Reload model to simulate production conditions
        bot.load_model()
        metrics = bot.evaluate()
        save_evaluation_report(metrics)
        plot_metrics(metrics)

    logger.info("Training pipeline complete.")
    print("\nModel ready. Run  python app.py  to start the web interface.")


if __name__ == "__main__":
    main()
