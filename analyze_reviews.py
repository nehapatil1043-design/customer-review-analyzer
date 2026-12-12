"""
Customer Review Analyzer
------------------------
Reads customer reviews from a CSV file, asks a Gemini AI model to label each
review with a sentiment and a topic, saves the results, checks the AI's
accuracy (if you labelled some reviews yourself), and draws charts.
"""

import json
import os
import time

import matplotlib

matplotlib.use("Agg")  # lets charts be saved as images without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from google import genai

# ---------- Settings (change these if you use your own data) ----------
load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from the .env file
MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
INPUT_FILE = "reviews.csv"
REVIEW_COLUMN = "review"
OUTPUT_FOLDER = "outputs"

SENTIMENTS = ["positive", "negative", "neutral"]
TOPICS = ["delivery", "price", "quality", "service"]

PROMPT = """You are classifying customer reviews for a food delivery business.

Read the review and return ONLY a JSON object in this exact format:
{"sentiment": "<positive|negative|neutral>", "topic": "<delivery|price|quality|service>"}

Rules:
- sentiment: the overall feeling of the review.
- topic: the ONE main thing the review is about.
  delivery = speed, rider, late or wrong delivery
  price = cost, discounts, value for money
  quality = taste, freshness, food condition
  service = customer support, staff behaviour, refunds

Review: "{review}"
"""


def get_client():
    """Create the Gemini client using the key from the .env file."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found. Add it to your .env file.")
    return genai.Client(api_key=api_key)


def classify_review(client, text, retries=5):
    """Send one review to the AI and return (sentiment, topic)."""
    prompt = PROMPT.replace("{review}", str(text))
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            data = json.loads(response.text)
            sentiment = str(data.get("sentiment", "")).lower().strip()
            topic = str(data.get("topic", "")).lower().strip()
            # Safety check: only accept labels we expect
            if sentiment not in SENTIMENTS:
                sentiment = "unknown"
            if topic not in TOPICS:
                topic = "unknown"
            return sentiment, topic
        except Exception as error:  # network error, rate limit, bad JSON
            print(f"  Attempt {attempt + 1} failed: {error}")
            time.sleep(10 * (attempt + 1))
    return "error", "error"


def classify_all(client, df):
    """Classify every review in the dataframe."""
    sentiments, topics = [], []
    total = len(df)
    for i, text in enumerate(df[REVIEW_COLUMN], start=1):
        sentiment, topic = classify_review(client, text)
        sentiments.append(sentiment)
        topics.append(topic)
        print(f"[{i}/{total}] {sentiment:<9} | {topic:<9} | {str(text)[:55]}")
        time.sleep(4)  # small pause to stay inside free-tier rate limits
    df = df.copy()
    df["ai_sentiment"] = sentiments
    df["ai_topic"] = topics

    
    return df


def check_accuracy(df):
    """Compare AI labels with the labels a human wrote (true_* columns)."""
    if "true_sentiment" not in df.columns or "true_topic" not in df.columns:
        print("\nNo human labels found, skipping accuracy check.")
        return None
    sentiment_acc = (df["ai_sentiment"] == df["true_sentiment"]).mean() * 100
    topic_acc = (df["ai_topic"] == df["true_topic"]).mean() * 100
    print("\n--- Accuracy against human labels ---")
    print(f"Sentiment accuracy: {sentiment_acc:.1f}%")
    print(f"Topic accuracy:     {topic_acc:.1f}%")
    wrong = df[
        (df["ai_sentiment"] != df["true_sentiment"])
        | (df["ai_topic"] != df["true_topic"])
    ]
    wrong.to_csv(f"{OUTPUT_FOLDER}/wrong_predictions.csv", index=False)
    print(f"{len(wrong)} wrong predictions saved to {OUTPUT_FOLDER}/wrong_predictions.csv")
    return sentiment_acc, topic_acc


def make_charts(df):
    """Save three simple charts as PNG files."""
    # 1. Sentiment counts
    df["ai_sentiment"].value_counts().plot(kind="bar", color="#4C72B0")
    plt.title("Review Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of reviews")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/sentiment_chart.png")
    plt.clf()

    # 2. Topic counts
    df["ai_topic"].value_counts().plot(kind="bar", color="#55A868")
    plt.title("Review Topics")
    plt.xlabel("Topic")
    plt.ylabel("Number of reviews")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/topic_chart.png")
    plt.clf()

    # 3. Sentiment inside each topic (shows what customers complain about)
    table = pd.crosstab(df["ai_topic"], df["ai_sentiment"])
    table.plot(kind="bar", stacked=True)
    plt.title("Sentiment by Topic")
    plt.xlabel("Topic")
    plt.ylabel("Number of reviews")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/sentiment_by_topic.png")
    plt.close()
    print(f"\nCharts saved in the '{OUTPUT_FOLDER}' folder.")


def print_insight(df):
    """Print the topic with the most negative reviews."""
    negatives = df[df["ai_sentiment"] == "negative"]
    if negatives.empty:
        print("\nNo negative reviews found.")
        return
    top_topic = negatives["ai_topic"].value_counts().idxmax()
    count = negatives["ai_topic"].value_counts().max()
    print(f"\nKey insight: '{top_topic}' has the most negative reviews ({count}).")


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    df = pd.read_csv(INPUT_FILE)
    if REVIEW_COLUMN not in df.columns:
        raise SystemExit(f"Column '{REVIEW_COLUMN}' not found. Columns: {list(df.columns)}")

    client = get_client()
    print(f"Using model: {MODEL}\nClassifying {len(df)} reviews...\n")
    df = classify_all(client, df)

    df.to_csv(f"{OUTPUT_FOLDER}/results.csv", index=False)
    print(f"\nResults saved to {OUTPUT_FOLDER}/results.csv")

    check_accuracy(df)
    make_charts(df)
    print_insight(df)


if __name__ == "__main__":
    main()
