from transformers import pipeline

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def summarize(summarizer, text, max_length=60, min_length=15):
    if len(text.split()) < 30:
        return "The text is too short to summarize meaningfully."
    result = summarizer(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        truncation=True,
    )
    return result[0]["summary_text"]


if __name__ == "__main__":
    print("Loading model...")
    summarizer = pipeline("summarization", model=MODEL_NAME)

    text = load_text("input.txt")
    print("Input word count:", len(text.split()))

    summary = summarize(summarizer, text)
    print("\nSummary:")
    print(summary)
