import pandas as pd
from rouge_score import rouge_scorer
from transformers import pipeline

from summarize_text import MODEL_NAME, summarize


def main():
    df = pd.read_csv("reviews.csv")
    print(f"Loaded {len(df)} examples")

    summarizer = pipeline("summarization", model=MODEL_NAME)
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    rows = []
    for i, row in df.iterrows():
        text = str(row["text"])
        reference = str(row["reference_summary"])

        prediction = summarize(summarizer, text)
        scores = scorer.score(reference, prediction)

        input_words = len(text.split())
        summary_words = len(prediction.split())

        rows.append({
            "id": i + 1,
            "input_words": input_words,
            "summary_words": summary_words,
            "compression_ratio": round(summary_words / input_words, 2),
            "rouge1_f": round(scores["rouge1"].fmeasure, 3),
            "rouge2_f": round(scores["rouge2"].fmeasure, 3),
            "rougeL_f": round(scores["rougeL"].fmeasure, 3),
            "summary": prediction,
        })

    results = pd.DataFrame(rows)
    results.to_csv("results.csv", index=False)

    print("\nAverage scores across all examples:")
    print(results[["compression_ratio", "rouge1_f", "rouge2_f", "rougeL_f"]].mean().round(3))
    print("\nPer-example results saved to results.csv")


if __name__ == "__main__":
    main()
