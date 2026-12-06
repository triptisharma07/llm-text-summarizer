import pandas as pd
from rouge_score import rouge_scorer
from transformers import pipeline

from summarize_text import MODEL_NAME, summarize

SETTINGS = [
    {"max_length": 30, "min_length": 10},
    {"max_length": 60, "min_length": 15},
    {"max_length": 100, "min_length": 30},
]


def main():
    df = pd.read_csv("reviews.csv")
    summarizer = pipeline("summarization", model=MODEL_NAME)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rows = []
    for setting in SETTINGS:
        label = f"max{setting['max_length']}_min{setting['min_length']}"
        for i, row in df.iterrows():
            text = str(row["text"])
            reference = str(row["reference_summary"])
            prediction = summarize(summarizer, text, **setting)
            scores = scorer.score(reference, prediction)

            rows.append({
                "setting": label,
                "id": i + 1,
                "summary_words": len(prediction.split()),
                "rouge1_f": round(scores["rouge1"].fmeasure, 3),
                "rouge2_f": round(scores["rouge2"].fmeasure, 3),
                "rougeL_f": round(scores["rougeL"].fmeasure, 3),
                "reference": reference,
                "summary": prediction,
            })
        print(f"Finished {label}")

    results = pd.DataFrame(rows)
    results.to_csv("settings_results.csv", index=False)

    averages = (
        results.groupby("setting")[["summary_words", "rouge1_f", "rouge2_f", "rougeL_f"]]
        .mean()
        .round(3)
    )
    print("\nAverage scores by setting:")
    print(averages)

    best = averages["rougeL_f"].idxmax()
    print(f"\nBest setting by ROUGE-L: {best}")

    weakest = results[results["setting"] == best].nsmallest(2, "rougeL_f")
    print("\nWeakest two examples for this setting:")
    for _, r in weakest.iterrows():
        print(f"\nExample {r['id']} (ROUGE-L {r['rougeL_f']}):")
        print("Reference:", r["reference"])
        print("Summary:  ", r["summary"])


if __name__ == "__main__":
    main()
