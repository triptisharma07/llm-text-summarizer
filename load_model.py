from transformers import pipeline

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

print("Loading summarization model... (the first run downloads about 1 to 2 GB)")
summarizer = pipeline("summarization", model=MODEL_NAME)
print("Model loaded successfully.")

sample_text = (
    "The company reported a strong third quarter, with revenue rising 12 percent "
    "compared with the same period last year. Growth was driven mainly by the "
    "southern region, where new customers signed up for the premium subscription. "
    "However, operating costs also increased because of higher spending on "
    "marketing and staff hiring. Management said it expects margins to recover "
    "in the next quarter as these costs stabilize."
)

result = summarizer(sample_text, max_length=50, min_length=10, do_sample=False)

print("\nOriginal length (characters):", len(sample_text))
print("Summary:", result[0]["summary_text"])
