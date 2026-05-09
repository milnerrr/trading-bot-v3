# Manual FinBERT smoke script — run: python tests/test_sentiment.py
# (Not pytest tests; kept under tests/ for discoverability — body runs only as __main__.)

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

if __name__ == "__main__":
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    nlp = pipeline("text-classification", model=model, tokenizer=tokenizer)

    headlines = [
        "NVDA reports record earnings, crushes analyst expectations",
        "Tesla stock surges 15% after strong delivery numbers",
        "Apple faces antitrust investigation from EU regulators",
        "AMZN shares fall sharply on weak guidance",
        "Markets open flat ahead of Fed decision",
        "AMD announces new GPU lineup beating competition",
        "Company reports earnings in line with expectations",
        "Stock unchanged in premarket trading",
    ]

    print(f"{'Headline':<60} {'Label':<12} {'Score'}")
    print("-" * 80)
    for h in headlines:
        result = nlp(h)[0]
        score = result["score"]
        label = result["label"]
        print(f"{h[:58]:<60} {label:<12} {score:.4f}")
