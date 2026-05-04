#!/usr/bin/env python3
"""
FinBERT manual check — run: python tests/test_finbert.py

Not pytest tests (name matches test_*.py but body runs only as __main__).
"""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

if __name__ == "__main__":
    # Load FinBERT model
    print("Loading FinBERT model...")
    model_name = "ProsusAI/finbert"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    # Test headlines with expected sentiment
    test_cases = [
        # Format: (headline, expected_sentiment, expected_score_range)
        ("Tesla shares surge 15% on record delivery numbers", "bullish", (0.7, 1.0)),
        ("Tesla stock jumps as Q4 earnings beat estimates", "bullish", (0.7, 1.0)),
        ("Amazon reports strong quarterly growth, stock rises", "bullish", (0.7, 1.0)),
        ("Tesla shares plunge on disappointing guidance", "bearish", (0.0, 0.3)),
        ("Tesla stock falls amid delivery concerns", "bearish", (0.0, 0.3)),
        ("Amazon stock drops on weak revenue forecast", "bearish", (0.0, 0.3)),
        ("Markets open flat, mixed trading expected", "neutral", (0.4, 0.6)),
        ("Tesla shares unchanged in early trading", "neutral", (0.4, 0.6)),
        ("Wall Street awaits Fed decision", "neutral", (0.4, 0.6)),
    ]

    print("\nTesting FinBERT with sample headlines:\n")
    print("=" * 80)

    for headline, expected, score_range in test_cases:
        inputs = tokenizer(
            headline, return_tensors="pt", padding=True, truncation=True, max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=1)

        positive_prob = probabilities[0][0].item()
        negative_prob = probabilities[0][1].item()
        neutral_prob = probabilities[0][2].item()

        predicted_label_idx = torch.argmax(probabilities, dim=1).item()
        labels = ["positive", "negative", "neutral"]
        predicted_label = labels[predicted_label_idx]

        in_range = score_range[0] <= positive_prob <= score_range[1]
        status = "✅ PASS" if in_range else "❌ FAIL"

        print(f"{status} | Expected: {expected:8s}")
        print(f"Headline: {headline}")
        print(
            f"Predicted: {predicted_label:8s} | Positive: {positive_prob:.4f} | "
            f"Negative: {negative_prob:.4f} | Neutral: {neutral_prob:.4f}"
        )
        print(f"Score for threshold check (positive prob): {positive_prob:.4f}")
        print("-" * 80)

    print("\n" + "=" * 80)
    print("INTERPRETATION:")
    print("=" * 80)
    print("For your bot's sentiment gate (threshold=0.6):")
    print("  - LONG entries need: positive_prob >= 0.6 (bullish)")
    print("  - SHORT entries need: positive_prob <= 0.4 (bearish)")
    print("  - Scores between 0.4-0.6 are NEUTRAL and get BLOCKED")
    print("\nIf bullish headlines show positive_prob < 0.6, your model is broken.")
    print("If bearish headlines show positive_prob > 0.4, your model is broken.")
    print("If everything scores 0.4-0.6, your headlines are too generic or neutral.")
