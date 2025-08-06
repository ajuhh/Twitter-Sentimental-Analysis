
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import numpy as np

# Load model and tokenizer
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

def analyze_tweet_sentiment(text: str) -> dict:
    """Classifies a tweet's sentiment using a transformer model."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
    scores = probabilities.numpy()[0]
    return {
        "negative": float(scores[0]),
        "neutral": float(scores[1]),
        "positive": float(scores[2])
    }

def exploratory_data_analysis():
    """EDA: Show class distribution and sample tweets."""
    print("Loading TweetEval sentiment dataset...")
    dataset = load_dataset("tweet_eval", "sentiment")
    train_data = dataset['train']
    df_train = pd.DataFrame(train_data)
    print(f"\nNumber of training examples: {len(df_train)}")
    print("\nSample tweets and labels:")
    print(df_train[['text', 'label']].sample(5, random_state=42))

    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df_train)
    plt.xticks([0, 1, 2], ['negative', 'neutral', 'positive'])
    plt.title("TweetEval Sentiment Class Distribution")
    plt.xlabel("Sentiment label")
    plt.ylabel("Count")
    plt.show()

def evaluate_model_on_test_set():
    """Evaluation: Accuracy, F1, Confusion Matrix, Misclassified Samples"""
    print("\n=== Evaluation on Test Set ===\n")
    dataset = load_dataset("tweet_eval", "sentiment")
    test_data = dataset["test"]
    texts = test_data["text"]
    true_labels = test_data["label"]

    predicted_labels = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=-1).item()
            predicted_labels.append(pred_label)

    # Classification report
    print("Classification Report:")
    print(classification_report(true_labels, predicted_labels, target_names=["negative", "neutral", "positive"]))

    # Accuracy and F1
    accuracy = accuracy_score(true_labels, predicted_labels)
    f1 = f1_score(true_labels, predicted_labels, average="weighted")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"F1 Score (weighted): {f1:.2%}")

    # Confusion Matrix
    cm = confusion_matrix(true_labels, predicted_labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["negative", "neutral", "positive"],
                yticklabels=["negative", "neutral", "positive"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

    # Error Analysis
    print("\nExamples of Misclassified Tweets:")
    df_errors = pd.DataFrame({
        "text": texts,
        "true": true_labels,
        "predicted": predicted_labels
    })
    df_mistakes = df_errors[df_errors["true"] != df_errors["predicted"]]
    sample_errors = df_mistakes.sample(5, random_state=42)
    for _, row in sample_errors.iterrows():
        print(f"Tweet: {row['text']}")
        print(f"True Label: {['negative', 'neutral', 'positive'][row['true']]}")
        print(f"Predicted Label: {['negative', 'neutral', 'positive'][row['predicted']]}")
        print("---")

def main():
    print("=== Exploratory Data Analysis (EDA) ===\n")
    exploratory_data_analysis()

    print("\n=== Twitter Sentiment Analysis on Example Tweets ===\n")
    test_tweets = [
        "I just had the best coffee ever this morning!",
        "Feeling sad today, everything seems to be going wrong.",
        "Can't believe how amazing the concert was last night!",
        "The weather is gloomy but I’m still staying productive.",
        "Got a promotion at work, feeling proud and excited!"
    ]
    for tweet in test_tweets:
        print(f"Tweet: {tweet}")
        sentiment = analyze_tweet_sentiment(tweet)
        print(f"Sentiment scores: {sentiment}")
        dominant_sentiment = max(sentiment.items(), key=lambda x: x[1])
        print(f"Dominant sentiment: {dominant_sentiment[0]} ({dominant_sentiment[1]:.2%})\n")

    evaluate_model_on_test_set()

if __name__ == "__main__":
    main()
