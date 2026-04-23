import re
from pathlib import Path

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt


DATASET_PATH = Path(__file__).with_name("sentiment_dataset.csv")
POSITIVE_HINTS = {
    "joy", "happy", "love", "excellent", "great", "amazing", "awesome", "wonderful", "delightful",
    "good", "best", "pleasant", "inspiring", "confident", "kindness", "enjoy", "fun", "excited", "satisfied", "grateful",
    "optimistic", "hopeful", "proud", "relieved", "cheerful", "lucky", "blessed", "peaceful", "adore", "fantastic", "brilliant", "fabulous", "marvelous",
    "spectacular", "terrific", "stunning","gorgeous","charming", "delicious", "heartwarming", "lovely", 
}
NEGATIVE_HINTS = {
    "hate", "terrible", "awful", "bad", "worse", "worst", "disappoint", "stress", "boring",
    "rude", "ugly", "dirty", "slow", "horrible", "chaotic", "problem",
    "sad", "depress", "upset", "unhappy", "lonely", "angry", "frustrate", "annoy",
    "disgust", "fear", "nervous", "worried", "guilty", "ashamed", "embarrass", "regret", "resent", "jealous", 
    "envious", "miserable", "hopeless", "defeated", "pathetic", "tragic", "devastating", "heartbreaking",
    "dreadful", "deplorable", "disastrous", "horrendous",
}
POSITIVE_PHRASE_HINTS = {
    "enjoy your meal", "what a lovely day", "have a nice day", "good job", "well done", "thank you",
}
NEGATIVE_PHRASE_HINTS = {
    "not good", "very bad", "so bad", "worst ever", "hate this",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def remove_stop_words(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in ENGLISH_STOP_WORDS]


def to_wordnet_pos(treebank_tag: str) -> str:
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def lemmatize_tokens(tokens: list[str], lemmatizer: WordNetLemmatizer) -> list[str]:
    if not tokens:
        return []
    pos_tags = nltk.pos_tag(tokens)
    return [lemmatizer.lemmatize(token, to_wordnet_pos(tag)) for token, tag in pos_tags]


def preprocess_with_lemmatization(
    text: str,
    lemmatizer: WordNetLemmatizer,
) -> tuple[list[str], list[str], list[str]]:
    tokens = tokenize(text)
    filtered_tokens = remove_stop_words(tokens)
    lemma_tokens_all = lemmatize_tokens(tokens, lemmatizer)
    return tokens, filtered_tokens, lemma_tokens_all


def normalize_text(text: str) -> str:
    return text.strip().lower()


def apply_hint_fallback(
    predicted: str,
    confidence: float,
    raw_tokens: list[str],
    lemma_tokens: list[str],
) -> str:
    pos_hits = sum(token in POSITIVE_HINTS for token in lemma_tokens)
    neg_hits = sum(token in NEGATIVE_HINTS for token in lemma_tokens)

    raw_text = " ".join(raw_tokens)
    normalized_text = raw_text.lower()
    pos_hits += sum(phrase in normalized_text for phrase in POSITIVE_PHRASE_HINTS)
    neg_hits += sum(phrase in normalized_text for phrase in NEGATIVE_PHRASE_HINTS)

    # Exception for "feeling blue", an idiom for sadness.
    if re.search(r"\b(feel|feeling|felt|feels)\s+blue\b", raw_text):
        neg_hits += 1

    if predicted == "neutral" and confidence < 0.60:
        if pos_hits > neg_hits and pos_hits > 0:
            return "positive"
        if neg_hits > pos_hits and neg_hits > 0:
            return "negative"

    if pos_hits > neg_hits and pos_hits > 0 and confidence < 0.90:
        return "positive"
    if neg_hits > pos_hits and neg_hits > 0 and confidence < 0.90:
        return "negative"

    if pos_hits == 0 and neg_hits == 0 and confidence < 0.55:
        return "neutral"

    return predicted


def build_sentiment_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                TfidfVectorizer(
                    ngram_range=(1, 4),
                    sublinear_tf=True,
                    lowercase=True,
                    stop_words='english'
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(C=1.0, max_iter=5000),
                    cv=3,
                ),
            ),
        ]
    )


def train_sentiment_model(
    df: pd.DataFrame,
    lemmatizer: WordNetLemmatizer,
) -> tuple[Pipeline, float, list[list[int]]]:
    df = df.copy()
    df["processed"] = df["sentence"].apply(normalize_text)

    # Hyperparameter tuning for SVM C parameter
    param_grid = {'classifier__estimator__C': [0.01, 0.1, 1.0, 10.0]}
    pipeline = build_sentiment_pipeline()
    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    class_order = sorted(df["label"].unique().tolist())
    proba = cross_val_predict(
        pipeline,
        df["processed"],
        df["label"],
        cv=cross_validator,
        method="predict_proba",
    )

    base_predictions = [class_order[int(np.argmax(row))] for row in proba]
    confidences = [float(np.max(row)) for row in proba]
    y_pred = []
    for text, base_prediction, confidence in zip(df["sentence"], base_predictions, confidences):
        raw_tokens, _, lemma_tokens = preprocess_with_lemmatization(text, lemmatizer)
        y_pred.append(apply_hint_fallback(base_prediction, confidence, raw_tokens, lemma_tokens))

    accuracy = accuracy_score(df["label"], y_pred)
    cm = confusion_matrix(df["label"], y_pred, labels=["negative", "neutral", "positive"])

    pipeline.fit(df["processed"], df["label"])
    return pipeline, accuracy, cm

    grid = GridSearchCV(pipeline, param_grid, cv=3, n_jobs=-1)
    grid.fit(df["processed"].tolist(), df["label"])
    best_C = grid.best_params_['classifier__estimator__C']
    pipeline = build_sentiment_pipeline(C=best_C)

    cross_validator = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    class_order = sorted(df["label"].unique().tolist())
    proba = cross_val_predict(
        pipeline,
        df["processed"].tolist(),
        df["label"],
        cv=cross_validator,
        method="predict_proba",
    )

    base_predictions = [class_order[int(np.argmax(row))] for row in proba]
    confidences = [float(np.max(row)) for row in proba]
    y_pred = []
    for text, base_prediction, confidence in zip(df["sentence"], base_predictions, confidences):
        raw_tokens, _, lemma_tokens = preprocess_with_lemmatization(text, lemmatizer)
        y_pred.append(apply_hint_fallback(base_prediction, confidence, raw_tokens, lemma_tokens))

    accuracy = accuracy_score(df["label"], y_pred)
    cm = confusion_matrix(df["label"], y_pred, labels=["negative", "neutral", "positive"])

    pipeline.fit(df["processed"].tolist(), df["label"])
    return pipeline, accuracy, cm


def predict_with_fallback(
    model: Pipeline,
    lemma_tokens: list[str],
    raw_tokens: list[str],
) -> tuple[str, float]:
    processed_text = " ".join(raw_tokens).lower()
    probs = model.predict_proba([processed_text])[0]
    class_probs = dict(zip(model.named_steps["classifier"].classes_, probs))

    predicted = max(class_probs, key=class_probs.get)
    confidence = float(class_probs[predicted])
    return apply_hint_fallback(predicted, confidence, raw_tokens, lemma_tokens), confidence


def main() -> None:
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)

    df = pd.read_csv(DATASET_PATH)

    lemmatizer = WordNetLemmatizer()

    model, accuracy, cm = train_sentiment_model(df, lemmatizer)

    print("Model Evaluation")
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print("labels = [negative, neutral, positive]")
    print(cm)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["negative", "neutral", "positive"])
    disp.plot(cmap="Blues")
    plt.title("Sentiment Classification Confusion Matrix")
    plt.tight_layout()
    output_path = Path(__file__).with_name("confusion_matrix.png")
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path.name}")

    user_text = input("Enter a sentence to analyze sentiment: ").strip()
    if not user_text:
        print("No text entered. Please run again and provide a sentence.")
        return

    tokens, filtered_tokens, lemma_tokens_all = preprocess_with_lemmatization(
        user_text,
        lemmatizer,
    )
    prediction, confidence = predict_with_fallback(
        model,
        lemma_tokens_all,
        tokens,
    )

    print("\nPreprocessing Output")
    print(f"Original: {user_text}")
    print(f"Tokenization: {tokens}")
    print(f"Stop-word removal: {filtered_tokens}")
    print(f"Lemmatization: {lemma_tokens_all}")
    print(f"\nPredicted sentiment: {prediction}")
    print(f"Model confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
