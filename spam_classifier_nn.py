import csv
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, classification_report


def normalize_label(x: str) -> int:
    s = str(x).strip().lower()
    if s in {"spam", "1", "true", "yes"}:
        return 1
    if s in {"ham", "not spam", "0", "false", "no"}:
        return 0
    # last resort: try int conversion
    return int(s)


def load_csv(path: str):
    texts = []
    labels = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "text" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("CSV must have columns named 'text' and 'label'.")

        for row in reader:
            text = row.get("text")
            label = row.get("label")

            # skip blank rows safely
            if text is None or label is None:
                continue
            text = text.strip()
            label = str(label).strip()
            if text == "" or label == "":
                continue

            texts.append(text)
            labels.append(normalize_label(label))

    return texts, labels

def print_misses(X_test, y_test, y_pred, probs):
    print("\nMisclassified messages:\n")

    for text, true_label, pred_label, prob in zip(X_test, y_test, y_pred, probs):
        if true_label != pred_label:
            print("=" * 60)
            print(f"True label: {true_label}")
            print(f"Predicted:  {pred_label}")
            print(f"Spam probability: {prob:.4f}")
            print("Message:")
            print(text)

def print_top_features(importance, feature_names, top_n=20):
    top_spam = np.argsort(importance)[-1*top_n:][::-1]
    top_ham  = np.argsort(importance)[:top_n]

    print("\nTop spam-driving n-grams:")
    for i in top_spam:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")

    print("\nTop ham-driving n-grams:")
    for i in top_ham:
        print(f"{feature_names[i]:<25} {importance[i]:.5f}")
    
def main():
    X, y = load_csv("data/spam_ham_dataset.csv")
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="adam",
            max_iter=25,
            random_state=43
        ))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=3))

    vec = model.named_steps["tfidf"]
    mlp = model.named_steps["mlp"]

    feature_names = vec.get_feature_names_out()

    W = mlp.coefs_[0]          # (n_features, n_hidden)
    V = mlp.coefs_[1].ravel()  # (n_hidden,)
    importance = np.sum(W * V, axis=1)  # (n_features,)
    
    print_top_features(importance, feature_names)
    probs = model.predict_proba(X_test)[:, 1]
    print_misses(X_test, y_test, y_pred, model.predict_proba(X_test)[:, 1])


if __name__ == "__main__":
    main()