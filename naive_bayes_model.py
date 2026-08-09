import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =========================================
# 1. Load dataset
# =========================================

df = pd.read_csv(
    "dataset/cleaned_support_tickets.csv"
)

print("Dataset loaded!")
print("Shape:", df.shape)


# =========================================
# 2. Input and target
# =========================================

X = df["clean_text"]
y = df["intent"]


# =========================================
# 3. Train-Test Split
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================================
# 4. TF-IDF
# =========================================

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)


print("\nTF-IDF training shape:")
print(X_train_tfidf.shape)

print("TF-IDF testing shape:")
print(X_test_tfidf.shape)


# =========================================
# 5. Train Naive Bayes
# =========================================

model = MultinomialNB()

model.fit(
    X_train_tfidf,
    y_train
)

print("\nNaive Bayes training completed!")


# =========================================
# 6. Prediction
# =========================================

y_pred = model.predict(
    X_test_tfidf
)


# =========================================
# 7. Accuracy
# =========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n" + "=" * 60)
print("NAIVE BAYES MODEL PERFORMANCE")
print("=" * 60)

print("\nAccuracy:", accuracy)

print("\nAccuracy percentage:",
      round(accuracy * 100, 2), "%")


# =========================================
# 8. Classification Report
# =========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# =========================================
# 9. Confusion Matrix
# =========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)