import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================
# 1. Load Dataset
# ============================================

df = pd.read_csv("dataset/support_tickets.csv")

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print("\nDataset shape:", df.shape)


# ============================================
# 2. Check Column Names
# ============================================

print("\nColumns:")
print(df.columns)


# ============================================
# 3. Prepare X and y
# ============================================

# Change these column names if your dataset uses different names
X = df["instruction"]
y = df["intent"]


# ============================================
# 4. Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================
# 5. TF-IDF
# ============================================

tfidf = TfidfVectorizer(
    max_features=10000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF training shape:")
print(X_train_tfidf.shape)

print("\nTF-IDF testing shape:")
print(X_test_tfidf.shape)


# ============================================
# 6. Naive Bayes
# ============================================

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

nb_predictions = nb_model.predict(X_test_tfidf)


# ============================================
# 7. SVM
# ============================================

svm_model = LinearSVC()

svm_model.fit(X_train_tfidf, y_train)

svm_predictions = svm_model.predict(X_test_tfidf)


# ============================================
# 8. Calculate Metrics
# ============================================

nb_accuracy = accuracy_score(y_test, nb_predictions)
nb_precision = precision_score(
    y_test,
    nb_predictions,
    average="weighted"
)
nb_recall = recall_score(
    y_test,
    nb_predictions,
    average="weighted"
)
nb_f1 = f1_score(
    y_test,
    nb_predictions,
    average="weighted"
)


svm_accuracy = accuracy_score(y_test, svm_predictions)
svm_precision = precision_score(
    y_test,
    svm_predictions,
    average="weighted"
)
svm_recall = recall_score(
    y_test,
    svm_predictions,
    average="weighted"
)
svm_f1 = f1_score(
    y_test,
    svm_predictions,
    average="weighted"
)


# ============================================
# 9. Print Comparison
# ============================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    f"\n{'Metric':<15}"
    f"{'Naive Bayes':<20}"
    f"{'SVM':<20}"
)

print("-" * 55)

print(
    f"{'Accuracy':<15}"
    f"{nb_accuracy * 100:.2f}%{'':<14}"
    f"{svm_accuracy * 100:.2f}%"
)

print(
    f"{'Precision':<15}"
    f"{nb_precision * 100:.2f}%{'':<14}"
    f"{svm_precision * 100:.2f}%"
)

print(
    f"{'Recall':<15}"
    f"{nb_recall * 100:.2f}%{'':<14}"
    f"{svm_recall * 100:.2f}%"
)

print(
    f"{'F1 Score':<15}"
    f"{nb_f1 * 100:.2f}%{'':<14}"
    f"{svm_f1 * 100:.2f}%"
)


# ============================================
# 10. Classification Reports
# ============================================

print("\n" + "=" * 60)
print("NAIVE BAYES CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_test, nb_predictions))


print("\n" + "=" * 60)
print("SVM CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_test, svm_predictions))


# ============================================
# 11. Accuracy Comparison Graph
# ============================================

models = ["Naive Bayes", "Linear SVM"]

accuracies = [
    nb_accuracy * 100,
    svm_accuracy * 100
]

plt.figure(figsize=(8, 5))

bars = plt.bar(models, accuracies)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.ylim(90, 100)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{accuracy:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()


# ============================================
# 12. Confusion Matrix - SVM
# ============================================

cm = confusion_matrix(y_test, svm_predictions)

plt.figure(figsize=(16, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=sorted(y.unique()),
    yticklabels=sorted(y.unique())
)

plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted Intent")
plt.ylabel("Actual Intent")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# ============================================
# 13. Final Recommendation
# ============================================

print("\n" + "=" * 60)
print("FINAL RESULT")
print("=" * 60)

if svm_accuracy > nb_accuracy:
    print(
        f"\nSVM is the best model."
        f"\nSVM Accuracy: {svm_accuracy * 100:.2f}%"
        f"\nNaive Bayes Accuracy: {nb_accuracy * 100:.2f}%"
    )
else:
    print(
        f"\nNaive Bayes is the best model."
        f"\nNaive Bayes Accuracy: {nb_accuracy * 100:.2f}%"
        f"\nSVM Accuracy: {svm_accuracy * 100:.2f}%"
    )