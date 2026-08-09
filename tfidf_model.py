import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


# =========================================
# 1. Load cleaned dataset
# =========================================

df = pd.read_csv(
    "dataset/cleaned_support_tickets.csv"
)

print("Dataset loaded successfully!")

print("Shape:", df.shape)


# =========================================
# 2. Select input and target
# =========================================

X = df["clean_text"]

y = df["intent"]


print("\nInput column:")
print("clean_text")

print("\nTarget column:")
print("intent")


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


print("\n" + "=" * 50)
print("TRAIN TEST SPLIT")
print("=" * 50)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# =========================================
# 4. Create TF-IDF Vectorizer
# =========================================

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000
)


# =========================================
# 5. Fit TF-IDF on training data
# =========================================

X_train_tfidf = tfidf.fit_transform(X_train)


# =========================================
# 6. Transform test data
# =========================================

X_test_tfidf = tfidf.transform(X_test)


# =========================================
# 7. Display TF-IDF information
# =========================================

print("\n" + "=" * 50)
print("TF-IDF INFORMATION")
print("=" * 50)

print("Training TF-IDF shape:")
print(X_train_tfidf.shape)

print("\nTesting TF-IDF shape:")
print(X_test_tfidf.shape)

print("\nNumber of features:")
print(len(tfidf.get_feature_names_out()))


# =========================================
# 8. Display some vocabulary
# =========================================

print("\nFirst 30 TF-IDF features:")

print(
    tfidf.get_feature_names_out()[:30]
)