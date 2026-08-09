import pandas as pd
import re


# =========================================
# 1. Load dataset
# =========================================

df = pd.read_csv("dataset/support_tickets.csv")


# =========================================
# 2. Text cleaning function
# =========================================

def clean_text(text):

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove placeholders such as
    # {{Order Number}}
    text = re.sub(r"\{\{.*?\}\}", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =========================================
# 3. Apply cleaning
# =========================================

df["clean_text"] = df["instruction"].apply(clean_text)


# =========================================
# 4. Display before and after
# =========================================

print("=" * 60)
print("BEFORE AND AFTER TEXT CLEANING")
print("=" * 60)

for i in range(5):

    print("\nOriginal:")
    print(df["instruction"].iloc[i])

    print("Cleaned:")
    print(df["clean_text"].iloc[i])


# =========================================
# 5. Check missing values
# =========================================

print("\n" + "=" * 60)
print("MISSING VALUES IN CLEANED TEXT")
print("=" * 60)

print(df["clean_text"].isnull().sum())


# =========================================
# 6. Save cleaned dataset
# =========================================

df.to_csv(
    "dataset/cleaned_support_tickets.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")