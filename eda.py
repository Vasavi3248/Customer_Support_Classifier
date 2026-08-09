import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================
# Load dataset
# =========================================

df = pd.read_csv("dataset/support_tickets.csv")


# =========================================
# Basic information
# =========================================

print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumns:")
print(df.columns.tolist())


# =========================================
# Missing values
# =========================================

print("\n" + "=" * 50)
print("MISSING VALUES")
print("=" * 50)

print(df.isnull().sum())


# =========================================
# Duplicate values
# =========================================

print("\n" + "=" * 50)
print("DUPLICATE ROWS")
print("=" * 50)

print(df.duplicated().sum())


# =========================================
# Category distribution
# =========================================

print("\n" + "=" * 50)
print("CATEGORY DISTRIBUTION")
print("=" * 50)

print(df["category"].value_counts())


# =========================================
# Intent distribution
# =========================================

print("\n" + "=" * 50)
print("INTENT DISTRIBUTION")
print("=" * 50)

print(df["intent"].value_counts())


# =========================================
# Number of unique values
# =========================================

print("\nNumber of categories:",
      df["category"].nunique())

print("Number of intents:",
      df["intent"].nunique())


# =========================================
# CATEGORY PLOT
# =========================================

plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    y="category",
    order=df["category"].value_counts().index
)

plt.title("Customer Support Tickets by Category")

plt.xlabel("Number of Tickets")

plt.ylabel("Category")

plt.tight_layout()

plt.show()


# =========================================
# INTENT PLOT
# =========================================

plt.figure(figsize=(12, 10))

intent_counts = df["intent"].value_counts()

sns.barplot(
    x=intent_counts.values,
    y=intent_counts.index
)

plt.title("Customer Support Tickets by Intent")

plt.xlabel("Number of Tickets")

plt.ylabel("Intent")

plt.tight_layout()

plt.show()
