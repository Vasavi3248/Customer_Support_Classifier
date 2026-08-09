# 💬 Customer Support Intent Classifier

An NLP-based Machine Learning application that automatically classifies customer support messages into predefined intents and provides a suggested customer response.

The project uses **TF-IDF for text feature extraction** and compares **Multinomial Naive Bayes** with **Linear Support Vector Machine (SVM)**. The best-performing SVM model is integrated into a **Streamlit web application** for real-time predictions.

---

## 📌 Project Overview

Customer support teams receive a large number of customer queries every day. Manually identifying the purpose of every query can be time-consuming.

This project automates the first stage of customer support by:

1. Accepting a customer message.
2. Converting the text into numerical features using TF-IDF.
3. Predicting the customer's intent using a trained Machine Learning model.
4. Identifying the corresponding support category.
5. Providing a suggested response from the dataset.

---

## 🎯 Objectives

- Automatically classify customer support queries.
- Build an NLP-based intent classification system.
- Compare Naive Bayes and Linear SVM models.
- Evaluate model performance using multiple classification metrics.
- Build an interactive Streamlit application.
- Provide real-time intent prediction and suggested responses.

---

## 📊 Dataset

The project uses a customer support ticket dataset containing:

- **26,872 records**
- **5 columns**
- **27 customer-support intents**

### Dataset Columns

| Column | Description |
|---|---|
| `flags` | Dataset metadata |
| `instruction` | Customer support message |
| `category` | Broad support category |
| `intent` | Target customer intent |
| `response` | Suggested support response |

### Example

| instruction | intent |
|---|---|
| I forgot my password | `recover_password` |
| Where can I track my order? | `track_order` |
| I want to cancel my order | `cancel_order` |
| I want a refund | `get_refund` |

---

## 🧠 NLP Approach

The project follows a standard Natural Language Processing pipeline:

```text
Customer Message
       ↓
Text Preprocessing
       ↓
TF-IDF Vectorization
       ↓
Machine Learning Model
       ↓
Predicted Intent
       ↓
Suggested Response