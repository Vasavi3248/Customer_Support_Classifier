import joblib
import pandas as pd


# ============================================
# Load trained model and TF-IDF vectorizer
# ============================================

model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# ============================================
# Load dataset
# ============================================

df = pd.read_csv("dataset/support_tickets.csv")


# ============================================
# Predict Intent
# ============================================

def predict_intent(message):

    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)

    return prediction[0]


# ============================================
# Get Response
# ============================================

def get_response(intent):

    responses = df[df["intent"] == intent]["response"]

    if len(responses) > 0:
        return responses.iloc[0]

    return "Sorry, I don't have a response for this request."


# ============================================
# Main Program
# ============================================

if __name__ == "__main__":

    print("=" * 60)
    print("CUSTOMER SUPPORT INTENT CLASSIFIER")
    print("=" * 60)

    while True:

        message = input("\nEnter customer message: ")

        if message.lower() == "exit":
            print("\nExiting application...")
            break

        intent = predict_intent(message)

        response = get_response(intent)

        print("\nPredicted Intent:")
        print(intent)

        print("\nSuggested Response:")
        print(response)

        print("-" * 60)