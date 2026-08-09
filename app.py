import streamlit as st
import joblib
import pandas as pd


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Support Classifier",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main title */
    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    /* Information cards */
    .info-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        text-align: center;
        margin-bottom: 20px;
    }

    .info-number {
        font-size: 28px;
        font-weight: 700;
    }

    .info-label {
        font-size: 14px;
    }

    /* Prediction box */
    .prediction-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        margin-top: 15px;
    }

    /* Response box */
    .response-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        margin-top: 15px;
        font-size: 16px;
        line-height: 1.6;
    }

    /* Footer */
    .footer {
        text-align: center;
        margin-top: 40px;
        padding: 20px;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load("svm_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    return pd.read_csv("dataset/support_tickets.csv")


try:

    model, vectorizer = load_model()
    df = load_dataset()

except Exception as e:

    st.error("Unable to load the model or dataset.")

    st.code(str(e))

    st.stop()


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_intent(message):

    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)

    return prediction[0]


# ============================================================
# GET RESPONSE
# ============================================================

def get_response(intent):

    responses = df[df["intent"] == intent]["response"]

    if len(responses) > 0:

        return responses.iloc[0]

    return "Sorry, I don't have a suggested response for this request."


# ============================================================
# GET CATEGORY
# ============================================================

def get_category(intent):

    categories = df[df["intent"] == intent]["category"]

    if len(categories) > 0:

        return categories.iloc[0]

    return "Unknown"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📌 About the Model")

    st.write(
        "This application uses Natural Language Processing "
        "(NLP) to classify customer support messages into "
        "predefined intents."
    )

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("**Algorithm:** Linear SVM")
    st.write("**Feature Extraction:** TF-IDF")
    st.write("**Accuracy:** 99.57%")
    st.write("**Number of Intents:** 27")

    st.divider()

    st.subheader("🛠️ Technologies")

    st.write("• Python")
    st.write("• Pandas")
    st.write("• Scikit-learn")
    st.write("• TF-IDF")
    st.write("• Linear SVM")
    st.write("• Streamlit")

    st.divider()

    st.subheader("💡 How it works")

    st.write(
        """
        1. Enter a customer message.
        2. The message is converted into TF-IDF features.
        3. Linear SVM predicts the customer intent.
        4. A suitable response is retrieved from the dataset.
        """
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">💬 Customer Support Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered customer intent classification using NLP and Machine Learning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# INFORMATION CARDS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.markdown(
        """
        <div class="info-card">
            <div class="info-number">99.57%</div>
            <div class="info-label">Model Accuracy</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with col2:

    st.markdown(
        """
        <div class="info-card">
            <div class="info-number">27</div>
            <div class="info-label">Customer Intents</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with col3:

    st.markdown(
        """
        <div class="info-card">
            <div class="info-number">26K+</div>
            <div class="info-label">Support Tickets</div>
        </div>
        """,
        unsafe_allow_html=True
    )


with col4:

    st.markdown(
        """
        <div class="info-card">
            <div class="info-number">SVM</div>
            <div class="info-label">Best Model</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# CUSTOMER MESSAGE SECTION
# ============================================================

st.subheader("📝 Enter Customer Message")

message = st.text_area(
    "Customer message",
    placeholder=(
        "Example: I forgot my password and cannot access my account."
    ),
    height=130,
    label_visibility="collapsed"
)


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

st.write("**💡 Try an example:**")

example_col1, example_col2, example_col3 = st.columns(3)

with example_col1:

    if st.button(
        "🔐 Forgot password",
        use_container_width=True
    ):

        st.session_state["message"] = "I forgot my password"


with example_col2:

    if st.button(
        "📦 Track order",
        use_container_width=True
    ):

        st.session_state["message"] = "Where can I track my order?"


with example_col3:

    if st.button(
        "❌ Cancel order",
        use_container_width=True
    ):

        st.session_state["message"] = "I want to cancel my order"


# Use selected example
if "message" in st.session_state:

    message = st.session_state["message"]

    st.text_area(
        "Selected example",
        value=message,
        height=100,
        disabled=True
    )


# ============================================================
# BUTTONS
# ============================================================

button_col1, button_col2 = st.columns(2)

with button_col1:

    predict_button = st.button(
        "🔍 Predict Intent",
        use_container_width=True
    )


with button_col2:

    clear_button = st.button(
        "🗑️ Clear",
        use_container_width=True
    )


# ============================================================
# CLEAR BUTTON
# ============================================================

if clear_button:

    if "message" in st.session_state:

        del st.session_state["message"]

    st.rerun()


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    if not message or not message.strip():

        st.warning(
            "⚠️ Please enter a customer message before predicting."
        )

    else:

        with st.spinner("Analyzing customer message..."):

            intent = predict_intent(message)

            response = get_response(intent)

            category = get_category(intent)


        st.success("✅ Prediction completed successfully!")


        # ====================================================
        # RESULT COLUMNS
        # ====================================================

        result_col1, result_col2 = st.columns(2)


        # ====================================================
        # INTENT
        # ====================================================

        with result_col1:

            st.markdown(
                '<div class="prediction-box">',
                unsafe_allow_html=True
            )

            st.subheader("🎯 Predicted Intent")

            st.info(intent)

            st.markdown(
                f"**Category:** `{category}`"
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


        # ====================================================
        # MODEL
        # ====================================================

        with result_col2:

            st.markdown(
                '<div class="prediction-box">',
                unsafe_allow_html=True
            )

            st.subheader("🤖 Model Used")

            st.success("Linear SVM")

            st.write("**Accuracy:** 99.57%")

            st.write("**Feature Extraction:** TF-IDF")

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


        # ====================================================
        # RESPONSE
        # ====================================================

        st.subheader("💬 Suggested Customer Response")

        st.markdown(
            f"""
            <div class="response-box">
                {response}
            </div>
            """,
            unsafe_allow_html=True
        )


        # ====================================================
        # PROCESS INFORMATION
        # ====================================================

        st.divider()

        st.subheader("🔄 Classification Process")

        process1, process2, process3, process4 = st.columns(4)

        with process1:

            st.metric(
                "Step 1",
                "Input"
            )

        with process2:

            st.metric(
                "Step 2",
                "TF-IDF"
            )

        with process3:

            st.metric(
                "Step 3",
                "SVM"
            )

        with process4:

            st.metric(
                "Step 4",
                "Intent"
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        💬 <b>Customer Support Classifier</b><br>
        NLP + TF-IDF + Linear SVM + Streamlit<br><br>
        Built as a Machine Learning / NLP project
    </div>
    """,
    unsafe_allow_html=True
)