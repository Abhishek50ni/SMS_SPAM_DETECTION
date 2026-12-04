import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

@st.cache_resource
def download_nltk_data():
    nltk.download("punkt_tab")
    nltk.download("punkt")
    nltk.download("stopwords")

download_nltk_data()


# -------------------- Page Config -------------------- #
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="centered"
)

# -------------------- Load Model -------------------- #
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# -------------------- NLTK -------------------- #
ps = PorterStemmer()

# -------------------- Text Preprocessing -------------------- #
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []

    # Remove Special Characters
    for word in text:
        if word.isalnum():
            y.append(word)

    text = y[:]
    y.clear()

    # Remove Stopwords & Punctuation
    for word in text:
        if word not in stopwords.words('english') and word not in string.punctuation:
            y.append(word)

    text = y[:]
    y.clear()

    # Stemming
    for word in text:
        y.append(ps.stem(word))

    return " ".join(y)

# -------------------- Sidebar -------------------- #
st.sidebar.title("📌 About Project")

st.sidebar.write("""
### AI SMS & Email Spam Detector

**Machine Learning Model:** Extra Trees Classifier

**Vectorizer:** TF-IDF

**Libraries Used**
- Scikit-Learn
- NLTK
- Streamlit
- Pandas
""")

st.sidebar.markdown("---")

st.sidebar.subheader("🧪 Sample Messages")

st.sidebar.info(
"""Spam Example:
Congratulations!
You have won ₹50,000.
Claim now!

----------------------------

Ham Example:
Hey bro,
Are we meeting at 7 PM today?
"""
)

# -------------------- Main Page -------------------- #

st.title("📩 AI SMS & Email Spam Detector")

st.markdown(
"Detect whether an **Email or SMS** is **Spam** or **Not Spam** using Machine Learning."
)

st.divider()

input_sms = st.text_area(
    "✉️ Enter your message below",
    height=180,
    placeholder="Type or paste your message here..."
)

# -------------------- Prediction -------------------- #

if st.button("🔍 Predict", use_container_width=True):

    if input_sms.strip() == "":
        st.warning("⚠ Please enter a message first.")
    else:

        with st.spinner("Analyzing message..."):

            transformed_sms = transform_text(input_sms)

            vector_input = tfidf.transform([transformed_sms])

            result = model.predict(vector_input)[0]

            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(vector_input)
                spam_prob = probability[0][1] * 100
                ham_prob = probability[0][0] * 100

        st.divider()

        # Prediction Result
        if result == 1:
            st.error("🚨 This message is likely **SPAM**")
        else:
            st.success("✅ This message is **NOT SPAM**")

        # Confidence
        if hasattr(model, "predict_proba"):

            st.subheader("📊 Prediction Confidence")

            confidence = max(spam_prob, ham_prob)

            st.progress(int(confidence))

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Spam Probability", f"{spam_prob:.2f}%")

            with col2:
                st.metric("Ham Probability", f"{ham_prob:.2f}%")

        # Processed Text
        st.subheader("📝 Processed Text")

        st.code(transformed_sms)

st.divider()

# -------------------- Model Performance -------------------- #

st.subheader("📈 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", "97.78%")

with col2:
    st.metric("Precision", "99.15%")

st.divider()

st.caption("Developed by **Abhishek Soni** 🚀")
