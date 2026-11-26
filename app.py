import streamlit as st
import tensorflow as tf
import json
import re

from pathlib import Path
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Sentiment AI",
    page_icon="💬",
    layout="centered"
)

# Model configuration
VOCAB_SIZE = 10000
MAX_LENGTH = 200
BASE_DIR = Path(__file__).resolve().parent


# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        BASE_DIR / "sentiment_rnn.keras",
        compile=False
    )


# Load word index
@st.cache_data
def load_word_index():
    with open(BASE_DIR / "word_index.json", "r") as f:
        return json.load(f)


model = load_model()
word_index = load_word_index()


# Sentiment prediction function
def predict_sentiment(review):

    words = re.findall(r"\b\w+\b", review.lower())

    encoded_review = [1]

    for word in words:
        index = word_index.get(word, -1) + 3

        if 3 <= index < VOCAB_SIZE:
            encoded_review.append(index)
        else:
            encoded_review.append(2)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LENGTH
    )

    prediction = model.predict(
        padded_review,
        verbose=0
    )[0][0]

    return float(prediction)


# Sidebar
with st.sidebar:

    st.title("About")

    st.write("""
    Sentiment AI is a deep learning application
    that classifies movie reviews into positive
    or negative sentiments.
    """)

    st.divider()

    st.subheader("Model Details")

    st.write("Algorithm: Simple RNN")
    st.write("Dataset: IMDb Movie Reviews")
    st.write("Dataset Size: 50,000 Reviews")
    st.write("Framework: TensorFlow / Keras")
    st.write("Classes: Positive and Negative")


# Main interface
st.title("💬 Sentiment AI")

st.subheader("Sentiment Analysis using RNN")

st.write(
    "Enter a movie review below to analyze its sentiment."
)

review = st.text_area(
    "Enter your review",
    placeholder="Example: This movie was absolutely amazing!",
    height=180
)


# Prediction button
if st.button(
    "Analyze Sentiment",
    type="primary",
    use_container_width=True
):

    if not review.strip():

        st.warning("Please enter a review.")

    else:

        with st.spinner("Analyzing sentiment..."):

            prediction = predict_sentiment(review)

        positive_score = prediction
        negative_score = 1 - prediction

        if prediction >= 0.5:
            sentiment = "Positive"
            confidence = positive_score
            st.success("😊 Positive Sentiment")

        else:
            sentiment = "Negative"
            confidence = negative_score
            st.error("😞 Negative Sentiment")

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Sentiment", sentiment)

        with col2:
            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.subheader("Sentiment Probability")

        st.write(f"Positive: {positive_score * 100:.2f}%")
        st.progress(positive_score)

        st.write(f"Negative: {negative_score * 100:.2f}%")
        st.progress(negative_score)


# Footer
st.divider()

st.caption(
    "Powered by Recurrent Neural Networks | "
    "TensorFlow | Streamlit"
)