# app.py

import streamlit as st
from transformers import pipeline

# Load sentiment analysis pipeline with RoBERTa model
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment"
    )

emotion = load_model()

# Streamlit UI
st.title("Sentiment Analysis App")
st.write("Analyze user text using RoBERTa model")

# User input
user_input = st.text_area("Enter your text")

# Analyze button
if st.button("Analyze Sentiment"):

    if user_input.strip() != "":

        result = emotion(user_input)

        label = result[0]['label']
        score = result[0]['score']

        # Display result
        st.subheader("Prediction")
        st.write(f"Sentiment: {label}")
        st.write(f"Confidence Score: {score:.4f}")

    else:
        st.warning("Please enter some text.")