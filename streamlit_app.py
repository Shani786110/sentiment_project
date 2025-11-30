# D:\sentiment_project\app.py
import streamlit as st
import joblib
import os

st.set_page_config(page_title="Sentiment App", layout="centered")

MODEL_DIR = r"D:\sentiment_project\models"
MODEL_FILE = os.path.join(MODEL_DIR, "sentiment_model.pkl")
VECT_FILE  = os.path.join(MODEL_DIR, "vectorizer.pkl")

# safe loads with friendly error
try:
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECT_FILE)
except Exception as e:
    st.error(f"Could not load model/vectorizer: {e}")
    st.stop()

st.title("Social Media Sentiment Analysis")
st.write("Type a comment below and click Predict.")

user_text = st.text_area("Enter comment", height=150)

col1, col2 = st.columns([1,1])
with col1:
    if st.button("Predict"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            x = vectorizer.transform([user_text])
            pred = model.predict(x)[0]
            st.success(f"Predicted Sentiment: **{pred}**")

with col2:
    if st.button("Predict (show probs)"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            x = vectorizer.transform([user_text])
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(x)[0]
                classes = model.classes_
                # show as table
                st.table({c: float(p) for c, p in zip(classes, probs)})
                st.info(f"Top prediction: {classes[probs.argmax()]}")
            else:
                st.info("Model doesn't support probability scores.")
