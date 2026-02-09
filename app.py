import streamlit as st
import pickle
import numpy as np

# Load saved model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

categories = [
    'sci.space',
    'comp.graphics',
    'rec.sport.baseball',
    'talk.politics.misc'
]

st.set_page_config(page_title="Document Classifier", page_icon="📄")

st.title("📄 Document Classification System")
st.write("Enter a document below to classify it into a category.")

# Text input
user_input = st.text_area("Enter your text here:")

if st.button("Predict Category"):

    if user_input.strip() != "":
        vector = vectorizer.transform([user_input])
        prediction = model.predict(vector)[0]
        probability = np.max(model.predict_proba(vector)) * 100

        st.success(f"Predicted Category: {categories[prediction]}")
        st.info(f"Confidence Level: {probability:.2f}%")

    else:
        st.warning("Please enter some text before predicting.")

# python -m streamlit run app.py