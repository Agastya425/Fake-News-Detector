# app.py
import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("Fake News Detector — Mini Demo")
st.write("Paste news text or headline below. Model gives a prediction and confidence score.")

model_bundle = joblib.load(r"C:\Users\Vandita\Downloads\prject\fake_news_model.pkl")
vectorizer = model_bundle['vectorizer']
model = model_bundle['model']

text = st.text_area("Article / Headline", height=200)

if st.button("Check"):
    if not text.strip():
        st.warning("Paste some text first.")
    else:
        v = vectorizer.transform([text])
        prob = model.predict_proba(v)[0]  # [prob_real, prob_fake] if you mapped that way
        pred = model.predict(v)[0]
        label = "FAKE" if pred == 1 else "REAL"
        confidence = prob[pred]
        st.markdown(f"### Prediction: **{label}** (confidence {confidence:.2f})")
        
        # Show top contributing words (simple)
        coefs = model.coef_[0]
        feature_names = vectorizer.get_feature_names_out()
        v_arr = v.toarray()[0]
        # compute contribution = tfidf_value * coef
        contrib = v_arr * coefs
        top_idx = np.argsort(contrib)[-10:][::-1]
        top_words = [(feature_names[i], contrib[i]) for i in top_idx if v_arr[i] > 0]
        
        if top_words:
            st.write("Top contributing words to this prediction:")
            for w, c in top_words[:10]:
                st.write(f"- {w} (score {c:.4f})")
        else:
            st.write("No strong contributors found.")
