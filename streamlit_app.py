import streamlit as st
import httpx


st.title("Sentiment Analysis")

with st.form("sentiment_form"):
    review = st.text_area("Movie review")
    submitted = st.form_submit_button("Analyze")

if submitted:
    if not review.strip():
        st.error("Please enter a movie review before analyzing.")
    else:
        try:
            response = httpx.post(
                url="http://127.0.0.1:8000/predict",
                json={"text": review},
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.RequestError as exc:
            print(type(exc).__name__)
            st.error("Could not reach the prediction API. Please try again.")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 422:
                st.error("The API rejected the review.")
            else:
                st.error("The prediction API returned an error. Please try again.")
        else:
            result = response.json()
            st.text(f"Prediction: {result['prediction']}")
            st.text(f"Positive probability: {result['positive_probability']:.2%}")
            st.text(f"Model: {result['model_id']}")
            st.text(f"Model version: {result['model_version']}")
