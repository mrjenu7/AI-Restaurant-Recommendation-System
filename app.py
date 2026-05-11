import streamlit as st
import joblib
import numpy as np

model = joblib.load('models/restaurant_model.pkl')
encoder = joblib.load('models/cuisine_encoder.pkl')

st.title('AI Restaurant Recommendation System')

cuisine = st.selectbox(
    "Select Cuisine",
    ["Japanese", "Indian", "Chinese", "Italian", "Korean", "Mexican", "Thai", "French", "American", "Mediterranean"]
)

rating = st.slider("Minimum Rating", 1.0, 5.0, 4.0)
price_level = st.slider("Price Level", 1, 4, 2)

cost_of_two = st.slider("Average Cost for Two", 1000, 2000, 5000)

if st.button("Recommend Restaurant"):
    cuisine_encoded = encoder.transform([cuisine])[0]

    input_data = np.array([[
        cuisine_encoded,
        rating,
        price_level,
        cost_of_two
    ]])

    prediction = model.predict(input_data)

    st.success(f"Recommended Restaurant: {prediction[0]}")