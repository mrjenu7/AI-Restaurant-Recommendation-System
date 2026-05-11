import joblib
import numpy as np

model = joblib.load('models/restaurant_model.pkl')
encoder = joblib.load('models/cuisine_encoder.pkl')

print(' Restaurant Recommendation System')

#User input:
cuisine = input('Prereferred Cuisine: ')
rating = float(input('Minimun Rating (0-5):'))
price_level = int(input('Price level (1-4):'))
cost_for_two = int(input('Average Cost for two: '))

#Encode cuisine:
cuisine_encoded = encoder.transform([cuisine])[0]

#input:

input_data = np.array([
    [
        cuisine_encoded,
        rating,
        price_level,
        cost_for_two
    ]
])

recommendation = model.predict(input_data)

print("\nRecommended Restaurant:")
print(recommendation[0])