import joblib 
from sklearn.neighbors import KNeighborsClassifier

from preprocess import load_data, preprocess_data

#LOad data:
df = load_data('data/restaurants.csv')

# Preprocess
X, y, encoder = preprocess_data(df)

#Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

#Save model and encoder
joblib.dump(model, 'models/restaurant_model.pkl')
joblib.dump(encoder, 'models/cuisine_encoder.pkl')

print("Restaurant Recommendation model Trained Successfully!")

