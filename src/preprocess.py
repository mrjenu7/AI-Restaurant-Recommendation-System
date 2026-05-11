import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    encoder = LabelEncoder()

    df['Cuisines'] = encoder.fit_transform(df['Cuisines'])

    X = df[['Cuisines', 'Aggregate rating', 'Price range', 'Average Cost for two']]
    y = df['Name']

    return X, y, encoder