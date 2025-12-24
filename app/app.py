import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Page config
st.set_page_config(
    page_title="Xbox Game Sales Predictor",
    page_icon="🎮",
    layout="centered"
)

# Title
st.title("🎮 Xbox Game Sales Prediction App")
st.write("Predict global sales of Xbox games using Machine Learning.")

# Load dataset (for encoders)
df = pd.read_csv("data/vgsales.csv")
df = df[df['Platform'].isin(['X360', 'XB'])]
df = df.dropna(subset=['Year'])
df['Year'] = df['Year'].astype(int)

# Feature engineering (must match training)
df['Publisher_Avg_Sales'] = df.groupby('Publisher')['Global_Sales'].transform('mean')
df['Genre_Avg_Sales'] = df.groupby('Genre')['Global_Sales'].transform('mean')
df['Years_Since_Release'] = 2025 - df['Year']

# Prepare encoders
platform_le = LabelEncoder()
genre_le = LabelEncoder()
publisher_le = LabelEncoder()

df['Platform'] = platform_le.fit_transform(df['Platform'])
df['Genre'] = genre_le.fit_transform(df['Genre'])
df['Publisher'] = publisher_le.fit_transform(df['Publisher'])

# Load trained model
model = joblib.load("models/rf_xbox_sales_model.pkl")

# ---------------- USER INPUT ----------------

st.subheader("📊 Enter Game Details")

platform = st.selectbox("Platform", ['X360', 'XB'])
genre = st.selectbox("Genre", sorted(df['Genre'].unique()))
publisher = st.selectbox("Publisher", sorted(df['Publisher'].unique()))
year = st.slider("Release Year", 2000, 2020, 2010)

# Encode inputs
platform_encoded = platform_le.transform([platform])[0]
genre_encoded = genre
publisher_encoded = publisher

# Get engineered values
publisher_avg = df[df['Publisher'] == publisher]['Publisher_Avg_Sales'].mean()
genre_avg = df[df['Genre'] == genre]['Genre_Avg_Sales'].mean()
years_since_release = 2025 - year

# Create input dataframe
input_data = pd.DataFrame({
    'Platform': [platform_encoded],
    'Year': [year],
    'Genre': [genre_encoded],
    'Publisher': [publisher_encoded],
    'Publisher_Avg_Sales': [publisher_avg],
    'Genre_Avg_Sales': [genre_avg],
    'Years_Since_Release': [years_since_release]
})

# Prediction
if st.button("🚀 Predict Sales"):
    prediction = model.predict(input_data)[0]
    st.success(f"💰 Predicted Global Sales: **{prediction:.2f} million units**")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Machine Learning & Streamlit")