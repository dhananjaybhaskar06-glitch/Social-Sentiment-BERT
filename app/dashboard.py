import streamlit as st
import pandas as pd
import pickle
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import sys
import os
import datetime

# Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.preprocess import clean_text, preprocess_text

# Load model
model = pickle.load(open("models/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

# Page config
st.set_page_config(page_title="Sentiment Analytics Pro", layout="wide")

st.title("🚀 Social Media Sentiment Analytics (Pro Dashboard)")

# ---------------------------
# 📂 Upload CSV
# ---------------------------
uploaded_file = st.file_uploader("Upload your own dataset (CSV)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data/social_media_data.csv")

# Add fake timestamp (for trend simulation)
df['date'] = pd.date_range(start="2024-01-01", periods=len(df), freq='D')

# ---------------------------
# 🎛️ FILTERS
# ---------------------------
st.sidebar.header("🔍 Filters")

selected_sentiment = st.sidebar.multiselect(
    "Select Sentiment",
    options=df['sentiment'].unique(),
    default=df['sentiment'].unique()
)

date_range = st.sidebar.date_input(
    "Select Date Range",
    [df['date'].min(), df['date'].max()]
)

filtered_df = df[
    (df['sentiment'].isin(selected_sentiment)) &
    (df['date'] >= pd.to_datetime(date_range[0])) &
    (df['date'] <= pd.to_datetime(date_range[1]))
]

# ---------------------------
# 📊 KPI CARDS
# ---------------------------
total = len(filtered_df)
positive = len(filtered_df[filtered_df['sentiment']=="positive"])
negative = len(filtered_df[filtered_df['sentiment']=="negative"])
neutral = len(filtered_df[filtered_df['sentiment']=="neutral"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Posts", total)
col2.metric("Positive 😊", positive)
col3.metric("Negative 😡", negative)
col4.metric("Neutral 😐", neutral)

st.markdown("---")

# ---------------------------
# 🧠 REAL-TIME PREDICTION
# ---------------------------
st.subheader("🧠 Real-Time Sentiment Prediction")

user_input = st.text_area("Enter text")

if st.button("Analyze"):
    text = clean_text(user_input)
    text = preprocess_text(text)
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]

    if prediction == "positive":
        st.success(f"Sentiment: {prediction} 😊")
    elif prediction == "negative":
        st.error(f"Sentiment: {prediction} 😡")
    else:
        st.warning(f"Sentiment: {prediction} 😐")

st.markdown("---")

# ---------------------------
# 📈 CHARTS
# ---------------------------
col1, col2 = st.columns(2)

# Bar chart
sentiment_counts = filtered_df['sentiment'].value_counts()
fig_bar = px.bar(
    x=sentiment_counts.index,
    y=sentiment_counts.values,
    title="Sentiment Distribution"
)
col1.plotly_chart(fig_bar, use_container_width=True)

# Pie chart
fig_pie = px.pie(
    values=sentiment_counts.values,
    names=sentiment_counts.index,
    title="Sentiment Share"
)
col2.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ---------------------------
# 📉 TREND ANALYSIS
# ---------------------------
st.subheader("📉 Sentiment Trend Over Time")

trend_df = filtered_df.groupby(['date', 'sentiment']).size().reset_index(name='count')

fig_trend = px.line(
    trend_df,
    x='date',
    y='count',
    color='sentiment',
    title="Sentiment Trends"
)

st.plotly_chart(fig_trend, use_container_width=True)

st.markdown("---")

# ---------------------------
# ☁️ WORD CLOUD
# ---------------------------
st.subheader("☁️ Word Cloud")

text_data = " ".join(filtered_df['text'])

wordcloud = WordCloud(width=800, height=400, background_color='black').generate(text_data)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")

st.pyplot(plt)

st.markdown("---")

# ---------------------------
# 🔍 SEARCH POSTS
# ---------------------------
st.subheader("🔍 Search Posts")

search_term = st.text_input("Search keyword")

if search_term:
    search_results = filtered_df[filtered_df['text'].str.contains(search_term, case=False)]
    st.write(search_results)

# ---------------------------
# ⬇️ DOWNLOAD DATA
# ---------------------------
st.subheader("⬇️ Download Filtered Data")

csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button("Download CSV", csv, "filtered_data.csv", "text/csv")

# ---------------------------
# 📌 FOOTER
# ---------------------------
st.markdown("---")
st.markdown("<center>Built with ❤️ | ML + NLP Dashboard</center>", unsafe_allow_html=True)