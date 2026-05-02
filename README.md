# 🚀 Social Media Sentiment Analysis Dashboard (ML + BERT)

## 📌 Overview
This project is an end-to-end AI-powered system that analyzes social media text and classifies sentiment into **Positive, Negative, and Neutral** categories.

It simulates how companies monitor customer feedback, brand perception, and social media engagement.

---

## 🎯 Problem Statement
Organizations receive massive amounts of unstructured text data from social media platforms. Understanding customer sentiment manually is inefficient.

This project automates sentiment detection using **Machine Learning and Deep Learning (BERT)**.

---

## 💼 Industry Relevance
Used in:
- Brand monitoring (Amazon, Flipkart)
- Customer feedback analysis (Zomato, Swiggy)
- Product reviews (e-commerce)
- Social media analytics
- Public opinion tracking

---

## 🧠 Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- NLTK (NLP)
- Streamlit
- Plotly
- WordCloud
- PyTorch
- HuggingFace Transformers (BERT)

---

## ⚙️ Features

### 🔹 Machine Learning Model
- TF-IDF Vectorization
- Logistic Regression

### 🔹 Deep Learning Model
- BERT (Transformer-based sentiment analysis)

### 🔹 Dashboard Features
- Real-time sentiment prediction
- Interactive charts (bar, pie, trend)
- WordCloud visualization
- Dataset upload
- Filtering (sentiment + date)
- Search functionality
- Download filtered results

---

## 🏗️ Project Architecture

```
Data → Cleaning → Preprocessing → Feature Extraction → Model → Prediction → Dashboard
```

---

## 📁 Folder Structure

```
Social-Sentiment-BERT/
│
├── data/                # Dataset
├── src/                 # ML & BERT code
├── app/                 # Streamlit dashboard
├── models/              # Saved models
├── images/              # Screenshots
├── requirements.txt
└── README.md
```

---

## ⚡ Installation

```bash
git clone https://github.com/yourusername/social-media-sentiment-dashboard.git
cd social-media-sentiment-dashboard

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train Model
```bash
python src/train.py
```

### Run Dashboard
```bash
streamlit run app/dashboard.py
```

---

## 📊 Sample Output

- Sentiment Prediction: Positive / Negative / Neutral  
- Interactive dashboard with charts  
- WordCloud insights  

---

## 🎓 Learning Outcomes
- NLP preprocessing techniques  
- ML vs BERT comparison  
- Model building & evaluation  
- Dashboard development  
- End-to-end project thinking  


---

## 👨‍💻 Author
Dhananjay Bhaskar

---

## ⭐ If you like this project, give it a star!
