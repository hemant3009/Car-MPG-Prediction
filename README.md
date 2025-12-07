# Car-MPG-Prediction

# 🚗 Car MPG Prediction App — Machine Learning Project

A complete end-to-end ML project that predicts a car’s fuel efficiency (MPG) based on its technical specifications.

---

## 🔍 Features
- Predicts MPG instantly using user input
- Built with **Streamlit** for real-time web interaction
- Based on **Auto MPG** dataset (UCI/Kaggle)
- Clean and scalable machine learning pipeline

---

## 🧠 Tech Stack
| Stage | Tools Used |
|------|------------|
| Data Handling | Pandas, NumPy |
| Model Training | Linear Regression (Scikit-learn) |
| Feature Scaling | StandardScaler |
| Deployment | Streamlit |

---

## 📊 Input Parameters & Units

| Feature | Unit |
|--------|------|
| Cylinders | Count |
| Displacement | Cubic Inches (cu-in) |
| Horsepower | HP |
| Weight | Pounds (lbs) |
| Acceleration (0–60 mph) | Seconds |
| Model Year | 1970–1982 |
| Origin | 1: USA, 2: Europe, 3: Japan |

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/<your-username>/car-mpg-prediction.git
cd car-mpg-prediction
pip install -r requirements.txt
streamlit run app.py
