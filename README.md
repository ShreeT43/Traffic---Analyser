# 🚦 RoadRisk – Traffic Accident Risk Prediction

A beginner-friendly machine learning project that analyses traffic data and predicts the **risk of a road accident** from weather conditions, traffic volume and time of day.

## 📌 Problem Statement
Road accidents depend on many factors at once. This project explores how **weather**, **traffic volume** and **hour of day** relate to accidents, and trains classification models that return an accident probability and a **Low / Medium / High** risk level for a given situation.

## 📂 Dataset
`traffic_accident_data.csv` (10 records)

| Column | Description |
|---|---|
| `weather` | Weather condition code (1, 2, 3) – *add the meaning of each code here* |
| `traffic_volume` | Number of vehicles on the road |
| `hour` | Hour of the day (0–23) |
| `is_accident` | Target: 1 = accident occurred, 0 = no accident |

## 🛠️ Tech Stack
Python · pandas · NumPy · scikit-learn · Matplotlib · joblib

## ⚙️ Approach
1. **Load and validate** the data (column checks, hour range 0–23, binary target).
2. **Feature engineering** – `hour` is converted to `hour_sin` / `hour_cos` so that 23:00 and 00:00 are treated as close together.
3. **Exploratory analysis** – accident rate by weather, traffic volume vs hour, accidents by hour (plots saved to `outputs/`).
4. **Model comparison** – Logistic Regression vs Random Forest, evaluated with **Leave-One-Out cross-validation** (suited to very small datasets).
5. **Train and save** the best model, then **predict risk** for any new situation from the command line.

## 📊 Exploratory Analysis
![EDA plots](outputs/eda_plots.png)

In this dataset, no accidents occur with weather code 1, while every record with weather code 2 or 3 has an accident. Accidents also happen later in the day (hours 15–22) and at higher traffic volumes.

## 🚀 How to Run
```bash
git clone https://github.com/ShreeT43/Batch-8.git
cd Batch-8
pip install -r requirements.txt

# Run EDA, compare models, train and save the best one
python accident_risk.py

# Predict risk: weather=3, traffic_volume=280, hour=19
python accident_risk.py --predict 3 280 19
```

**Sample output**
```
Input  : weather=3, traffic_volume=280.0, hour=19
Accident probability: 97%  ->  Risk level: HIGH

Input  : weather=1, traffic_volume=120.0, hour=8
Accident probability: 9%  ->  Risk level: LOW
```

## 📁 Project Structure
```
├── accident_risk.py            # EDA, model comparison, training, prediction
├── traffic_accident_data.csv   # dataset
├── requirements.txt
├── outputs/eda_plots.png       # generated plots
└── model/                      # saved model (created when you run the script)
```

## ⚠️ Limitations
- The dataset has only **10 records**, so both models score 100% in leave-one-out validation. This only shows the data is easy to separate. It is **not** a reliable measure of real-world accuracy.
- Only three features are used. Real accident risk also depends on road type, speed, visibility, location and more.

## 🔮 Future Improvements
- Train on a larger real-world accident dataset (government open data or Kaggle).
- Add features such as road type, speed limit, day of week and location.
- Handle class imbalance and tune hyperparameters.
- Build a simple Streamlit app for live risk prediction.
