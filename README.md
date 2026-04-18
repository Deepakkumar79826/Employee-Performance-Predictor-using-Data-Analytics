# Employee Performance Predictor using Data Analytics

A beginner-friendly but industry-oriented machine learning project that predicts employee performance categories using synthetic HR analytics data.

## Project Goals
- Build a realistic HR analytics project for placements and internships.
- Use synthetic data when real company HR data is not available.
- Show an end-to-end data analytics and machine learning workflow.
- Generate business insights for HR and management.

## Features
- Synthetic employee dataset generation
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Multi-class employee performance prediction
- Model evaluation using accuracy and confusion matrix
- Feature importance analysis
- Business insights and HR use case simulation

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Scikit-learn, Joblib

## Folder Structure
```text
Employee-Performance-Predictor/
│
├── data/
├── notebooks/
├── src/
│   ├── data_generator.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── models/
├── outputs/
├── images/
├── README.md
├── requirements.txt
└── main.py
```

## How to Run
```bash
pip install -r requirements.txt
python main.py
```

## Output Files
- `data/employee_performance_data.csv`
- `models/performance_predictor.pkl`
- `models/label_encoder.pkl`
- `outputs/confusion_matrix.png`
- `outputs/feature_importance.png`
- `outputs/performance_distribution.png`
- `outputs/metrics.json`

## Business Value
This project helps simulate how HR teams can identify high performers, detect low performance risk, plan training strategies, and support employee development decisions.
