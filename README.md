# TDS Student Score Prediction System

## Project Overview

The TDS Student Score Prediction System is a Machine Learning-based web application designed to predict students' future round scores based on their Round 1 and Round 2 performance.

The application uses regression and classification algorithms to estimate future scores, predict final averages, and classify students into performance categories.

It also provides an interactive What-If Simulator that allows users to experiment with different scores and observe changes in predicted performance.

**Note:** The current models are trained on synthetic data. Predictions are experimental and should not be treated as verified real-world student performance.

## Features

- Predict Round 3, Round 4, and Round 5 scores.
- Calculate predicted final average.
- Classify students into Low, Average, and High categories.
- Compare regression models using evaluation metrics.
- Compare classification models using evaluation metrics and confusion matrices.
- Display regression evaluation metrics.
- Visualize classification performance using confusion matrices.
- Interactive What-If Simulator.
- Score progression charts and visualizations.

## Machine Learning Algorithms

### Regression
1. Linear Regression
2. Random Forest Regressor

### Classification
1. Decision Tree Classifier
2. Random Forest Classifier

## Performance Evaluation

### Regression Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Classification Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

All reported evaluation metrics are calculated on a held-out test split of the synthetic dataset.

## Dataset

The project currently uses a synthetic dataset containing 1,500 student records.

Each record includes:
- Student ID
- Round 1 Score
- Round 2 Score
- Round 3 Score
- Round 4 Score
- Round 5 Score
- Final Average
- Performance Category

### Scoring Rules

- Scores range from 0 to 100 in multiples of 5.
- A score of -50 represents a round that was not attempted.
- The final average includes all five rounds, including any -50 penalty.

### Performance Categories

| Category | Final Average |
|---|---|
| High | 80 or above |
| Average | 60 to below 80 |
| Low | Below 60 |

## Technologies Used

- Python
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Joblib

## Project Structure

```text
TDS Project - 3/
│
├── data/
│   ├── scores.csv
│   └── synthetic_scores.csv
│
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest_regressor.pkl
│   ├── decision_tree_classifier.pkl
│   ├── random_forest_classifier.pkl
│   └── model_metrics.json
│
├── app.py
├── data_preprocessing.py
├── train_models.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Lakshay-Nayan/TDS-Student-Score-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd "TDS Project - 3"
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Models (Optional)

```bash
python train_models.py
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Future Improvements

- Train models using real historical student performance data.
- Improve prediction accuracy and generalization.
- Explore additional machine learning algorithms.
- Improve prediction quality across future rounds.
- Deploy the application for public access.

## Disclaimer

This project is an experimental machine learning application developed for the TDS Society project challenge. Since the current training dataset is synthetic, its predictions and evaluation metrics do not establish real-world predictive accuracy.
