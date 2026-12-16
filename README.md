# TDS Student Score Prediction System

## Project Overview

The **TDS Student Score Prediction System** is a Machine Learning-based web application developed for the TDS Society ML Score Prediction Challenge.

The application predicts a student's future scores for Round 3, Round 4 and Round 5 using their Round 1 and Round 2 performance. It also estimates the final five-round average and predicts the student's overall performance category.

The project implements regression and classification algorithms, compares their performance using evaluation metrics, and provides interactive visualizations through a Streamlit web application.

It also includes an independent **What-If Simulator**, which allows users to experiment with hypothetical scores and instantly calculate their final average and performance category using arithmetic rather than machine learning.

**Important:** The models are currently trained on synthetic data. Their predictions are experimental and do not guarantee accuracy on real-world student performance.

## Features

- Predict Round 3, Round 4 and Round 5 scores using machine learning.
- Select between Linear Regression and Random Forest Regressor for personal predictions.
- Calculate the predicted final five-round average.
- Estimate the final performance category.
- Compare regression and classification model performance.
- Display regression evaluation metrics.
- Visualize classification performance using confusion matrices.
- Interactive charts for actual and predicted scores.
- Independent What-If Simulator for hypothetical score scenarios.
- Automatic calculation of final average and category in the simulator.

## Machine Learning Algorithms

### Regression Models

1. Linear Regression
2. Random Forest Regressor

Both regression models use Round 1 and Round 2 information to predict the scores for Rounds 3, 4 and 5.

### Classification Models

1. Decision Tree Classifier
2. Random Forest Classifier

Both classifiers predict the student's final performance category: Low, Average or High.

## Dataset Description

The project uses a **synthetic dataset containing 1,500 student records** because sufficient historical student performance data across all five rounds was not available.

Each record contains:

| Feature | Description |
|---|---|
| student_id | Unique student identifier |
| round1 | Round 1 score |
| round2 | Round 2 score |
| round3 | Round 3 score |
| round4 | Round 4 score |
| round5 | Round 5 score |
| final_avg | Average of all five round scores |
| category | Final performance category |

### Scoring Rules

- Attempted scores range from 0 to 100 in multiples of 5.
- A score of `-50` represents an unattempted round.
- The `-50` penalty is included when calculating the final average.
- No other negative scores are considered valid.

### Performance Categories

| Category | Final Average |
|---|---|
| High | 80 or above |
| Average | 60 to below 80 |
| Low | Below 60 |

## Feature Engineering

The models use the first two round scores as input features because the objective is to predict future performance from currently available results.

### Input Features

- `round1`
- `round2`
- `round1_attempted`
- `round2_attempted`

The attempted indicators are binary features:

- `1`: The student attempted the round.
- `0`: The student did not attempt the round.

These additional features help the models distinguish between an unattempted round and an attempted round with a score of zero.

### Regression Targets

- `round3`
- `round4`
- `round5`

### Classification Target

- `category`

The classification target is derived from the final average across all five rounds.

The final average and performance category are not used as input features for prediction.

## Data Validation and Preprocessing

Before model training, the dataset is validated to check:

- Missing values.
- Duplicate student IDs.
- Invalid score values.
- Incorrect final average calculations.
- Incorrect performance category assignments.

Attempt indicators are generated from Round 1 and Round 2 scores.

The `-50` penalty is retained as a valid score and is not treated as a missing value.

## Model Training and Testing

The dataset is divided into training and testing subsets using Scikit-learn's `train_test_split`.

### Train-Test Split

| Parameter | Value |
|---|---|
| Training data | 80% |
| Testing data | 20% |
| Random state | 42 |

A fixed random state ensures reproducibility of the train-test split.

The models are evaluated using the held-out test dataset, which is kept separate from the training process.

After evaluation, the final models are trained using the complete dataset and saved as `.pkl` files for integration into the Streamlit application.

## Model Performance Evaluation

### Regression Metrics

The regression models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted scores.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Represents prediction error in the original score scale.
- **R² Score:** Measures how well the model explains the variation in the target values.

Lower MAE, MSE and RMSE indicate smaller prediction errors, while a higher R² generally indicates a better fit.

### Classification Metrics

The classification models are evaluated using:

- **Accuracy:** Proportion of correctly classified records.
- **Precision:** Measures how many predicted instances of a category were correct.
- **Recall:** Measures how many actual instances of a category were correctly identified.
- **F1 Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Displays correct and incorrect classifications across categories.

All reported evaluation metrics are calculated on the held-out synthetic test dataset.

## Avoiding Data Leakage

To prevent data leakage:

- Only Round 1, Round 2 and their attempted indicators are used as input features.
- Round 3, Round 4 and Round 5 are used as regression targets.
- The final performance category is used as the classification target.
- Target-derived information, such as the final average and category, is not included among the model input features.
- The held-out test dataset is kept separate during model evaluation.

This ensures that the models are evaluated on records that were not used to fit them during the evaluation process.

## What-If Simulator

The application includes a separate What-If Simulator that does not use machine learning models.

Users can:

1. Enter their Round 1 and Round 2 scores.
2. Mark either round as unattempted, applying the `-50` penalty.
3. Adjust hypothetical Round 3, Round 4 and Round 5 scores using sliders.
4. Instantly view the resulting final average and performance category.
5. Visualize the simulated score progression.

The simulator calculates the average directly:

`Final Average = (R1 + R2 + R3 + R4 + R5) / 5`

All five rounds are included in the calculation, including unattempted rounds.

The simulator is completely independent of the machine learning predictions.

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
git clone YOUR_GITHUB_REPOSITORY_LINK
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

This trains the regression and classification models and saves the trained model files in the `models` directory.

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations and Future Improvements

### Current Limitations

- The dataset is synthetic rather than a large collection of verified historical student records.
- Model evaluation metrics represent performance on held-out synthetic data only.
- Predictions may differ significantly when applied to real student records.
- Synthetic-data results do not guarantee real-world predictive accuracy.

### Future Improvements

- Train and evaluate models using real historical student performance data.
- Improve prediction quality and generalization.
- Explore additional machine learning algorithms.
- Compare model performance on representative real-world datasets.
- Improve the application's visualizations and user experience.

## Disclaimer

This project is an experimental machine learning application developed for the TDS Society ML Score Prediction Challenge.

Since the current models are trained on synthetic data, their predictions and evaluation metrics should not be interpreted as evidence of verified real-world predictive accuracy. Predictions are estimates and are not guaranteed to match actual future student scores.
