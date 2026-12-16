
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import plotly.express as px

from pathlib import Path

from data_preprocessing import FEATURES, MODEL_DIR


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="TDS Score Predictor",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ---------------- LOAD MODELS AND METRICS ----------------

@st.cache_resource
def load_models():

    models = {
        "Linear Regression": joblib.load(
            MODEL_DIR / "linear_regression.pkl"
        ),

        "Random Forest Regressor": joblib.load(
            MODEL_DIR / "random_forest_regressor.pkl"
        ),

        "Decision Tree": joblib.load(
            MODEL_DIR / "decision_tree_classifier.pkl"
        ),

        "Random Forest Classifier": joblib.load(
            MODEL_DIR / "random_forest_classifier.pkl"
        )
    }

    return models


@st.cache_data
def load_metrics():

    metrics_path = MODEL_DIR / "model_metrics.json"

    with open(metrics_path, "r") as file:
        return json.load(file)


models = load_models()
metrics = load_metrics()


# ---------------- Student Initial Data ------------
STUDENT_NAME = "Lakshay Nayan"

ROUND1_SCORE = 80
ROUND2_SCORE = 80

CURRENT_AVERAGE = (ROUND1_SCORE + ROUND2_SCORE) / 2

# ---------------- HELPER FUNCTIONS ----------------

def get_category(score):

    if score >= 80:
        return "High"
    elif score >= 60:
        return "Average"
    else:
        return "Low"


def get_input_features(round1, round2):

    return pd.DataFrame([{
        "round1": round1,
        "round2": round2,
        "round1_attempted": int(round1 != -50),
        "round2_attempted": int(round2 != -50)
    }])[FEATURES]

def round_score(score):
    if score < 0:
        return -50 if score <= -25 else 0

    return int(np.clip(5 * round(score / 5), 0, 100))

# ---------------- SIDEBAR ----------------

st.sidebar.title("TDS Score Predictor")

page = st.sidebar.radio(
    "Navigate",
    [
        "Student Prediction",
        "Model Comparison & Visualization",
        "What-If Simulator", 
        "About the Data"
    ]
)


# ---------------- STUDENT PREDICTION ----------------


if page == "Student Prediction":

    st.title("🎓 Student Performance Dashboard")

    st.write(
        "Your personal performance overview and "
        "machine learning-based future score predictions."
    )

    # ---------------------------------
    # PERSONAL DETAILS AND ACTUAL SCORES
    # ---------------------------------

    st.subheader("Your Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Student Name", STUDENT_NAME)
    col2.metric("Round 1 Score", ROUND1_SCORE)
    col3.metric("Round 2 Score", ROUND2_SCORE)

    st.metric("Current Average", f"{CURRENT_AVERAGE:.2f}")

    st.divider()

    # ---------------------------------
    # ML PREDICTIONS
    # ---------------------------------

    st.subheader("ML-Based Future Predictions")

    selected_model = st.selectbox(
        "Choose Regression Model",
        ["Linear Regression", "Random Forest Regressor"]
    )

    input_data = get_input_features(
        ROUND1_SCORE,
        ROUND2_SCORE
    )

    model_predictions = models[selected_model].predict(
        input_data
    )[0]

    predicted_scores = [
        round(float(score))
        for score in model_predictions
    ]

    predicted_r3, predicted_r4, predicted_r5 = predicted_scores

    predicted_final_average = (
        ROUND1_SCORE
        + ROUND2_SCORE
        + predicted_r3
        + predicted_r4
        + predicted_r5
    ) / 5

    predicted_category = get_category(predicted_final_average)

    # Display predicted scores

    col1, col2, col3 = st.columns(3)

    col1.metric("Predicted Round 3", predicted_r3)
    col2.metric("Predicted Round 4", predicted_r4)
    col3.metric("Predicted Round 5", predicted_r5)

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted Final Average",
        f"{predicted_final_average:.2f}"
    )

    col2.metric(
        "Predicted Performance Category",
        predicted_category
    )

    st.caption(
        f"These predictions are generated using your actual "
        f"Round 1 and Round 2 scores with {selected_model}."
    )

    st.divider()

    st.subheader("📊 Actual vs Predicted Performance")

    performance_data = pd.DataFrame({
        "Round": ["Round 1", "Round 2", "Round 3", "Round 4", "Round 5"],
        "Score": [
            ROUND1_SCORE,
            ROUND2_SCORE,
            predicted_r3,
            predicted_r4,
            predicted_r5
        ],
        "Type": [
            "Actual",
            "Actual",
            "Predicted",
            "Predicted",
            "Predicted"
        ]
    })

    fig = px.bar(
        performance_data,
        x="Round",
        y="Score",
        color="Type",
        text="Score",
        title="Your Actual and Predicted Scores",
        color_discrete_map={
            "Actual": "#3498db",
            "Predicted": "#2ecc71"
        }
    )

    fig.update_layout(
        yaxis=dict(range=[0, 100]),
        showlegend=True
    )

    st.plotly_chart(fig, use_container_width=True)


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Comparison & Visualization":

    st.title("📈 Model Performance Comparison")

    st.info(
        "All evaluation metrics below are calculated "
        "on the held-out synthetic test dataset."
    )

    
    st.subheader("Regression Models")

    regression_results = metrics["regression"]

    for model_name, round_results in regression_results.items():
        st.markdown(f"### {model_name}")

        table = pd.DataFrame(round_results).T
        st.dataframe(table, use_container_width=True)

    # Prepare data for visual comparison
    comparison_data = []

    for model_name, round_results in regression_results.items():
        for round_name, scores in round_results.items():
            comparison_data.append({
                "Model": model_name,
                "Round": round_name,
                "MAE": scores["MAE"],
                "RMSE": scores["RMSE"],
                "R2": scores["R2"]
            })

    comparison_df = pd.DataFrame(comparison_data)

    st.markdown("### Regression Metrics Comparison")

    metric_choice = st.selectbox(
        "Choose metric to compare",
        ["MAE", "RMSE", "R2"]
    )

    chart_data = comparison_df.pivot(
        index="Round",
        columns="Model",
        values=metric_choice
    )

    plot_df = chart_data.rename_axis("Round").reset_index()

    fig = px.bar(
        plot_df,
        x="Round",
        y=chart_data.columns.tolist(),
        barmode="group",
        title=f"{metric_choice} Comparison Across Rounds",
        labels={
            "value": metric_choice,
            "variable": "Model"
        }
    )

    st.plotly_chart(fig, use_container_width=True)


    if metric_choice in ["MAE", "RMSE"]:
        st.caption("Lower values indicate better performance.")
    else:
        st.caption("Higher values indicate better performance.")


    st.subheader("Classification Models")

    classification_results = metrics["classification"]

    classification_comparison = pd.DataFrame([
        {
            "Model": model_name,
            "Accuracy": result["Accuracy"],
            "Precision": result["Precision"],
            "Recall": result["Recall"],
            "F1 Score": result["F1 Score"]
        }
        for model_name, result in classification_results.items()
    ])

    st.markdown("### Classification Metrics Comparison")

    classification_plot = classification_comparison.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        classification_plot,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Classification Model Comparison",
        text_auto=".1%"
    )

    fig.update_layout(yaxis_tickformat=".0%")

    st.plotly_chart(fig, use_container_width=True)

    for model_name, result in classification_results.items():

        st.markdown(f"### {model_name}")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{result['Accuracy']:.1%}")
        c2.metric("Precision", f"{result['Precision']:.1%}")
        c3.metric("Recall", f"{result['Recall']:.1%}")
        c4.metric("F1 Score", f"{result['F1 Score']:.1%}")

        matrix = pd.DataFrame(
            result["Confusion Matrix"],
            index=result["Class Labels"],
            columns=result["Class Labels"]
        )

        
        st.write("Confusion Matrix (Actual vs Predicted)")
        st.caption(
            "Rows represent actual categories, while columns represent "
            "predicted categories. Diagonal values indicate correct predictions."
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={
                "x": "Predicted Category",
                "y": "Actual Category",
                "color": "Students"
            },
            aspect="auto"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Best Regression Model")

        for round_name, row in chart_data.iterrows():

            if metric_choice in ["MAE", "RMSE"]:
                best_model = row.idxmin()
            else:
                best_model = row.idxmax()

            st.write(f"**{round_name}:** {best_model}")



# ---------------- WHAT-IF SIMULATOR ----------------


elif page == "What-If Simulator":

    st.title("🧪 What-If Score Simulator")

    st.write(
        "Enter your Round 1 and Round 2 scores, then experiment "
        "with different Round 3, Round 4 and Round 5 scores "
        "to calculate your final average and category."
    )

    st.info(
        "This simulator uses plain arithmetic, not machine learning. "
        "It does not affect your personal ML predictions."
    )

    # ---------------------------------
    # ROUND 1 AND ROUND 2 INPUTS
    # ---------------------------------

    st.subheader("Enter Your Existing Scores")

    col1, col2 = st.columns(2)

    with col1:

        r1_not_attempted = st.checkbox(
            "Round 1 not attempted (-50)",
            key="sim_r1_not_attempted"
        )

        r1_value = st.number_input(
            "Round 1 Score",
            min_value=0,
            max_value=100,
            value=80,
            step=5,
            disabled=r1_not_attempted,
            key="sim_r1_score"
        )

    with col2:

        r2_not_attempted = st.checkbox(
            "Round 2 not attempted (-50)",
            key="sim_r2_not_attempted"
        )

        r2_value = st.number_input(
            "Round 2 Score",
            min_value=0,
            max_value=100,
            value=80,
            step=5,
            disabled=r2_not_attempted,
            key="sim_r2_score"
        )

    sim_r1 = -50 if r1_not_attempted else int(r1_value)
    sim_r2 = -50 if r2_not_attempted else int(r2_value)

    st.divider()

    # ---------------------------------
    # FUTURE ROUND SCORE INPUTS
    # ---------------------------------

    st.subheader("Enter Hypothetical Future Scores")

    col1, col2, col3 = st.columns(3)

    with col1:
        sim_r3 = st.slider(
            "Round 3",
            min_value=-50,
            max_value=100,
            value=70,
            step=5
        )

    with col2:
        sim_r4 = st.slider(
            "Round 4",
            min_value=-50,
            max_value=100,
            value=70,
            step=5
        )

    with col3:
        sim_r5 = st.slider(
            "Round 5",
            min_value=-50,
            max_value=100,
            value=70,
            step=5
        )

    # ---------------------------------
    # FINAL AVERAGE AND CATEGORY
    # ---------------------------------

    sim_average = (
        sim_r1 + sim_r2 + sim_r3 + sim_r4 + sim_r5
    ) / 5

    sim_category = get_category(sim_average)

    st.divider()

    st.subheader("Simulation Results")

    a, b = st.columns(2)

    a.metric(
        "Final Average",
        f"{sim_average:.2f}"
    )

    b.metric(
        "Performance Category",
        sim_category
    )

    # ---------------------------------
    # SCORE PROGRESSION CHART
    # ---------------------------------

    simulation_chart = pd.DataFrame({
        "Round": ["Round 1", "Round 2", "Round 3", "Round 4", "Round 5"],
        "Score": [
            sim_r1,
            sim_r2,
            sim_r3,
            sim_r4,
            sim_r5
        ]
    })

    st.subheader("Simulated Score Progression")

    st.bar_chart(
        simulation_chart,
        x="Round",
        y="Score"
    )

    st.caption(
        "All scores follow the challenge rules: -50 for an "
        "unattempted round, or multiples of 5 from 0 to 100. "
        "The final average includes all five rounds."
    )

#About the Data
elif page == "About the Data":

    st.title("📊 About the Data and Methodology")

    st.write(
        "This section explains how the dataset was prepared, "
        "which features were used, how the models were trained, "
        "and what the results actually mean."
    )

    st.divider()

    st.subheader("1. Why Synthetic Data Was Used")

    st.write(
        "The available real-world data contains only two rounds "
        "of student scores. This is not enough information to "
        "reliably train and evaluate machine learning models "
        "for predicting future performance."
    )

    st.write(
        "To build and test the complete machine learning pipeline, "
        "I created a synthetic dataset containing 1,500 student "
        "records. These records are artificially generated and "
        "should not be treated as actual student results."
    )

    st.divider()

    st.subheader("2. Dataset Structure and Scoring Rules")

    st.write(
        "Each record represents one student and contains scores "
        "for five rounds, along with the final average and "
        "performance category."
    )

    st.markdown("""
    **Scoring rules followed while preparing the dataset:**
    - An attempted round can have a score from 0 to 100.
    - Scores are restricted to multiples of 5.
    - A score of `-50` represents a round that was not attempted.
    - The final average is calculated using all five rounds,
      including any `-50` penalties.
    - Note: I have removed it from predicted results so that difference is visible
    """)

    st.markdown("""
    **Performance categories:**
    - **High:** Final average of 80 or above.
    - **Average:** Final average of 60 or above but below 80.
    - **Low:** Final average below 60.
    """)

    st.divider()

    st.subheader("3. Input Features and Prediction Targets")

    st.write(
        "The models use information from only the first two rounds "
        "to estimate a student's future performance."
    )

    st.markdown("""
    **Input features:**
    - Round 1 score
    - Round 2 score
    - Round 1 attempted indicator
    - Round 2 attempted indicator

    **Regression targets:**
    - Round 3 score
    - Round 4 score
    - Round 5 score

    **Classification target:**
    - Final performance category (High, Average or Low)
    """)

    st.write(
        "The attempted indicators help the models distinguish "
        "between a student who scored zero and a student who "
        "did not attempt a round."
    )

    st.divider()

    st.subheader("4. Model Training and Testing")

    st.write(
        "The dataset was divided into two parts before model "
        "evaluation. 80% of the records were used for training "
        "and the remaining 20% were reserved for testing."
    )

    st.markdown("""
    - **Training data:** 80% of the dataset.
    - **Testing data:** 20% of the dataset.
    - **Random state:** 42, to make the split reproducible.
    """)

    st.write(
        "The test records were kept separate during training "
        "and were used to evaluate how well the models performed "
        "on unseen records."
    )

    st.divider()

    st.subheader("5. Preventing Data Leakage")

    st.write(
        "Only Round 1 and Round 2 information, including their "
        "attempted indicators, is provided to the prediction models. "
        "Scores from later rounds are used as prediction targets "
        "and are not supplied as input features."
    )

    st.write(
        "This prevents the models from receiving information "
        "about future rounds that would not be available when "
        "making a real prediction."
    )

    st.divider()

    st.subheader("6. Evaluation Metrics")

    st.markdown("""
    **Regression models:**
    - MAE (Mean Absolute Error)
    - MSE (Mean Squared Error)
    - RMSE (Root Mean Squared Error)
    - R² (Coefficient of Determination)

    **Classification models:**
    - Accuracy
    - Precision
    - Recall
    - F1-score (weighted average across the three classes)
    - Confusion Matrix
    """)

    st.divider()

    st.subheader("7. Why Predicted Categories May Differ")

    st.write(
        "The classification model predicts a category directly "
        "from the Round 1 and Round 2 inputs. Separately, the "
        "application calculates another category using the "
        "average of the predicted scores."
    )

    st.write(
        "These two results may differ because the classifier "
        "learns category patterns from the training data, while "
        "the calculated category follows the fixed average "
        "thresholds of 60 and 80."
    )

    st.divider()

    st.subheader("8. Limitations of the Dataset")

    st.warning(
        "The dataset is synthetic, not a collection of 1,500 "
        "real student records."
    )

    st.write(
        "The models learn patterns present in the artificially "
        "generated data. Therefore, their evaluation scores show "
        "how the models perform on this dataset, but do not prove "
        "that they will achieve the same accuracy on real student "
        "scores."
    )

    st.write(
        "The results should be treated as an experimental "
        "demonstration of the machine learning workflow. "
        "Training with a larger collection of real student data "
        "would be necessary to assess real-world performance."
    )



#.\.venv\Scripts\python.exe -m streamlit run app.py
