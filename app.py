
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
        "What-If Simulator"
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
    # FIXED ML PREDICTIONS
    # ---------------------------------

    st.subheader("ML-Based Future Predictions")

    input_data = get_input_features(
        ROUND1_SCORE,
        ROUND2_SCORE
    )

    linear_predictions = models["Linear Regression"].predict(
        input_data
    )[0]

    predicted_scores = [
        round_score(score)
        for score in linear_predictions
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
        "These are fixed personal predictions generated using "
        "your actual Round 1 and Round 2 scores."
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
        "Experiment with different Round 1 and Round 2 "
        "scores and see how the predicted final average changes."
    )

    valid_scores = [-50] + list(range(0, 101, 5))

    col1, col2 = st.columns(2)

    with col1:
        sim_r1 = st.select_slider(
            "Round 1 Score",
            options=valid_scores,
            value=70
        )

    with col2:
        sim_r2 = st.select_slider(
            "Round 2 Score",
            options=valid_scores,
            value=70
        )

    sim_input = get_input_features(sim_r1, sim_r2)

    raw_predictions = models[
        "Linear Regression"
    ].predict(sim_input)[0]

    sim_predictions = np.array([
        round_score(score) for score in raw_predictions
    ])

    sim_average = np.mean([
        sim_r1,
        sim_r2,
        *sim_predictions
    ])

    st.subheader("Simulation Results")

    st.write("Predicted future round scores:")

    c1, c2, c3 = st.columns(3)

    c1.metric("Predicted R3", f"{sim_predictions[0]:.0f}")
    c2.metric("Predicted R4", f"{sim_predictions[1]:.0f}")
    c3.metric("Predicted R5", f"{sim_predictions[2]:.0f}")


    a, b = st.columns(2)

    a.metric("Estimated Final Average", f"{sim_average:.2f}")
    b.metric("Estimated Category", get_category(sim_average))

    st.caption(
        "This simulator uses the same regression model "
        "as the prediction page. It does not change or retrain the model."
    )

    simulation_chart = pd.DataFrame({
        "Round": ["R1", "R2", "R3", "R4", "R5"],
        "Score": [
            sim_r1,
            sim_r2,
            sim_predictions[0],
            sim_predictions[1],
            sim_predictions[2]
        ]
    })

    st.subheader("Simulated Score Progression")

    st.bar_chart(
        simulation_chart,
        x="Round",
        y="Score"
    )

#.\.venv\Scripts\python.exe -m streamlit run app.py