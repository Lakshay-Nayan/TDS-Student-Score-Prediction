
import json
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_preprocessing import (
    load_data,
    FEATURES,
    TARGETS,
    MODEL_DIR
)


RANDOM_STATE = 42
TEST_SIZE = 0.20

CLASS_LABELS = ["Low", "Average", "High"]


def train_and_evaluate():

    # Load and prepare data
    df = load_data()

    X = df[FEATURES]
    y_regression = df[TARGETS]
    y_classification = df["category"]

    print("\n========== ROUND CORRELATIONS ==========")

    correlation = df[
        ["round1", "round2", "round3", "round4", "round5"]
    ].corr()

    print(correlation.round(2))
    
    # Split data into training and testing sets
    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_class_train,
        y_class_test
    ) = train_test_split(
        X,
        y_regression,
        y_classification,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_classification
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": {
            "total_records": len(df),
            "training_records": len(X_train),
            "testing_records": len(X_test),
            "data_type": "Synthetic dataset",
            "features": FEATURES,
            "targets": TARGETS
        },
        "regression": {},
        "classification": {}
    }

    # 3. Define models
    regression_models = {
        "Linear Regression": LinearRegression(),

        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    }

    classification_models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }

    # 4. Evaluate regression models
    print("\n========== REGRESSION EVALUATION ==========")

    for name, model in regression_models.items():

        model.fit(X_train, y_reg_train)

        predictions = model.predict(X_test)

        model_results = {}

        for index, target in enumerate(TARGETS):

            actual = y_reg_test[target]
            predicted = predictions[:, index]

            mae = mean_absolute_error(actual, predicted)
            mse = mean_squared_error(actual, predicted)
            rmse = np.sqrt(mse)
            r2 = r2_score(actual, predicted)

            model_results[target] = {
                "MAE": float(mae),
                "MSE": float(mse),
                "RMSE": float(rmse),
                "R2": float(r2)
            }

            print(f"\n{name} - {target}")
            print(f"MAE:  {mae:.3f}")
            print(f"MSE:  {mse:.3f}")
            print(f"RMSE: {rmse:.3f}")
            print(f"R2:   {r2:.3f}")

        results["regression"][name] = model_results

    # 5. Evaluate classification models
    print("\n========== CLASSIFICATION EVALUATION ==========")

    for name, model in classification_models.items():

        model.fit(X_train, y_class_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_class_test, predictions)

        precision = precision_score(
            y_class_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_class_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_class_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        matrix = confusion_matrix(
            y_class_test,
            predictions,
            labels=CLASS_LABELS
        )

        results["classification"][name] = {
            "Accuracy": float(accuracy),
            "Precision": float(precision),
            "Recall": float(recall),
            "F1 Score": float(f1),
            "Confusion Matrix": matrix.tolist(),
            "Class Labels": CLASS_LABELS
        }

        print(f"\n{name}")
        print(f"Accuracy:  {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1 Score:  {f1:.3f}")
        print("Confusion Matrix:")
        print(matrix)

    # 6. Save evaluation metrics
    metrics_path = MODEL_DIR / "model_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nEvaluation results saved: {metrics_path}")

    # 7. Retrain final models on all available records
    print("\n========== FINAL MODEL TRAINING ==========")

    final_models = {
        "linear_regression": LinearRegression(),

        "random_forest_regressor": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),

        "decision_tree_classifier": DecisionTreeClassifier(
            max_depth=3,
            random_state=RANDOM_STATE
        ),

        "random_forest_classifier": RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            random_state=RANDOM_STATE
        )
    }

    for name, model in final_models.items():

        if "regressor" in name or "regression" in name:
            model.fit(X, y_regression)
        else:
            model.fit(X, y_classification)

        model_path = MODEL_DIR / f"{name}.pkl"
        joblib.dump(model, model_path)

        print(f"Saved final model: {model_path.name}")

    print("\nAll models evaluated and saved successfully!")
    print(f"Total records used for final training: {len(df)}")
    print("Evaluation metrics are based on the held-out test set.")
    print("IMPORTANT: Results are based on synthetic data,")
    print("not verified real student performance data.")


if __name__ == "__main__":
    train_and_evaluate()
