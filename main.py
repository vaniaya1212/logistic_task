import os

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_DATA_FILE = "internship_candidates_final_numeric.csv"
CEFR_DATA_FILE = "internship_candidates_cefr_final.csv"
RANDOM_STATE = 42


def print_model_results(y_test, y_pred):
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))


def save_probability_plot(model, fixed_values, filename, title, english_levels, feature_order):
    test_scores = np.linspace(300, 1000, 120)
    plot_data = []

    for english_level in english_levels:
        for score in test_scores:
            row = fixed_values.copy()
            row["EnglishLevel"] = english_level
            row["EntryTestScore"] = score
            plot_data.append(row)

    plot_df = pd.DataFrame(plot_data)
    plot_df = plot_df[feature_order]
    plot_df["Probability"] = model.predict_proba(plot_df)[:, 1]

    plt.figure(figsize=(9, 6))
    sns.lineplot(
        data=plot_df,
        x="EntryTestScore",
        y="Probability",
        hue="EnglishLevel",
        marker=None,
    )
    plt.title(title)
    plt.xlabel("Entry test score")
    plt.ylabel("Acceptance probability")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def task_1_numeric_logistic_regression():
    print("Task 1. Logistic regression with numeric EnglishLevel")

    df = pd.read_csv(NUMERIC_DATA_FILE)

    features = ["Experience", "Grade", "EnglishLevel", "Age", "EntryTestScore"]
    x = df[features]
    y = df["Accepted"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("logistic_regression", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    print_model_results(y_test, y_pred)

    fixed_values = {
        "Experience": df["Experience"].median(),
        "Grade": df["Grade"].median(),
        "Age": df["Age"].median(),
    }

    save_probability_plot(
        model=model,
        fixed_values=fixed_values,
        filename="plot_numeric.png",
        title="Acceptance Probability by English Level and Entry Test Score",
        english_levels=sorted(df["EnglishLevel"].unique()),
        feature_order=features,
    )
    print("Plot saved to plot_numeric.png")
    print()


def task_2_cefr_logistic_regression():
    print("Task 2. Logistic regression with CEFR EnglishLevel")

    df = pd.read_csv(CEFR_DATA_FILE)

    numeric_features = ["Experience", "Grade", "Age", "EntryTestScore"]
    categorical_features = ["EnglishLevel"]

    x = df[numeric_features + categorical_features]
    y = df["Accepted"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numbers", StandardScaler(), numeric_features),
            ("english_level", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("logistic_regression", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    print_model_results(y_test, y_pred)

    fixed_values = {
        "Experience": df["Experience"].median(),
        "Grade": df["Grade"].median(),
        "Age": df["Age"].median(),
    }

    english_order = [
        "Elementary",
        "Pre-Intermediate",
        "Intermediate",
        "Upper-Intermediate",
        "Advanced",
    ]

    save_probability_plot(
        model=model,
        fixed_values=fixed_values,
        filename="plot_cefr.png",
        title="Acceptance Probability by CEFR English Level and Entry Test Score",
        english_levels=english_order,
        feature_order=numeric_features + categorical_features,
    )
    print("Plot saved to plot_cefr.png")


def main():
    sns.set_theme(style="whitegrid")
    task_1_numeric_logistic_regression()
    task_2_cefr_logistic_regression()


if __name__ == "__main__":
    main()
