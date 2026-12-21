import json
import os
import time

DATA_DIR = "/opt/airflow/ml2"
PLOTS_DIR = "/opt/airflow/ml2/eda_plots"
SPLITS_DIR = "/opt/airflow/ml2/splits"

FEATURE_COLUMNS = [
    "Gender",
    "Customer Type",
    "Age",
    "Type of Travel",
    "Class",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]

SERVICE_COLUMNS = [
    "Food and drink",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]


def feature_engineering(X_in):
    """Module-level transformer so joblib can pickle the full Pipeline."""
    import pandas as pd

    X_out = X_in.copy()
    if not isinstance(X_out, pd.DataFrame):
        X_out = pd.DataFrame(X_out, columns=FEATURE_COLUMNS)
    X_out["Total_Delay"] = (
        X_out["Departure Delay in Minutes"] + X_out["Arrival Delay in Minutes"]
    )
    X_out["Service_Score"] = X_out[SERVICE_COLUMNS].mean(axis=1)
    return X_out


def build_ml_pipeline(clf):
    """Shared pipeline builder matching flight_passengers.ipynb."""
    import numpy as np
    from sklearn.compose import ColumnTransformer, make_column_selector
    from sklearn.feature_selection import SelectPercentile, f_classif
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        FunctionTransformer,
        OneHotEncoder,
        StandardScaler,
    )

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return Pipeline([
        ("feature_engineering", FunctionTransformer(feature_engineering, validate=False)),
        ("preprocessing", ColumnTransformer([
            ("num", num_pipe, make_column_selector(dtype_include=np.number)),
            ("cat", cat_pipe, make_column_selector(dtype_include="object")),
        ])),
        ("selection", SelectPercentile(score_func=f_classif, percentile=80)),
        ("classifier", clf),
    ])


def get_models_and_params():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"classifier__C": [0.01, 0.1, 1, 10], "classifier__solver": ["lbfgs", "liblinear"]},
            6,
        ),
        "Linear SVM (Calibrated)": (
            CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000), cv=3),
            {"classifier__estimator__C": [0.01, 0.1, 1, 5]},
            4,
        ),
        "GaussianNB": (
            GaussianNB(),
            {"classifier__var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]},
            4,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "classifier__max_depth": [6, 10, 15, 20],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 5],
            },
            4,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [10, 16, 22],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__max_features": ["sqrt", "log2"],
            },
            3,
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
            ),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [4, 6, 8],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
            3,
        ),
        "LightGBM": (
            LGBMClassifier(random_state=42, n_jobs=1, verbose=-1),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__num_leaves": [31, 63, 127],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
            3,
        ),
    }


def load_data() -> str:
    import pandas as pd

    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")
    raw_path = os.path.join(DATA_DIR, "raw_merged.csv")

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df = pd.concat([df_train, df_test], ignore_index=True)

    print(f"Train shape: {df_train.shape} | Test shape: {df_test.shape}")
    print(f"Merged shape: {df.shape}")
    print(f"Total missing values: {int(df.isnull().sum().sum())}")
    print(f"Total duplicated rows: {int(df.duplicated().sum())}")

    df.to_csv(raw_path, index=False)
    return raw_path


def clean_data(raw_path: str) -> str:
    import pandas as pd

    df = pd.read_csv(raw_path)
    initial_rows = len(df)

    null_pct = (df.isnull().sum() / len(df)) * 100
    print("Missing value % before dropna:\n", null_pct[null_pct > 0])

    df = df.dropna()
    after_dropna = len(df)
    print(f"Rows after dropna: {after_dropna} (removed {initial_rows - after_dropna})")
    print(f"Remaining nulls: {int(df.isnull().sum().sum())}")

    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates()
    after_dedup = len(df)
    print(f"Rows after drop_duplicates: {after_dedup} (removed {dup_count})")

    q1 = df["Age"].quantile(0.25)
    q3 = df["Age"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df = df[(df["Age"] >= lower_bound) & (df["Age"] <= upper_bound)]
    print(
        f"Age IQR bounds: [{lower_bound:.2f}, {upper_bound:.2f}] -> "
        f"rows after outlier removal: {len(df)} (removed {after_dedup - len(df)})"
    )

    df["satisfaction"] = (df["satisfaction"] == "satisfied").astype(int)
    df = df.drop(columns=["Unnamed: 0", "id"], errors="ignore")

    cleaned_path = os.path.join(DATA_DIR, "cleaned_flights.csv")
    df.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned dataset to {cleaned_path} with final shape {df.shape}")
    return cleaned_path


def eda_and_visualizations(cleaned_path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = pd.read_csv(cleaned_path)

    plt.figure(figsize=(8, 4))
    sns.histplot(df["Age"], bins=20, kde=True)
    plt.title("Age Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "age_distribution.png"))
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.countplot(x="satisfaction", hue="satisfaction", data=df, palette={1: "green", 0: "red"})
    plt.xlabel("Satisfaction State (1: Satisfied, 0: Not Satisfied)")
    plt.ylabel("Number of Passengers")
    plt.title("Overall Passenger Satisfaction")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "satisfaction_counts.png"))
    plt.close()

    gender_df = df.groupby("Gender")["satisfaction"].mean().reset_index()
    gender_df["satisfaction_rate"] = (gender_df["satisfaction"] * 100).round(2)
    plt.figure(figsize=(6, 4))
    sns.barplot(x="Gender", y="satisfaction_rate", data=gender_df)
    plt.title("Satisfaction Rate by Gender")
    plt.ylabel("Satisfaction Rate (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "satisfaction_by_gender.png"))
    plt.close()

    class_counts = df.groupby(["Class", "satisfaction"]).size().unstack(fill_value=0)
    class_counts.plot(kind="bar", stacked=True, figsize=(8, 5))
    plt.title("Satisfaction by Class")
    plt.ylabel("Number of Passengers")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "satisfaction_by_class.png"))
    plt.close()

    for col, fname in [
        ("Customer Type", "satisfaction_by_customer_type.png"),
        ("Type of Travel", "satisfaction_by_travel_type.png"),
    ]:
        plt.figure(figsize=(8, 4))
        sns.countplot(data=df, x=col, hue="satisfaction")
        plt.title(f"Satisfaction by {col}")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, fname))
        plt.close()

    age_groups = pd.cut(
        df["Age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=["Under 18", "18-30", "30-45", "45-60", "60+"],
    )
    age_rate = (
        df.assign(Age_Group=age_groups)
        .groupby("Age_Group", observed=True)["satisfaction"]
        .mean()
        .mul(100)
        .reset_index(name="satisfaction_rate")
    )
    plt.figure(figsize=(8, 4))
    sns.barplot(data=age_rate, x="Age_Group", y="satisfaction_rate")
    plt.title("Satisfaction Rate by Age Group")
    plt.ylabel("Satisfaction Rate (%)")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "satisfaction_by_age_group.png"))
    plt.close()

    selected_cols = [
        "Inflight wifi service",
        "Departure/Arrival time convenient",
        "Ease of Online booking",
        "Gate location",
        "Food and drink",
        "Online boarding",
        "Seat comfort",
        "Inflight entertainment",
        "On-board service",
        "Leg room service",
        "Baggage handling",
        "Checkin service",
        "Inflight service",
        "Cleanliness",
        "satisfaction",
    ]
    corr = df[selected_cols].corr()
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap (Service Features vs Satisfaction)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
    plt.close()

    summary = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "satisfaction_rate": round(float(df["satisfaction"].mean()), 4),
        "plots_saved": sorted(os.listdir(PLOTS_DIR)),
    }
    summary_path = os.path.join(PLOTS_DIR, "eda_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {len(summary['plots_saved'])} EDA plots to {PLOTS_DIR}")
    return summary_path


def prepare_data(cleaned_path: str) -> dict:
    import pandas as pd
    from sklearn.model_selection import train_test_split

    os.makedirs(SPLITS_DIR, exist_ok=True)
    df = pd.read_csv(cleaned_path)
    y = df["satisfaction"]
    X = df.drop(columns=["satisfaction"])

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    paths = {
        "X_train": os.path.join(SPLITS_DIR, "X_train.csv"),
        "X_val": os.path.join(SPLITS_DIR, "X_val.csv"),
        "X_test": os.path.join(SPLITS_DIR, "X_test.csv"),
        "y_train": os.path.join(SPLITS_DIR, "y_train.csv"),
        "y_val": os.path.join(SPLITS_DIR, "y_val.csv"),
        "y_test": os.path.join(SPLITS_DIR, "y_test.csv"),
    }
    X_train.to_csv(paths["X_train"], index=False)
    X_val.to_csv(paths["X_val"], index=False)
    X_test.to_csv(paths["X_test"], index=False)
    y_train.to_csv(paths["y_train"], index=False)
    y_val.to_csv(paths["y_val"], index=False)
    y_test.to_csv(paths["y_test"], index=False)

    print(
        f"Prepared splits -> Train: {len(X_train):,} | "
        f"Val: {len(X_val):,} | Test: {len(X_test):,}"
    )
    return paths


def train_baseline_and_models(split_paths: dict) -> str:
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    X_train = pd.read_csv(split_paths["X_train"])
    y_train = pd.read_csv(split_paths["y_train"]).squeeze().to_numpy()

    rows = []
    for name, (clf, _, _) in get_models_and_params().items():
        t0 = time.time()
        pipe = build_ml_pipeline(clone(clf))
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        tr_pred = pipe.predict(X_train)
        tr_prob = pipe.predict_proba(X_train)[:, 1]
        rows.append({
            "Model": name,
            "Train Accuracy": round(accuracy_score(y_train, tr_pred), 5),
            "Train Precision": round(precision_score(y_train, tr_pred), 5),
            "Train Recall": round(recall_score(y_train, tr_pred), 5),
            "Train F1": round(f1_score(y_train, tr_pred), 5),
            "Train ROC-AUC": round(roc_auc_score(y_train, tr_prob), 5),
            "Fit Time (s)": round(elapsed, 2),
        })
        print(f"Trained {name}: Train F1={rows[-1]['Train F1']:.5f} ({elapsed:.1f}s)")

    train_df = pd.DataFrame(rows).sort_values("Train F1", ascending=False)
    out_csv = os.path.join(DATA_DIR, "train_metrics_results.csv")
    train_df.to_csv(out_csv, index=False)
    print(f"Saved training metrics to {out_csv}")
    return out_csv


def tune_models_on_val(split_paths: dict) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

    X_train = pd.read_csv(split_paths["X_train"])
    X_val = pd.read_csv(split_paths["X_val"])
    y_train = pd.read_csv(split_paths["y_train"]).squeeze().to_numpy()
    y_val = pd.read_csv(split_paths["y_val"]).squeeze().to_numpy()

    X_train_val = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_train_val = np.concatenate([y_train, y_val])
    test_fold = np.concatenate([
        np.full(len(X_train), -1, dtype=int),
        np.zeros(len(X_val), dtype=int),
    ])
    ps = PredefinedSplit(test_fold=test_fold)

    val_rows = []
    for name, (clf, param_space, n_iter) in get_models_and_params().items():
        t0 = time.time()
        search = RandomizedSearchCV(
            estimator=build_ml_pipeline(clone(clf)),
            param_distributions=param_space,
            n_iter=n_iter,
            cv=ps,
            scoring="f1",
            n_jobs=1,
            random_state=42,
            refit=False,
        )
        search.fit(X_train_val, y_train_val)

        tuned_pipe = build_ml_pipeline(clone(clf))
        tuned_pipe.set_params(**search.best_params_)
        tuned_pipe.fit(X_train, y_train)
        val_pred = tuned_pipe.predict(X_val)
        val_prob = tuned_pipe.predict_proba(X_val)[:, 1]
        elapsed = time.time() - t0

        val_rows.append({
            "Model": name,
            "Val Accuracy": round(accuracy_score(y_val, val_pred), 5),
            "Val Precision": round(precision_score(y_val, val_pred), 5),
            "Val Recall": round(recall_score(y_val, val_pred), 5),
            "Val F1 (CV)": round(search.best_score_, 5),
            "Val ROC-AUC": round(roc_auc_score(y_val, val_prob), 5),
            "Time (s)": round(elapsed, 1),
            "Best Params": json.dumps(search.best_params_),
        })
        print(f"Tuned {name}: Val F1={search.best_score_:.5f} ({elapsed:.1f}s)")

    val_df = pd.DataFrame(val_rows).sort_values("Val F1 (CV)", ascending=False).reset_index(drop=True)
    val_csv = os.path.join(DATA_DIR, "val_tuning_results.csv")
    val_df.to_csv(val_csv, index=False)

    best_row = val_df.iloc[0]
    print(f"Winner selected on Validation set: {best_row['Model']} (F1={best_row['Val F1 (CV)']:.5f})")
    return {
        "best_model_name": str(best_row["Model"]),
        "best_params": json.loads(best_row["Best Params"]),
        "best_val_f1": float(best_row["Val F1 (CV)"]),
        "val_tuning_csv": val_csv,
    }


def evaluate_and_save_model(split_paths: dict, tuning_info: dict) -> str:
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.base import clone
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    X_train = pd.read_csv(split_paths["X_train"])
    X_val = pd.read_csv(split_paths["X_val"])
    X_test = pd.read_csv(split_paths["X_test"])
    y_train = pd.read_csv(split_paths["y_train"]).squeeze().to_numpy()
    y_val = pd.read_csv(split_paths["y_val"]).squeeze().to_numpy()
    y_test = pd.read_csv(split_paths["y_test"]).squeeze().to_numpy()

    X_train_val = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_train_val = np.concatenate([y_train, y_val])

    best_name = tuning_info["best_model_name"]
    base_clf = get_models_and_params()[best_name][0]
    final_model = build_ml_pipeline(clone(base_clf))
    final_model.set_params(**tuning_info["best_params"])
    final_model.fit(X_train_val, y_train_val)

    y_pred = final_model.predict(X_test)
    y_prob = final_model.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Not Satisfied", "Satisfied"],
    )
    print(f"=== Final Test Evaluation: {best_name} ===")
    print(report)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Satisfied", "Satisfied"],
        yticklabels=["Not Satisfied", "Satisfied"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Test Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "test_confusion_matrix.png"))
    plt.close()

    metrics = {
        "best_model": best_name,
        "best_params": tuning_info["best_params"],
        "val_f1_cv": tuning_info["best_val_f1"],
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 5),
        "test_precision": round(float(precision_score(y_test, y_pred)), 5),
        "test_recall": round(float(recall_score(y_test, y_pred)), 5),
        "test_f1": round(float(f1_score(y_test, y_pred)), 5),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 5),
    }

    model_path = os.path.join(DATA_DIR, "best_satisfaction_model.pkl")
    metrics_path = os.path.join(DATA_DIR, "test_metrics.json")
    joblib.dump(final_model, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to {model_path} and metrics to {metrics_path}")
    return model_path


def feature_importance_analysis(model_path: str, split_paths: dict) -> str:
    import joblib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from sklearn.inspection import permutation_importance

    final_model = joblib.load(model_path)
    clf = final_model.named_steps["classifier"]
    feature_names = final_model.named_steps["preprocessing"].get_feature_names_out()
    selected_mask = final_model.named_steps["selection"].get_support()
    selected_features = feature_names[selected_mask]

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        method = "model_feature_importances"
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.ravel(clf.coef_))
        method = "abs_coefficients"
    else:
        X_test = pd.read_csv(split_paths["X_test"])
        y_test = pd.read_csv(split_paths["y_test"]).squeeze().to_numpy()
        X_sel = final_model.named_steps["selection"].transform(
            final_model.named_steps["preprocessing"].transform(feature_engineering(X_test))
        )
        perm = permutation_importance(clf, X_sel, y_test, n_repeats=5, random_state=42, n_jobs=-1)
        importances = perm.importances_mean
        method = "permutation_importance"

    imp_df = (
        pd.DataFrame({"Feature": selected_features, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_csv = os.path.join(DATA_DIR, "feature_importances.csv")
    imp_df.to_csv(imp_csv, index=False)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    top_n = imp_df.head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_n, x="Importance", y="Feature")
    plt.title(f"Top 15 Most Important Features ({method})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "top_features.png"))
    plt.close()

    print(f"Top 10 features ({method}):\n{imp_df.head(10).to_string(index=False)}")
    return imp_csv
