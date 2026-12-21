# Flight Passenger Satisfaction — End-to-End ML Pipeline with Apache Airflow & Docker

An automated, containerized machine learning pipeline that predicts airline passenger satisfaction (`0`: Not Satisfied, `1`: Satisfied). Built with **Apache Airflow 3.4.1** (TaskFlow API), **Docker Compose**, **Scikit-Learn**, **XGBoost**, **LightGBM**, and **SHAP**.

## 1. Architecture & Pipeline Flow

All ML logic is modularized in `plugins/flight_pipeline.py`, while `dags/flight_satisfaction_dag.py` defines scheduling, retries, and task dependencies using Airflow 3's `@task` decorator (`from airflow.sdk import DAG, task`). Lightweight file paths and metadata are passed between tasks via **XCom** rather than raw DataFrames or model binaries.

```text
load_data
  └── clean_data
        └── eda_and_visualizations
              └── prepare_data (60% Train / 20% Val / 20% Test)
                    └── train_baseline_and_models (Stage 1: X_train metrics)
                          └── tune_models_on_val (Stage 2: RandomizedSearchCV + PredefinedSplit on X_val)
                                └── evaluate_and_save_model (Stage 3: Refit Train+Val, Test once, save .pkl)
                                      └── feature_importance_analysis (Top 15 features CSV + plot)
```

| Task ID | Responsibility | Primary Output |
| :--- | :--- | :--- |
| `load_data` | Load and merge `train.csv` + `test.csv`, log shape/nulls/duplicates | `raw_merged.csv` |
| `clean_data` | Systematic `dropna()`, `drop_duplicates()`, `Age` IQR outlier removal, target encoding, drop IDs | `cleaned_flights.csv` |
| `eda_and_visualizations` | Headless Matplotlib/Seaborn plots & dataset summary | `eda_plots/*.png`, `eda_summary.json` |
| `prepare_data` | Stratified 3-way split (**60% Train / 20% Val / 20% Test**) | `splits/X_*.csv`, `splits/y_*.csv` |
| `train_baseline_and_models` | Fit default baseline + ensemble models on `X_train` and record training metrics | `train_metrics_results.csv` |
| `tune_models_on_val` | Hyperparameter tuning strictly on `X_val` using `RandomizedSearchCV` + `PredefinedSplit` | `val_tuning_results.csv` |
| `evaluate_and_save_model` | Refit winner on `Train + Val`, evaluate once on `X_test`, plot confusion matrix, save model | `best_satisfaction_model.pkl`, `test_metrics.json` |
| `feature_importance_analysis` | Extract feature importances from winning pipeline | `feature_importances.csv`, `eda_plots/top_features.png` |

## 2. Folder Structure

```text
D:\airflow\
├── Dockerfile                    # Custom apache/airflow:3.4.1 image with ML & plotting libs
├── docker-compose.yaml           # CeleryExecutor stack (API Server on :8081, Scheduler, Worker, Postgres, Redis)
├── README.md                     # Project documentation & setup guide
├── dags/
│   ├── flight_satisfaction_dag.py  # Modular 8-task DAG (schedule: every 2h, retries: 2)
│   └── hello_airflow.py            # Starter verification DAG
├── plugins/
│   └── flight_pipeline.py          # Reusable cleaning, EDA, preprocessing, tuning, evaluation & importance code
├── config/
├── logs/
└── flight_passengers.ipynb       # Exploratory EDA, 3-stage modeling, SHAP global/local analysis & error analysis
```

*Data volume:* `C:/Users/AbdoM/Downloads/ml2` is mounted to `/opt/airflow/ml2` inside the Airflow containers so all tasks read `train.csv`/`test.csv` and persist generated CSVs, plots, and `best_satisfaction_model.pkl` directly to disk.

## 3. How to Run with Docker Compose

### Prerequisites
- Docker Desktop running on Windows
- `train.csv` and `test.csv` placed in `C:\Users\AbdoM\Downloads\ml2` (mounted as `/opt/airflow/ml2`)

### Start the Stack
```powershell
cd D:\airflow
docker compose up -d --build
```

### Verify Health & DAG Imports
```powershell
docker compose ps
docker compose exec airflow-dag-processor airflow dags list-import-errors
```

All services should report `healthy`, and `list-import-errors` should return `No data found`.

### Access Airflow UI
1. Open **`http://localhost:8081`** *(mapped from container port `8080` to host port `8081` to avoid a local port `8080` conflict).*
2. Select **`flight_satisfaction_ml_pipeline`**.
3. Toggle the switch at the top right **ON** to unpause (`schedule="0 */2 * * *"` — runs every 2 hours with `retries=2` and `retry_delay=2 min`).
4. Optionally click **`Trigger`** for an immediate manual run.
5. Switch to **Graph View** to monitor all 8 tasks turning dark green (`success`) and inspect task logs.

## 4. Leak-Free Preprocessing & Feature Engineering

All transformations live inside a single **Scikit-Learn `Pipeline`** + **`ColumnTransformer`** so imputation, scaling, encoding, and feature selection are fit **only on training data** during each split:

- **Engineered Features (`feature_engineering`):**
  - `Total_Delay` = `Departure Delay in Minutes + Arrival Delay in Minutes`
  - `Service_Score` = row-wise mean across the 9 inflight/service rating columns
- **Numeric Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- **Feature Selection:** `SelectPercentile(score_func=f_classif, percentile=80)`

## 5. Key Analytical Findings & Model Results

After cleaning (`dropna`, `drop_duplicates`, and `Age` IQR outlier removal), the dataset contains **`129,462` rows × `23` columns** (`Train`: `77,676`, `Val`: `25,893`, `Test`: `25,893`).

### Validation Comparison (`model_comparison_results.csv`)

| Model | Train F1 | Val Acc | Val F1 | Val AUC | Overfit Gap (F1) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **LightGBM (Selected Winner)** | 0.97120 | **0.96435** | **0.95821** | **0.99507** | 0.01298 |
| Random Forest | 0.99688 | 0.96200 | 0.95557 | 0.99314 | 0.04131 |
| XGBoost | 0.96762 | 0.96200 | 0.95554 | 0.99457 | 0.01208 |
| Decision Tree | 0.95773 | 0.95087 | 0.94216 | 0.98329 | 0.01557 |
| Logistic Regression (Baseline) | 0.85172 | 0.87197 | 0.84945 | 0.92470 | 0.00227 |
| Linear SVM (Calibrated) | 0.85163 | 0.87089 | 0.84830 | 0.92406 | 0.00333 |
| GaussianNB | 0.83126 | 0.85185 | 0.82584 | 0.91476 | 0.00542 |

### Why LightGBM Won Over Random Forest
Model selection is based strictly on **Validation F1** (unseen data), not Training F1. Although Random Forest reached `0.99688` Train F1, it showed a **`0.04131`** overfit gap and scored lower on every validation metric. **LightGBM** achieved the best **Val Accuracy (`0.96435`), Val F1 (`0.95821`), and Val ROC-AUC (`0.99507`)** with a much tighter overfit gap (`0.01298`).

- **Baseline vs. Best Ensemble:** LightGBM outperformed the Logistic Regression baseline by **+10.88 percentage points** in Validation F1 (`0.95821` vs. `0.84945`).
- **Notebook Interpretability:** `flight_passengers.ipynb` includes global & local **SHAP** plots (summary beeswarm, bar importance, and single-prediction waterfall) plus test-set error analysis.

## 6. Submission Checklist
- `docker-compose.yaml` & `Dockerfile`
- `dags/flight_satisfaction_dag.py` & `plugins/flight_pipeline.py`
- `flight_passengers.ipynb`
- `README.md`
- Screenshots: `docker compose ps` (all healthy), Airflow **Graph View** (all 8 tasks green), and task execution logs.
