from datetime import datetime, timedelta
from airflow.sdk import DAG, task

default_args = {
    "owner": "airflow",
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="flight_satisfaction_ml_pipeline",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="0 */2 * * *",
    catchup=False,
    tags=["ml", "flight-satisfaction"],
) as dag:

    @task
    def load_data() -> str:
        from flight_pipeline import load_data as run
        return run()

    @task
    def clean_data(raw_path: str) -> str:
        from flight_pipeline import clean_data as run
        return run(raw_path)

    @task
    def eda_and_visualizations(cleaned_path: str) -> str:
        from flight_pipeline import eda_and_visualizations as run
        return run(cleaned_path)

    @task
    def prepare_data(cleaned_path: str, eda_summary_path: str) -> dict:
        from flight_pipeline import prepare_data as run
        return run(cleaned_path)

    @task
    def train_baseline_and_models(split_paths: dict) -> str:
        from flight_pipeline import train_baseline_and_models as run
        return run(split_paths)

    @task
    def tune_models_on_val(split_paths: dict, train_metrics_csv: str) -> dict:
        from flight_pipeline import tune_models_on_val as run
        return run(split_paths)

    @task
    def evaluate_and_save_model(split_paths: dict, tuning_info: dict) -> str:
        from flight_pipeline import evaluate_and_save_model as run
        return run(split_paths, tuning_info)

    @task
    def feature_importance_analysis(model_path: str, split_paths: dict) -> str:
        from flight_pipeline import feature_importance_analysis as run
        return run(model_path, split_paths)

    raw = load_data()
    cleaned = clean_data(raw)
    eda = eda_and_visualizations(cleaned)
    splits = prepare_data(cleaned, eda)
    train_metrics = train_baseline_and_models(splits)
    tuning = tune_models_on_val(splits, train_metrics)
    model_path = evaluate_and_save_model(splits, tuning)
    feature_importance_analysis(model_path, splits)
