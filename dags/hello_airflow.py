from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime



def say_hello():
    print("Hello! My first Airflow DAG is working!")


with DAG(
    dag_id="hello_world",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
) as dag:

    hello_task = PythonOperator(
        task_id="hello_task",
        python_callable=say_hello,
    )