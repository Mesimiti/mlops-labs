from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator


def preprocess():
    print("Data preprocessed on CPU")


def train():
    print("Model trained on GPU")


def evaluate():
    print("Model evaluated")


with DAG(
    dag_id="mlops_pipeline",
    start_date=datetime(2023, 1, 1),
    schedule="@daily",
    catchup=False,
) as dag:
    t1 = PythonOperator(task_id="preprocess", python_callable=preprocess)
    t2 = PythonOperator(task_id="train", python_callable=train)
    t3 = PythonOperator(task_id="evaluate", python_callable=evaluate)

    t1 >> t2 >> t3
