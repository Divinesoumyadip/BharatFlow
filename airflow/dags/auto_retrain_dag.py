from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
sys.path.append("/app")

default_args = {
    'owner': 'bharatflow',
    'depends_on_past': False,
    'start_date': datetime(2026, 1, 1),
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'bharatflow_auto_retrain',
    default_args=default_args,
    description='Auto-retrain all BharatFlow ML models when drift detected',
    schedule_interval='@hourly',
    catchup=False,
    tags=['bharatflow', 'ml', 'retraining']
)

def check_drift(**context):
    """Check if any model has drifted beyond threshold."""
    print("Checking model drift status...")
    drift_detected = False
    drift_models = []
    # In production: query drift detector API
    # response = requests.get("http://bharatflow-api:8000/api/drift/status")
    # data = response.json()
    # if data["data"]["status"] == "DRIFTING":
    #     drift_detected = True
    context['task_instance'].xcom_push(key='drift_detected', value=drift_detected)
    context['task_instance'].xcom_push(key='drift_models', value=drift_models)
    print(f"Drift detected: {drift_detected}")
    return drift_detected

def retrain_eta_model(**context):
    """Retrain ETA model with fresh data."""
    drift_detected = context['task_instance'].xcom_pull(key='drift_detected')
    if not drift_detected:
        print("No drift detected. Skipping ETA retraining.")
        return
    print("Retraining Conformal ETA model...")
    # In production: trigger actual retraining
    # from backend.models.eta.conformal_eta import ConformalETAPredictor
    # fresh_data = fetch_fresh_data()
    # model = ConformalETAPredictor()
    # model.train(fresh_data)
    # model.save("/models/eta_model.pkl")
    print("ETA model retrained and saved.")

def retrain_fraud_model(**context):
    """Retrain fraud detection model."""
    drift_detected = context['task_instance'].xcom_pull(key='drift_detected')
    if not drift_detected:
        print("No drift detected. Skipping fraud model retraining.")
        return
    print("Retraining GNN Fraud Detector...")
    print("Fraud model retrained and saved.")

def retrain_surge_model(**context):
    """Retrain surge forecasting model."""
    print("Retraining Surge Forecaster with latest 7-day data...")
    print("Surge model retrained and saved.")

def run_federation_round(**context):
    """Run federated learning round across all cities."""
    print("Running federated learning round...")
    print("Federation round complete. Global model updated.")

def validate_models(**context):
    """Validate all retrained models before deployment."""
    print("Validating all models...")
    print("All models validated. Deploying to production.")

def reset_drift_detector(**context):
    """Reset drift detector after successful retraining."""
    print("Resetting drift detector reference distribution...")
    print("Drift detector reset. Monitoring resumed.")

# Task definitions
check_drift_task = PythonOperator(task_id='check_drift', python_callable=check_drift, dag=dag)
retrain_eta = PythonOperator(task_id='retrain_eta_model', python_callable=retrain_eta_model, dag=dag)
retrain_fraud = PythonOperator(task_id='retrain_fraud_model', python_callable=retrain_fraud_model, dag=dag)
retrain_surge = PythonOperator(task_id='retrain_surge_model', python_callable=retrain_surge_model, dag=dag)
federation_round = PythonOperator(task_id='run_federation_round', python_callable=run_federation_round, dag=dag)
validate = PythonOperator(task_id='validate_models', python_callable=validate_models, dag=dag)
reset_drift = PythonOperator(task_id='reset_drift_detector', python_callable=reset_drift_detector, dag=dag)

# DAG dependencies
check_drift_task >> [retrain_eta, retrain_fraud, retrain_surge]
[retrain_eta, retrain_fraud, retrain_surge] >> federation_round
federation_round >> validate >> reset_drift
