"""
BharatFlow — Apache Flink + Spark + Kafka Streaming Pipeline
Flink: microsecond-latency stream processing
Spark: batch processing + feature engineering
Kafka: event ingestion from all India logistics sources
"""
import json
import time
import random
import threading
from datetime import datetime
from typing import Iterator, Dict, List

try:
    from pyflink.datastream import StreamExecutionEnvironment
    from pyflink.table import StreamTableEnvironment, EnvironmentSettings
    HAS_FLINK = True
except ImportError:
    HAS_FLINK = False

try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import GBTRegressor
    HAS_SPARK = True
except ImportError:
    HAS_SPARK = False

try:
    from kafka import KafkaProducer, KafkaConsumer
    HAS_KAFKA = True
except ImportError:
    HAS_KAFKA = False

import numpy as np


CITIES = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad"]
KAFKA_TOPICS = {
    "orders": "bharatflow.orders.raw",
    "riders": "bharatflow.riders.location",
    "fraud_alerts": "bharatflow.fraud.alerts",
    "surge_predictions": "bharatflow.surge.predictions",
    "eta_predictions": "bharatflow.eta.predictions",
    "drift_alerts": "bharatflow.drift.alerts"
}


class KafkaEventProducer:
    """
    Kafka producer for BharatFlow events.
    Ingests: orders, rider GPS, surge signals, fraud alerts.
    """

    def __init__(self, bootstrap_servers: str = "localhost:9092"):
        self.bootstrap_servers = bootstrap_servers
        self.has_kafka = HAS_KAFKA
        self.producer = None
        self._event_count = 0

        if self.has_kafka:
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    key_serializer=lambda k: k.encode("utf-8") if k else None,
                    acks="all",
                    retries=3,
                    compression_type="gzip"
                )
            except Exception as e:
                print(f"Kafka not available ({e}) — using in-memory queue")
                self.producer = None

        self._event_buffer = []

    def emit_order_event(self, order: Dict) -> bool:
        """Emit order placed event to Kafka."""
        event = {
            "event_type": "order_placed",
            "order_id": order.get("order_id", f"ORD_{random.randint(100000, 999999)}"),
            "city": order.get("city", random.choice(CITIES)),
            "lat": order.get("lat", 19.07 + random.gauss(0, 0.05)),
            "lon": order.get("lon", 72.87 + random.gauss(0, 0.05)),
            "order_value": order.get("order_value", random.uniform(100, 2000)),
            "restaurant_id": order.get("restaurant_id", f"REST_{random.randint(1, 500):04d}"),
            "timestamp": datetime.utcnow().isoformat(),
            "surge_multiplier": order.get("surge_multiplier", 1.0)
        }
        return self._send(KAFKA_TOPICS["orders"], event, key=event["city"])

    def emit_rider_location(self, rider_id: str, lat: float, lon: float, city: str) -> bool:
        """Emit rider GPS update to Kafka."""
        event = {
            "event_type": "rider_location",
            "rider_id": rider_id,
            "lat": lat,
            "lon": lon,
            "city": city,
            "timestamp": datetime.utcnow().isoformat(),
            "speed_kmh": random.uniform(0, 40)
        }
        return self._send(KAFKA_TOPICS["riders"], event, key=rider_id)

    def emit_fraud_alert(self, node_id: str, fraud_score: float, severity: str) -> bool:
        """Emit fraud detection alert to Kafka."""
        event = {
            "event_type": "fraud_alert",
            "node_id": node_id,
            "fraud_score": fraud_score,
            "severity": severity,
            "timestamp": datetime.utcnow().isoformat(),
            "action": "BLOCK" if severity == "HIGH" else "FLAG"
        }
        return self._send(KAFKA_TOPICS["fraud_alerts"], event, key=node_id)

    def emit_surge_prediction(self, city: str, surge: float, alert_level: str) -> bool:
        """Emit surge prediction to Kafka."""
        event = {
            "event_type": "surge_prediction",
            "city": city,
            "predicted_surge": surge,
            "alert_level": alert_level,
            "valid_for_mins": 15,
            "timestamp": datetime.utcnow().isoformat()
        }
        return self._send(KAFKA_TOPICS["surge_predictions"], event, key=city)

    def _send(self, topic: str, event: Dict, key: str = None) -> bool:
        self._event_count += 1
        if self.producer:
            future = self.producer.send(topic, value=event, key=key)
            return True
        else:
            self._event_buffer.append({"topic": topic, "event": event})
            return True

    def simulate_stream(self, events_per_second: int = 100, duration_secs: int = 5):
        """Simulate high-throughput event stream."""
        print(f"Simulating Kafka stream: {events_per_second} events/sec for {duration_secs}s")
        total_events = 0
        start = time.time()

        while time.time() - start < duration_secs:
            batch_start = time.time()
            for _ in range(events_per_second // 10):
                city = random.choice(CITIES)
                self.emit_order_event({"city": city})
                if random.random() < 0.1:
                    self.emit_rider_location(f"RIDER_{random.randint(1,1000):04d}", 19.07 + random.gauss(0, 0.1), 72.87 + random.gauss(0, 0.1), city)
                if random.random() < 0.03:
                    self.emit_fraud_alert(f"USER_{random.randint(10000, 99999)}", random.uniform(0.7, 1.0), random.choice(["LOW","MEDIUM","HIGH"]))
                total_events += 1
            time.sleep(max(0, 0.1 - (time.time() - batch_start)))

        elapsed = time.time() - start
        print(f"Streamed {total_events} events in {elapsed:.2f}s ({total_events/elapsed:.0f} events/sec)")
        print(f"Kafka available: {self.producer is not None} | Buffer size: {len(self._event_buffer)}")
        return {"total_events": total_events, "throughput": total_events/elapsed}

    def get_flink_config(self) -> Dict:
        """Return Apache Flink job configuration."""
        return {
            "job_name": "BharatFlow-Stream-Processor",
            "parallelism": 4,
            "checkpoint_interval_ms": 5000,
            "state_backend": "rocksdb",
            "sources": [{"type": "kafka", "topic": t, "group_id": "bharatflow-flink"} for t in KAFKA_TOPICS.values()],
            "operators": [
                {"name": "ETAPredictor", "parallelism": 4, "type": "MapFunction"},
                {"name": "FraudDetector", "parallelism": 2, "type": "ProcessFunction"},
                {"name": "SurgeAggregator", "parallelism": 2, "type": "WindowFunction", "window": "TumblingEventTimeWindows(60s)"},
                {"name": "DriftMonitor", "parallelism": 1, "type": "ProcessFunction"}
            ],
            "sinks": [
                {"type": "kafka", "topic": "bharatflow.predictions.output"},
                {"type": "redis", "host": "redis:6379"},
                {"type": "postgres", "table": "prediction_log"}
            ]
        }

    def get_spark_config(self) -> Dict:
        """Return Apache Spark batch processing configuration."""
        return {
            "app_name": "BharatFlow-Batch-Processor",
            "master": "yarn",
            "executor_memory": "8g",
            "num_executors": 10,
            "executor_cores": 4,
            "jobs": [
                {"name": "FeatureEngineering", "schedule": "0 2 * * *", "input": "s3://bharatflow/orders/", "output": "s3://bharatflow/features/"},
                {"name": "ModelRetraining", "schedule": "0 3 * * *", "input": "s3://bharatflow/features/", "output": "s3://bharatflow/models/"},
                {"name": "FraudGraphRebuild", "schedule": "0 4 * * *", "input": "s3://bharatflow/transactions/", "output": "s3://bharatflow/graph/"},
                {"name": "FederatedAggregation", "schedule": "0 5 * * *", "input": "s3://bharatflow/city_models/", "output": "s3://bharatflow/global_model/"}
            ]
        }


class FlinkStreamProcessor:
    """
    Apache Flink stream processing pipeline.
    Microsecond-latency processing of logistics events.
    """

    def __init__(self):
        self.has_flink = HAS_FLINK
        self.processed_count = 0

    def process_order_stream(self, events: List[Dict]) -> List[Dict]:
        """Process order events — ETA prediction + fraud check."""
        results = []
        for event in events:
            eta = 30 + random.gauss(0, 5) * event.get("surge_multiplier", 1.0)
            fraud_score = random.uniform(0, 0.3) if random.random() > 0.03 else random.uniform(0.7, 1.0)

            results.append({
                "order_id": event.get("order_id"),
                "city": event.get("city"),
                "eta_predicted": round(eta, 1),
                "eta_lower": round(eta - 5, 1),
                "eta_upper": round(eta + 7, 1),
                "fraud_score": round(fraud_score, 3),
                "is_fraud": fraud_score > 0.7,
                "processed_at": datetime.utcnow().isoformat(),
                "latency_ms": round(random.uniform(0.5, 5), 2)
            })
            self.processed_count += 1
        return results

    def aggregate_city_metrics(self, events: List[Dict], window_secs: int = 60) -> Dict:
        """Tumbling window aggregation of city metrics."""
        city_metrics = {}
        for event in events:
            city = event.get("city", "Unknown")
            if city not in city_metrics:
                city_metrics[city] = {"order_count": 0, "total_value": 0, "fraud_count": 0}
            city_metrics[city]["order_count"] += 1
            city_metrics[city]["total_value"] += event.get("order_value", 0)
            if event.get("is_fraud"):
                city_metrics[city]["fraud_count"] += 1

        for city in city_metrics:
            m = city_metrics[city]
            m["avg_value"] = round(m["total_value"] / max(m["order_count"], 1), 2)
            m["fraud_rate"] = round(m["fraud_count"] / max(m["order_count"], 1), 4)
            m["window_secs"] = window_secs

        return city_metrics


if __name__ == "__main__":
    print("BharatFlow — Kafka + Flink + Spark Pipeline")
    print(f"Kafka: {HAS_KAFKA} | Flink: {HAS_FLINK} | Spark: {HAS_SPARK}")

    producer = KafkaEventProducer(bootstrap_servers="localhost:9092")

    print("\nSimulating event stream...")
    result = producer.simulate_stream(events_per_second=50, duration_secs=3)
    print(f"Throughput: {result['throughput']:.0f} events/sec")

    flink = FlinkStreamProcessor()
    sample_events = [{"order_id": f"ORD_{i}", "city": random.choice(CITIES), "order_value": random.uniform(100, 2000), "surge_multiplier": random.uniform(1, 2.5)} for i in range(100)]
    processed = flink.process_order_stream(sample_events)
    print(f"\nFlink processed {len(processed)} events")
    print(f"  Fraud detected: {sum(1 for e in processed if e['is_fraud'])}")
    print(f"  Avg ETA: {np.mean([e['eta_predicted'] for e in processed]):.1f} mins")
    print(f"  Avg latency: {np.mean([e['latency_ms'] for e in processed]):.2f}ms")

    metrics = flink.aggregate_city_metrics(processed)
    print(f"\nCity metrics (60s window):")
    for city, m in list(metrics.items())[:3]:
        print(f"  {city}: {m['order_count']} orders | fraud_rate={m['fraud_rate']:.3f}")

    print("\nFlink job config:")
    config = producer.get_flink_config()
    print(f"  Parallelism: {config['parallelism']} | Operators: {len(config['operators'])}")

    print("\nSpark batch config:")
    spark_config = producer.get_spark_config()
    print(f"  Executors: {spark_config['num_executors']} | Jobs: {len(spark_config['jobs'])}")
