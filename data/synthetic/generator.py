import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta

CITIES = {
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Hyderabad": (17.3850, 78.4867),
}

EVENTS = ["cricket_match", "festival", "rain", "concert", "holiday", "normal"]

def generate_orders(n=10000):
    rows = []
    for i in range(n):
        city = random.choice(list(CITIES.keys()))
        lat, lon = CITIES[city]
        ts = datetime.now() - timedelta(minutes=random.randint(0, 10080))
        event = random.choice(EVENTS)
        surge = 1.0
        if event == "cricket_match": surge = random.uniform(1.5, 3.0)
        elif event == "festival": surge = random.uniform(2.0, 4.0)
        elif event == "rain": surge = random.uniform(1.3, 2.0)

        base_eta = random.uniform(20, 50)
        actual_eta = base_eta * surge + random.gauss(0, 5)
        is_fraud = 1 if random.random() < 0.03 else 0

        rows.append({
            "order_id": f"ORD_{i:06d}",
            "city": city,
            "lat": lat + random.gauss(0, 0.05),
            "lon": lon + random.gauss(0, 0.05),
            "timestamp": ts.isoformat(),
            "event_type": event,
            "surge_multiplier": round(surge, 2),
            "base_eta_mins": round(base_eta, 1),
            "actual_eta_mins": round(actual_eta, 1),
            "order_value": round(random.uniform(100, 2000), 2),
            "restaurant_id": f"REST_{random.randint(1, 500):04d}",
            "rider_id": f"RIDER_{random.randint(1, 1000):04d}",
            "user_id": f"USER_{random.randint(1, 50000):06d}",
            "is_fraud": is_fraud,
            "rating": round(random.uniform(1, 5), 1) if not is_fraud else round(random.uniform(4.5, 5.0), 1),
            "hour": ts.hour,
            "day_of_week": ts.weekday(),
            "temperature_c": round(random.uniform(20, 42), 1),
            "rainfall_mm": round(random.uniform(0, 50), 1) if event == "rain" else 0.0,
        })
    return pd.DataFrame(rows)

def generate_graph_edges(orders_df, n_edges=50000):
    edges = []
    user_ids = orders_df["user_id"].unique()
    rest_ids = orders_df["restaurant_id"].unique()
    rider_ids = orders_df["rider_id"].unique()

    for _ in range(n_edges):
        edge_type = random.choice(["user_rest", "user_rider", "rest_rider"])
        if edge_type == "user_rest":
            edges.append({
                "src": random.choice(user_ids),
                "dst": random.choice(rest_ids),
                "weight": round(random.uniform(0.1, 1.0), 3),
                "type": "ordered_from"
            })
        elif edge_type == "user_rider":
            edges.append({
                "src": random.choice(user_ids),
                "dst": random.choice(rider_ids),
                "weight": round(random.uniform(0.1, 1.0), 3),
                "type": "delivered_by"
            })
        else:
            edges.append({
                "src": random.choice(rest_ids),
                "dst": random.choice(rider_ids),
                "weight": round(random.uniform(0.1, 1.0), 3),
                "type": "picked_up_by"
            })
    return pd.DataFrame(edges)

if __name__ == "__main__":
    print("Generating synthetic India logistics data...")
    orders = generate_orders(10000)
    orders.to_csv("orders.csv", index=False)
    print(f"Generated {len(orders)} orders")

    edges = generate_graph_edges(orders)
    edges.to_csv("graph_edges.csv", index=False)
    print(f"Generated {len(edges)} graph edges")
    print("Done!")
