"""
BharatFlow — H3 Hexagonal Grid + PostGIS + OSRM
Uber's H3 library divides India into hexagonal cells for hyperlocal analytics.
PostGIS: geospatial queries on logistics network.
OSRM: real-time routing engine for optimal delivery paths.
"""
import numpy as np
import json
from typing import List, Dict, Tuple

try:
    import h3
    HAS_H3 = True
except ImportError:
    HAS_H3 = False

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


CITIES_COORDS = {
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Hyderabad": (17.3850, 78.4867),
}


class H3GridManager:
    """
    H3 hexagonal grid for India logistics analytics.
    Resolution 7: ~5km hexagons (city level)
    Resolution 9: ~174m hexagons (neighborhood level)
    Resolution 11: ~25m hexagons (building level)
    """

    def __init__(self, resolution: int = 9):
        self.resolution = resolution
        self.has_h3 = HAS_H3
        self.city_hexagons = {}
        self.hex_demand = {}
        self.hex_supply = {}

    def get_city_hexagons(self, city: str, radius_km: float = 15.0) -> List[str]:
        """Get all H3 hexagons covering a city within radius."""
        if city not in CITIES_COORDS:
            return []

        lat, lon = CITIES_COORDS[city]

        if self.has_h3:
            center_hex = h3.geo_to_h3(lat, lon, self.resolution)
            k_rings = int(radius_km / h3.edge_length(self.resolution, unit="km"))
            hexagons = list(h3.k_ring(center_hex, k_rings))
            self.city_hexagons[city] = hexagons
            return hexagons
        else:
            # Fallback: generate synthetic hex IDs
            n_hexagons = int((radius_km ** 2 * np.pi) / (h3_cell_area(self.resolution)))
            hexagons = [f"hex_{city[:3]}_{i:04d}" for i in range(min(n_hexagons, 500))]
            self.city_hexagons[city] = hexagons
            return hexagons

    def compute_demand_heatmap(self, city: str, orders_df) -> Dict[str, float]:
        """Map orders to H3 cells — demand heatmap."""
        hexagons = self.get_city_hexagons(city)
        demand = {}

        if self.has_h3 and orders_df is not None:
            city_orders = orders_df[orders_df["city"] == city] if hasattr(orders_df, "__len__") else []
            for _, row in city_orders.iterrows() if hasattr(city_orders, "iterrows") else []:
                hex_id = h3.geo_to_h3(row["lat"], row["lon"], self.resolution)
                demand[hex_id] = demand.get(hex_id, 0) + 1
        else:
            # Synthetic demand with hotspot pattern
            for hex_id in hexagons:
                demand[hex_id] = float(np.random.exponential(2))

        self.hex_demand[city] = demand
        return demand

    def find_surge_hexagons(self, city: str, threshold: float = 3.0) -> List[Dict]:
        """Find hexagons with surge demand."""
        if city not in self.hex_demand:
            self.compute_demand_heatmap(city, None)

        surge_hexes = []
        for hex_id, demand_val in self.hex_demand[city].items():
            if demand_val > threshold:
                if self.has_h3:
                    center = h3.h3_to_geo(hex_id)
                    lat, lon = center
                else:
                    base_lat, base_lon = CITIES_COORDS.get(city, (0, 0))
                    lat = base_lat + np.random.uniform(-0.1, 0.1)
                    lon = base_lon + np.random.uniform(-0.1, 0.1)

                surge_hexes.append({
                    "hex_id": hex_id,
                    "demand": round(demand_val, 2),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "surge_level": "HIGH" if demand_val > 5 else "MEDIUM"
                })

        return sorted(surge_hexes, key=lambda x: x["demand"], reverse=True)[:20]

    def get_neighboring_hexagons(self, hex_id: str, k: int = 2) -> List[str]:
        """Get k-ring neighbors for rider repositioning."""
        if self.has_h3:
            return list(h3.k_ring(hex_id, k))
        return [f"{hex_id}_neighbor_{i}" for i in range(k * 6)]

    def compute_rider_coverage(self, rider_positions: List[Tuple[float, float]]) -> Dict[str, int]:
        """Map riders to H3 cells."""
        coverage = {}
        for lat, lon in rider_positions:
            if self.has_h3:
                hex_id = h3.geo_to_h3(lat, lon, self.resolution)
            else:
                hex_id = f"hex_{int(lat*100)}_{int(lon*100)}"
            coverage[hex_id] = coverage.get(hex_id, 0) + 1
        return coverage

    def compute_supply_demand_gap(self, city: str, rider_positions: List[Tuple]) -> List[Dict]:
        """Find hexagons with high demand but low rider supply."""
        demand = self.hex_demand.get(city, {})
        supply = self.compute_rider_coverage(rider_positions)

        gaps = []
        for hex_id, d in demand.items():
            s = supply.get(hex_id, 0)
            gap = d - s
            if gap > 1.5:
                if self.has_h3:
                    lat, lon = h3.h3_to_geo(hex_id)
                else:
                    base_lat, base_lon = CITIES_COORDS.get(city, (0, 0))
                    lat = base_lat + np.random.uniform(-0.1, 0.1)
                    lon = base_lon + np.random.uniform(-0.1, 0.1)
                gaps.append({
                    "hex_id": hex_id, "demand": round(d, 2), "supply": s,
                    "gap": round(gap, 2), "lat": round(lat, 6), "lon": round(lon, 6),
                    "action": f"Send {int(np.ceil(gap))} riders to this zone"
                })
        return sorted(gaps, key=lambda x: x["gap"], reverse=True)[:10]


def h3_cell_area(resolution: int) -> float:
    """Approximate H3 cell area in km² by resolution."""
    areas = {7: 26.05, 8: 3.72, 9: 0.53, 10: 0.076, 11: 0.011}
    return areas.get(resolution, 0.53)


class OSRMRouter:
    """
    OSRM (Open Source Routing Machine) integration.
    Real-time optimal delivery route computation.
    Production: self-hosted OSRM with India road network.
    """
    OSRM_PUBLIC_API = "https://router.project-osrm.org"

    def __init__(self, base_url: str = None):
        self.base_url = base_url or self.OSRM_PUBLIC_API
        self.has_requests = HAS_REQUESTS

    def get_route(self, origin: Tuple[float, float], destination: Tuple[float, float]) -> Dict:
        """Get optimal route between two points."""
        if not self.has_requests:
            return self._synthetic_route(origin, destination)

        try:
            url = f"{self.base_url}/route/v1/driving/{origin[1]},{origin[0]};{destination[1]},{destination[0]}"
            params = {"overview": "false", "steps": "false"}
            response = requests.get(url, params=params, timeout=5)
            if response.status_code == 200:
                data = response.json()
                if data["code"] == "Ok":
                    route = data["routes"][0]
                    return {
                        "duration_mins": round(route["duration"] / 60, 1),
                        "distance_km": round(route["distance"] / 1000, 2),
                        "source": "osrm_api"
                    }
        except Exception:
            pass
        return self._synthetic_route(origin, destination)

    def _synthetic_route(self, origin: Tuple, destination: Tuple) -> Dict:
        dist = np.sqrt((origin[0]-destination[0])**2 + (origin[1]-destination[1])**2) * 111
        return {
            "duration_mins": round(dist * 3 + np.random.uniform(2, 8), 1),
            "distance_km": round(dist, 2),
            "source": "synthetic"
        }

    def optimize_multi_stop(self, waypoints: List[Tuple[float, float]]) -> Dict:
        """Optimize multi-stop delivery route (TSP approximation)."""
        n = len(waypoints)
        if n <= 1:
            return {"optimized_order": list(range(n)), "total_distance_km": 0}

        # Nearest neighbor heuristic
        unvisited = list(range(1, n))
        order = [0]
        total_dist = 0

        while unvisited:
            current = order[-1]
            distances = [
                (np.sqrt((waypoints[current][0]-waypoints[j][0])**2 + (waypoints[current][1]-waypoints[j][1])**2) * 111, j)
                for j in unvisited
            ]
            nearest_dist, nearest = min(distances)
            order.append(nearest)
            unvisited.remove(nearest)
            total_dist += nearest_dist

        return {
            "optimized_order": order,
            "total_distance_km": round(total_dist, 2),
            "estimated_time_mins": round(total_dist * 3, 1),
            "algorithm": "nearest_neighbor_tsp"
        }


if __name__ == "__main__":
    print(f"BharatFlow — H3 Grid + OSRM Routing")
    print(f"H3 available: {HAS_H3}")

    grid = H3GridManager(resolution=9)
    hexagons = grid.get_city_hexagons("Mumbai", radius_km=15)
    print(f"\nMumbai H3 grid: {len(hexagons)} hexagons at resolution 9")

    demand = grid.compute_demand_heatmap("Mumbai", None)
    surge_hexes = grid.find_surge_hexagons("Mumbai", threshold=2.0)
    print(f"Surge zones detected: {len(surge_hexes)}")
    for h in surge_hexes[:3]:
        print(f"  {h['hex_id']}: demand={h['demand']} | level={h['surge_level']} | lat={h['lat']}, lon={h['lon']}")

    riders = [(19.076 + np.random.uniform(-0.05, 0.05), 72.877 + np.random.uniform(-0.05, 0.05)) for _ in range(20)]
    gaps = grid.compute_supply_demand_gap("Mumbai", riders)
    print(f"\nSupply-demand gaps: {len(gaps)} zones need riders")
    for g in gaps[:3]:
        print(f"  Gap={g['gap']:.2f} | {g['action']}")

    router = OSRMRouter()
    route = router.get_route((19.076, 72.877), (19.089, 72.861))
    print(f"\nRoute Mumbai center → Bandra: {route['duration_mins']} mins, {route['distance_km']} km")

    waypoints = [(19.076, 72.877), (19.089, 72.861), (19.054, 72.842), (19.098, 72.891)]
    optimized = router.optimize_multi_stop(waypoints)
    print(f"Multi-stop optimization: order={optimized['optimized_order']} | total={optimized['total_distance_km']} km")
