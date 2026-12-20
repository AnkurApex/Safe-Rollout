import random
from locust import HttpUser, task, between


class Rider(HttpUser):
    wait_time = between(0.001, 0.01)

    @task
    def predict(self):
        self.client.post("/predict", json={
            "user_id": f"user_{random.randint(1, 5000)}",
            "distance_km": round(random.uniform(0.5, 12), 2),
            "prep_time_min": round(random.uniform(5, 25), 1),
            "traffic_level": random.choice([0, 1, 2]),
            "is_rain": random.choice([0, 1]),
            "items": random.randint(1, 7),
            "hour": random.randint(10, 22),
        })

