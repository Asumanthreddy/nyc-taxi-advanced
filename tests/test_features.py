import pandas as pd
from src.features import haversine_distance, add_time_features, add_distance_feature

def test_haversine_distance_zero():
    d = haversine_distance(40.7128, -74.0060, 40.7128, -74.0060)
    assert abs(d) < 1e-6
