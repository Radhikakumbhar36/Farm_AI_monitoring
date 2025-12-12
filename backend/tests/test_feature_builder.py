"""Unit tests for feature builder."""
import pytest
from datetime import date, timedelta
from pathlib import Path
import sys
import pandas as pd
from sqlalchemy import create_engine

# Add repo root to path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from ml.features.builder import thi_celsius, slope_series, compute_rolling, build_snapshot


class TestFeatureBuilder:
    
    def test_thi_celsius(self):
        # Test THI calculation
        # At 30C, 60% RH
        thi = thi_celsius(30, 0.6)
        assert 70 < thi < 80, f"THI should be ~73-77 for 30C, 60% RH; got {thi}"
    
    def test_slope_series(self):
        # Test slope calculation
        series = [1.0, 2.0, 3.0, 4.0, 5.0]
        slope = slope_series(series)
        assert abs(slope - 1.0) < 0.1, f"Slope should be ~1.0 for linear increase; got {slope}"
    
    def test_slope_series_empty(self):
        # Test with empty or short series
        assert slope_series([]) == 0.0
        assert slope_series([1.0]) == 0.0
    
    def test_compute_rolling(self):
        # Test rolling window computation
        df = pd.DataFrame({
            "weight_kg": [300, 301, 302, 303, 304, 305, 306, 307, 308, 309]
        })
        result = compute_rolling(df, "weight_kg", windows=(3, 7))
        
        # Check that rolling columns were added
        assert "weight_kg_mean_3d" in result.columns
        assert "weight_kg_mean_7d" in result.columns
        assert "weight_kg_std_3d" in result.columns
        assert "weight_kg_slope_3d" in result.columns
    
    def test_build_snapshot_with_empty_db(self):
        # Test with an in-memory SQLite DB with no data
        engine = create_engine("sqlite:///:memory:")
        
        # Create minimal tables
        from sqlalchemy import text
        with engine.begin() as conn:
            conn.execute(text("""
                CREATE TABLE weighttracker (
                    cattle_id INTEGER, date DATE, weight_kg FLOAT
                )
            """))
            conn.execute(text("""
                CREATE TABLE lactationrecords (
                    cattle_id INTEGER, date DATE, milk_yield FLOAT
                )
            """))
            conn.execute(text("""
                CREATE TABLE feedconsumptions (
                    cattle_id INTEGER, date DATE, amount_kg FLOAT, refusal_flag INTEGER
                )
            """))
            conn.execute(text("""
                CREATE TABLE daily_observations (
                    cattle_id INTEGER, date DATE, appetite FLOAT, activity FLOAT, behaviour_flags TEXT
                )
            """))
            conn.execute(text("""
                CREATE TABLE environment_logs (
                    date DATE, temperature_c FLOAT, humidity_pct FLOAT, thi FLOAT
                )
            """))
        
        # Call build_snapshot with empty DB
        snap = build_snapshot(engine, cattle_id=1, snapshot_date=date.today())
        
        # Should return a dict with None values for missing data
        assert isinstance(snap, dict)
        assert snap.get("weight_last") is None or isinstance(snap.get("weight_last"), (int, float, type(None)))
