import pandas as pd
import pytest
from analysis import REQUIRED_COLUMNS, validate_trips, analyze_trips

def sample():
    return pd.DataFrame([
        ["1","A","B","2026-01-01 10:00",5,100,5,"No"],
        ["2","A","C","2026-01-01 23:55",4,80,2,"Yes"],
        ["3","B","A","2026-01-02 00:05",2,40,4,"No"],
        ["4","B","A","2026-01-02 01:00",0,30,3,"No"],
        ["5","C","A","2026-01-02 02:00",1,5000,5,"No"],
    ], columns=REQUIRED_COLUMNS)

def test_valid_schema():
    assert validate_trips(sample()) == []

def test_missing_column():
    assert "fare" in validate_trips(sample().drop(columns=["fare"]))[0]

def test_empty():
    assert validate_trips(pd.DataFrame(columns=REQUIRED_COLUMNS))

def test_zero_distance_excluded():
    r=analyze_trips(sample())
    assert r["summary"]["zero_distance_excluded"] == 1

def test_high_fare_outlier_excluded():
    r=analyze_trips(sample())
    assert r["summary"]["high_fare_per_km_excluded"] >= 1

def test_cancelled_trip_with_fare_retained():
    r=analyze_trips(sample())
    assert "2" in r["clean"]["trip_id"].values
    assert r["clean"].loc[r["clean"]["trip_id"]=="2","cancelled_flag"].iloc[0]

def test_hour_crosses_midnight():
    r=analyze_trips(sample())
    assert 23 in r["clean"]["hour"].values
    assert 0 in r["clean"]["hour"].values

def test_missing_rating_denominator():
    df=sample()
    df.loc[0,"rating"]=None
    r=analyze_trips(df)
    assert 0 <= r["summary"]["low_rating_share"] <= 1

def test_cancelled_case_whitespace():
    df=sample()
    df.loc[0,"cancelled"]=" yes "
    r=analyze_trips(df)
    assert r["clean"].loc[r["clean"]["trip_id"]=="1","cancelled_flag"].iloc[0]

def test_hourly_table_exists():
    r=analyze_trips(sample())
    assert "trips" in r["hourly"].columns

def test_all_excluded_safe():
    df=sample().iloc[[3]].copy()
    r=analyze_trips(df)
    assert r["clean"].empty
    assert r["summary"]["excluded_trips"] == 1


def test_invalid_timestamp_not_analyzed():
    df=sample()
    df.loc[0,"start_time"]="not-a-date"
    r=analyze_trips(df)
    assert "1" not in r["clean"]["trip_id"].values
