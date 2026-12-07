import pandas as pd

REQUIRED_COLUMNS = [
    "trip_id", "pickup_zone", "drop_zone", "start_time",
    "distance_km", "fare", "rating", "cancelled"
]

def validate_trips(df):
    errors = []
    if df is None:
        return ["No CSV data was provided."]
    if df.empty:
        return ["The CSV is empty."]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
    return errors

def _cancelled(series):
    return series.astype(str).str.strip().str.lower().isin(["yes", "true", "1", "y"])

def analyze_trips(df):
    errors = validate_trips(df)
    if errors:
        raise ValueError("; ".join(errors))
    data = df.copy()
    for col in ["distance_km", "fare", "rating"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["start_time"] = pd.to_datetime(data["start_time"], errors="coerce")
    data["cancelled_flag"] = _cancelled(data["cancelled"])
    data["pickup_zone"] = data["pickup_zone"].fillna("Unknown").astype(str)
    data["drop_zone"] = data["drop_zone"].fillna("Unknown").astype(str)

    invalid = data["start_time"].isna() | data["distance_km"].isna() | data["fare"].isna()
    data = data.loc[~invalid].copy()
    zero_distance = data["distance_km"] <= 0
    positive = data.loc[~zero_distance].copy()
    positive["fare_per_km"] = positive["fare"] / positive["distance_km"]
    median_fpk = float(positive["fare_per_km"].median()) if not positive.empty else 0.0
    high_outlier = positive["fare_per_km"] > (3 * median_fpk) if median_fpk > 0 else pd.Series(False, index=positive.index)
    excluded = pd.concat([data.loc[zero_distance], positive.loc[high_outlier]]).copy()
    excluded["exclusion_reason"] = [
        "distance is zero or negative" if idx in data.index[zero_distance] else "fare per km is above 3x median"
        for idx in excluded.index
    ]
    clean = positive.loc[~high_outlier].copy()
    clean["hour"] = clean["start_time"].dt.hour
    clean["fare_per_km"] = clean["fare"] / clean["distance_km"]

    total = len(clean)
    cancelled_rate = float(clean["cancelled_flag"].mean()) if total else 0.0
    rated = clean["rating"].dropna()
    low_share = float((rated <= 3).mean()) if len(rated) else 0.0
    summary = {
        "total_trips": total,
        "excluded_trips": len(excluded),
        "zero_distance_excluded": int(zero_distance.sum()),
        "high_fare_per_km_excluded": int(high_outlier.sum()),
        "fare_per_km_median": median_fpk,
        "cancellation_rate": cancelled_rate,
        "low_rating_share": low_share,
        "average_fare": float(clean["fare"].mean()) if total else 0.0,
        "average_distance_km": float(clean["distance_km"].mean()) if total else 0.0,
    }
    hourly = clean.groupby("hour", as_index=False).agg(trips=("trip_id", "count"))
    hour_zone = clean.pivot_table(index="hour", columns="pickup_zone", values="trip_id",
                                  aggfunc="count", fill_value=0).reindex(range(24), fill_value=0)
    zone_summary = clean.groupby("pickup_zone", as_index=False).agg(
        trips=("trip_id", "count"),
        cancellation_rate=("cancelled_flag", "mean"),
        average_rating=("rating", "mean"),
    )
    fare_zone = clean.groupby("pickup_zone", as_index=False).agg(
        avg_fare_per_km=("fare_per_km", "mean")
    )
    return {
        "clean": clean, "excluded": excluded, "summary": summary,
        "hourly": hourly, "hour_zone": hour_zone, "zone_summary": zone_summary,
        "fare_zone": fare_zone,
    }

def build_ai_context(result):
    s = result["summary"]
    lines = ["SUMMARY (computed by pandas):"]
    lines.extend([f"- {k}: {v}" for k, v in s.items()])
    lines.append("\nHOURLY DEMAND:")
    lines.append(result["hourly"].to_string(index=False))
    lines.append("\nPICKUP ZONE SUMMARY:")
    lines.append(result["zone_summary"].round(3).to_string(index=False))
    lines.append("\nFARE PER KM BY ZONE:")
    lines.append(result["fare_zone"].round(3).to_string(index=False))
    lines.append("\nOnly these aggregate computed tables may be used. Do not infer individual identities.")
    return "\n".join(lines)
