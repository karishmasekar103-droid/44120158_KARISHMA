
import os
import pandas as pd
import streamlit as st
import plotly.express as px

from groq import Groq
from dotenv import load_dotenv

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

st.set_page_config(
    page_title="Ride-Hailing Trip Analyzer",
    page_icon="🚕",
    layout="wide"
)

st.title("🚕 Ride-Hailing Trip Analyzer")

st.write(
    "AI-powered ride analytics and operations dashboard"
)

REQUIRED_COLUMNS = [
    "trip_id",
    "pickup_zone",
    "drop_zone",
    "start_time",
    "distance_km",
    "fare",
    "rating",
    "cancelled"
]


# ==========================================
# 2. GROQ API CONFIGURATION
# ==========================================

def get_groq_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        return None

    return Groq(api_key=api_key)


# ==========================================
# 3. DATA VALIDATION
# ==========================================

def validate_data(df):

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    if df.empty:
        raise ValueError("CSV file is empty.")

    return df.copy()


# ==========================================
# 4. DATA CLEANING AND OUTLIER DETECTION
# ==========================================

def clean_data(df):

    df = df.copy()

    # Convert data types
    df["distance_km"] = pd.to_numeric(
        df["distance_km"], errors="coerce"
    )

    df["fare"] = pd.to_numeric(
        df["fare"], errors="coerce"
    )

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df["start_time"] = pd.to_datetime(
        df["start_time"], errors="coerce"
    )

    df["pickup_zone"] = (
        df["pickup_zone"].astype("string").str.strip()
    )

    df["drop_zone"] = (
        df["drop_zone"].astype("string").str.strip()
    )

    df["cancelled"] = (
        df["cancelled"].astype("string").str.strip().str.lower()
    )

    # Remove invalid records
    df = df.dropna(subset=REQUIRED_COLUMNS)

    df = df[
        (df["distance_km"] >= 0) &
        (df["fare"] >= 0) &
        (df["rating"].between(1, 5)) &
        (df["pickup_zone"] != "") &
        (df["drop_zone"] != "")
    ].copy()

    if not df["cancelled"].isin(["yes", "no"]).all():
        raise ValueError(
            "Cancelled column must contain Yes or No."
        )

    df["cancelled"] = df["cancelled"].map({
        "yes": "Yes",
        "no": "No"
    })

    # Calculate fare per kilometer
    positive_distance = df["distance_km"] > 0

    df["fare_per_km"] = float("nan")

    df.loc[positive_distance, "fare_per_km"] = (
        df.loc[positive_distance, "fare"] /
        df.loc[positive_distance, "distance_km"]
    )

    # Calculate median fare per km
    median_rate = df.loc[
        positive_distance, "fare_per_km"
    ].median()

    # Identify zero-distance trips
    zero_distance = df["distance_km"] == 0

    # Identify extreme fare per km
    if pd.notna(median_rate):

        extreme_fare = (
            df["fare_per_km"] > 3 * median_rate
        )

    else:

        extreme_fare = pd.Series(
            False, index=df.index
        )

    extreme_fare = extreme_fare.fillna(False)

    # Count excluded trips
    zero_count = int(zero_distance.sum())

    extreme_count = int(
        (extreme_fare & ~zero_distance).sum()
    )

    total_excluded = int(
        (zero_distance | extreme_fare).sum()
    )

    # Remove outliers
    clean = df[
        ~(zero_distance | extreme_fare)
    ].copy()

    return (
        clean,
        total_excluded,
        zero_count,
        extreme_count,
        median_rate
    )


# ==========================================
# 5. CALCULATE ANALYTICS
# ==========================================

def calculate_metrics(df):

    df = df.copy()

    df["hour"] = df["start_time"].dt.hour

    total_trips = len(df)

    cancelled_trips = int(
        (df["cancelled"] == "Yes").sum()
    )

    cancellation_rate = (
        cancelled_trips / total_trips * 100
        if total_trips else 0
    )

    low_rating_trips = int(
        (df["rating"] <= 3).sum()
    )

    low_rating_share = (
        low_rating_trips / total_trips * 100
        if total_trips else 0
    )

    average_fare = df["fare"].mean()

    # Hourly demand
    hourly = (
        df.groupby("hour")
        .size()
        .reset_index(name="trips")
    )

    # Pickup zone demand
    zone = (
        df.groupby("pickup_zone")
        .size()
        .reset_index(name="trips")
        .sort_values("trips", ascending=False)
    )

    # Demand heatmap
    demand = pd.crosstab(
        df["hour"],
        df["pickup_zone"]
    )

    # Fare per km
    fare_zone = (
        df.groupby("pickup_zone")
        .agg(
            average_fare=("fare", "mean"),
            average_fare_per_km=("fare_per_km", "mean")
        )
        .reset_index()
    )

    return {
        "total": total_trips,
        "cancelled": cancelled_trips,
        "cancellation_rate": cancellation_rate,
        "low_rating": low_rating_trips,
        "low_rating_share": low_rating_share,
        "average_fare": average_fare,
        "hourly": hourly,
        "zone": zone,
        "demand": demand,
        "fare_zone": fare_zone
    }


# ==========================================
# 6. AI OPERATIONS BRIEF
# ==========================================

def generate_brief(metrics, excluded, model):

    client = get_groq_client()

    if client is None:
        raise ValueError(
            "Groq API key not found. Check your .env file."
        )

    context = f"""
RIDE-HAILING TRIP ANALYSIS

Total analyzed trips: {metrics['total']}

Excluded outlier trips: {excluded}

Cancelled trips: {metrics['cancelled']}

Cancellation rate:
{metrics['cancellation_rate']:.2f}%

Low rating trips: {metrics['low_rating']}

Low rating share:
{metrics['low_rating_share']:.2f}%

Average fare:
Rs. {metrics['average_fare']:.2f}

Hourly demand:
{metrics['hourly'].to_string(index=False)}

Pickup zone demand:
{metrics['zone'].to_string(index=False)}

Fare per kilometer:
{metrics['fare_zone'].to_string(index=False)}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """
You are an expert ride-hailing operations analyst.

Analyze only the supplied statistics.

Prepare a report containing:

1. Overall trip performance.
2. Peak demand hours.
3. High-demand pickup zones.
4. Cancellation analysis.
5. Rider rating analysis.
6. Fare per kilometer analysis.
7. Driver allocation recommendations.

Never invent statistics.
Do not profile individual riders or drivers.
Give practical recommendations.
"""
            },
            {
                "role": "user",
                "content": context
            }
        ],
        temperature=0.2,
        max_tokens=1500
    )

    result = response.choices[0].message.content

    if not result or not result.strip():
        raise ValueError("AI returned an empty response.")

    return result


# ==========================================
# 7. FOLLOW-UP QUESTIONS
# ==========================================

def ask_ai_question(question, metrics, model):

    client = get_groq_client()

    if client is None:
        raise ValueError("Groq API key not found.")

    context = f"""
Total trips: {metrics['total']}

Cancelled trips: {metrics['cancelled']}

Cancellation rate:
{metrics['cancellation_rate']:.2f}%

Low rating share:
{metrics['low_rating_share']:.2f}%

Average fare:
Rs. {metrics['average_fare']:.2f}

Hourly demand:
{metrics['hourly'].to_string(index=False)}

Zone demand:
{metrics['zone'].to_string(index=False)}

Fare per km:
{metrics['fare_zone'].to_string(index=False)}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """
Answer using only the computed statistics.

Never invent numbers or facts.

If the requested information is unavailable,
clearly explain that it cannot be determined.
"""
            },
            {
                "role": "user",
                "content": (
                    context +
                    "\n\nQuestion: " + question
                )
            }
        ],
        temperature=0.1,
        max_tokens=700
    )

    return response.choices[0].message.content


# ==========================================
# 8. SIDEBAR
# ==========================================

st.sidebar.title("🚕 Ride Analyzer")

st.sidebar.header("Data")

uploaded_file = st.sidebar.file_uploader(
    "Upload trips CSV",
    type=["csv"]
)

st.sidebar.caption(
    "Required: trip_id, pickup_zone, drop_zone, "
    "start_time, distance_km, fare, rating, cancelled"
)

st.sidebar.divider()

st.sidebar.header("AI Settings")

model = st.sidebar.selectbox(
    "Groq model",
    [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ]
)

st.sidebar.caption(
    "Groq API key is loaded from your local .env file."
)


# ==========================================
# 9. LOAD DATASET
# ==========================================

if uploaded_file is None:

    st.info("Upload your trips.csv file to start.")

    if st.button("Load Sample Dataset"):

        sample_path = os.path.join(
            "data", "trips.csv"
        )

        if os.path.exists(sample_path):

            st.session_state["sample_mode"] = True
            st.rerun()

        else:

            st.error(
                "Sample dataset not found. "
                "Please create data/trips.csv."
            )

else:

    st.session_state["sample_mode"] = False


if uploaded_file is not None or st.session_state.get(
    "sample_mode", False
):

    try:

        if uploaded_file is not None:

            raw_df = pd.read_csv(uploaded_file)

        else:

            raw_df = pd.read_csv(
                os.path.join("data", "trips.csv")
            )

        raw_df = validate_data(raw_df)

        # Dataset preview
        st.header("📁 Dataset Preview")

        st.dataframe(
            raw_df.head(10),
            use_container_width=True
        )

        # Clean data
        (
            clean_df,
            excluded,
            zero_count,
            extreme_count,
            median_rate
        ) = clean_data(raw_df)

        st.divider()

        # ==================================
        # 10. DATA QUALITY REPORT
        # ==================================

        st.header("Data Quality Report")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Input Rows",
            len(raw_df)
        )

        c2.metric(
            "Excluded Trips",
            excluded
        )

        c3.metric(
            "Analyzed Trips",
            len(clean_df)
        )

        st.write(
            f"Zero-distance trips excluded: {zero_count}"
        )

        st.write(
            f"Extreme fare/km trips excluded: {extreme_count}"
        )

        if pd.notna(median_rate):

            st.write(
                f"Median fare per km: ₹{median_rate:.2f}"
            )

        if clean_df.empty:

            st.warning(
                "No valid trips available after cleaning."
            )

        else:

            metrics = calculate_metrics(clean_df)

            st.divider()

            # ==================================
            # 11. DASHBOARD
            # ==================================

            st.header("📊 Trip Analytics Dashboard")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Trips",
                metrics["total"]
            )

            c2.metric(
                "Average Fare",
                f"₹{metrics['average_fare']:.2f}"
            )

            c3.metric(
                "Cancellation Rate",
                f"{metrics['cancellation_rate']:.2f}%"
            )

            c4.metric(
                "Low Rating Share",
                f"{metrics['low_rating_share']:.2f}%"
            )

            st.divider()

            # ==================================
            # 12. HOURLY DEMAND
            # ==================================

            st.subheader("Hourly Trip Demand")

            fig1 = px.bar(
                metrics["hourly"],
                x="hour",
                y="trips",
                title="Trips by Hour",
                labels={
                    "hour": "Hour of Day",
                    "trips": "Number of Trips"
                }
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

            # ==================================
            # 13. DEMAND HEATMAP
            # ==================================

            st.subheader("Hour × Zone Demand Heatmap")

            fig2 = px.imshow(
                metrics["demand"],
                labels={
                    "x": "Pickup Zone",
                    "y": "Hour",
                    "color": "Trips"
                },
                aspect="auto",
                title="Demand by Hour and Zone"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            # ==================================
            # 14. FARE PER KM
            # ==================================

            st.subheader("Fare Per Kilometer")

            fig3 = px.bar(
                metrics["fare_zone"],
                x="pickup_zone",
                y="average_fare_per_km",
                title="Average Fare Per KM by Zone",
                labels={
                    "pickup_zone": "Pickup Zone",
                    "average_fare_per_km": "Fare per KM (₹)"
                }
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

            st.divider()

            # ==================================
            # 15. AI OPERATIONS BRIEF
            # ==================================

            st.header("🤖 AI Operations Brief")

            if st.button(
                "Generate Operations Brief",
                type="primary"
            ):

                with st.spinner(
                    "Generating AI operations report..."
                ):

                    try:

                        brief = generate_brief(
                            metrics,
                            excluded,
                            model
                        )

                        st.session_state["operations_brief"] = brief

                    except Exception as e:

                        st.error(
                            f"Groq API Error: {e}"
                        )

            brief = st.session_state.get(
                "operations_brief"
            )

            if brief:

                st.markdown(brief)

                report = (
                    "# Ride-Hailing Operations Brief\n\n"
                    + brief
                )

                st.download_button(
                    "Download Operations Brief",
                    data=report,
                    file_name="operations_brief.md",
                    mime="text/markdown"
                )

            st.divider()

            # ==================================
            # 16. FOLLOW-UP QUESTIONS
            # ==================================

            st.header("💬 Ask AI About Your Trips")

            question = st.text_input(
                "Enter your question",
                placeholder="Which zone has the highest demand?"
            )

            if st.button("Ask AI"):

                if not question.strip():

                    st.warning(
                        "Please enter a question."
                    )

                else:

                    with st.spinner(
                        "AI is analyzing your question..."
                    ):

                        try:

                            answer = ask_ai_question(
                                question,
                                metrics,
                                model
                            )

                            st.subheader("AI Answer")

                            st.markdown(answer)

                        except Exception as e:

                            st.error(
                                f"AI Question Error: {e}"
                            )

    except Exception as e:

        st.error(
            f"Dataset Error: {e}"
        )


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.caption(
    "Ride-Hailing Trip Analyzer | "
    "Python • Streamlit • Pandas • Groq AI"
)
