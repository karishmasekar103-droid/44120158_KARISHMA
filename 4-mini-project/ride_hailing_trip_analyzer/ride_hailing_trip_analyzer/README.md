# Ride-Hailing Trip Analyzer (AI-50)

A Streamlit application that analyzes ride-hailing trip CSV data with pandas and uses the Groq API to produce an aggregate operations brief and answer follow-up questions.

## Features
- CSV upload, preview, required-column validation and empty-file handling
- Excludes zero/negative-distance trips and trips whose fare/km is above 3× the median, before analysis
- Reports exclusion counts and reasons
- Hour × pickup-zone demand heatmap and average fare/km chart
- Pandas metrics for cancellation rate and low-rating share (rating ≤ 3)
- Groq-generated operations brief and follow-up Q&A based only on computed aggregate tables
- Downloadable Markdown brief

## Dataset
Expected file: `data/trips.csv` (300+ sample rows included). Required columns:
`trip_id, pickup_zone, drop_zone, start_time, distance_km, fare, rating, cancelled`

The included dataset is synthetic. Replace it with a suitable public or synthetic dataset. Do not upload personal or confidential data.

## Setup
1. Install Python 3.10 or newer.
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and set your Groq API key:
   ```env
   GROQ_API_KEY=your_actual_key
   ```
   Never commit `.env` or put the key in source code.
5. Run:
   ```bash
   streamlit run app.py
   ```

Without a key, upload and statistical analysis still work; AI features show a clear configuration message.

## AI workflow
1. Pandas validates and cleans the uploaded data.
2. Pandas calculates exclusions, demand, fare/km, cancellations and rating aggregates.
3. Only the compact aggregate tables needed for the task are sent to Groq; the raw CSV is not sent.
4. The model writes the brief or answers a follow-up question. All numerical metrics remain pandas-computed.

Prompts are stored in `prompts/operations_brief.txt` and `prompts/follow_up.txt`. Default model: `llama-3.3-70b-versatile` (editable in the sidebar).

## Outlier rule
Rows with distance ≤ 0 are excluded. For remaining rows, fare/km is calculated and its median is computed before filtering. Rows with fare/km strictly greater than 3× that median are excluded. Both exclusion categories are counted. Rows with invalid required numeric/date values are ignored during analysis; they are not counted as fare/km outliers.

## Metric definitions
- Cancellation rate: share of analyzed trips whose `cancelled` value is Yes/True/1/Y.
- Low-rating share: share of non-null ratings ≤ 3 among analyzed trips with a rating.
- Demand: trip count grouped by pickup-zone and hour of day.
- Fare/km: fare divided by distance for each retained trip.

## Testing
Run:
```bash
pytest -q
```
See `test-log.md` for the test cases and recorded results.

## Streamlit Community Cloud deployment
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app pointing to `app.py`.
3. Add `GROQ_API_KEY` under App settings → Secrets:
   ```toml
   GROQ_API_KEY = "your_actual_key"
   ```
4. Deploy and test with the included `data/trips.csv`.
5. Add the deployed URL below.

Live app link: _Add your Streamlit Community Cloud URL here._

## Responsible AI
- Analyze aggregate operations data only; do not profile riders or drivers.
- Use synthetic/public data only; do not upload personal/confidential data.
- Verify report figures against pandas tables before submission.
- AI suggestions are decision support, not automatic dispatch instructions.
