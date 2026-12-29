import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from detector import AWSIntelligentDetector

st.set_page_config(
    page_title="SIH26073 | AWS Anomaly Intelligence",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["temperature", "pressure", "humidity"]
DEFAULT_DATA = "sample_aws_data.csv"
MAX_LOG_ROWS = 300

COLUMN_ALIASES = {
    "temperature": [
        "temperature", "temp", "temp_c", "temperature_c",
        "air_temperature", "raw_temp",
    ],
    "pressure": [
        "pressure", "pres", "pressure_hpa", "atmospheric_pressure",
        "raw_pres",
    ],
    "humidity": [
        "humidity", "rh", "relative_humidity", "humidity_percent",
        "relative_humidity_percent", "raw_hum",
    ],
}
TIME_ALIASES = ["timestamp", "date", "datetime", "time", "observation_time"]
STATION_ALIASES = ["station_id", "station", "station_code", "aws_id"]

# Demonstration defaults only; operators should calibrate these with validated
# station metadata and domain expertise before using real observations.
STATION_DEFAULT_LIMITS = {
    "AWS-PB-01 (Ludhiana)": {
        "temperature": (-10.0, 55.0), "pressure": (900.0, 1050.0), "humidity": (0.0, 100.0),
    },
    "AWS-HP-04 (Shimla)": {
        "temperature": (-20.0, 45.0), "pressure": (650.0, 1050.0), "humidity": (0.0, 100.0),
    },
    "AWS-RJ-09 (Jodhpur)": {
        "temperature": (-5.0, 55.0), "pressure": (850.0, 1050.0), "humidity": (0.0, 100.0),
    },
}


def load_baseline():
    """Load the bundled, separate reference dataset used to fit the ML model."""
    try:
        frame = pd.read_csv(DEFAULT_DATA)
    except FileNotFoundError as exc:
        raise ValueError(
            f"{DEFAULT_DATA} was not found. Keep it in the repository beside app.py."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Could not read the bundled baseline: {exc}") from exc

    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        raise ValueError("Bundled baseline is missing: " + ", ".join(missing))

    for column in FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)

    if len(frame) < 10:
        raise ValueError("The bundled baseline needs at least 10 valid observations.")
    return frame.reset_index(drop=True)


def _normalise_column_name(value):
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def analyse_uploaded_csv(uploaded_file, baseline):
    """
    Analyse every uploaded row against a separate bundled baseline.
    Missing/invalid readings are preserved and explicitly flagged, not dropped.
    """
    try:
        original = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
    except Exception as exc:
        raise ValueError(f"Could not read uploaded CSV: {exc}") from exc

    if original.empty:
        raise ValueError("The uploaded CSV has no data rows.")

    lookup = {_normalise_column_name(column): column for column in original.columns}
    resolved = {}
    for feature, aliases in COLUMN_ALIASES.items():
        source_column = next((lookup[name] for name in aliases if name in lookup), None)
        if source_column is None:
            raise ValueError(
                f"Missing {feature} column. Accepted names: {', '.join(aliases)}."
            )
        resolved[feature] = source_column

    timestamp_column = next(
        (lookup[name] for name in TIME_ALIASES if name in lookup), None
    )
    station_column = next(
        (lookup[name] for name in STATION_ALIASES if name in lookup), None
    )

    data = pd.DataFrame(index=original.index)
    for feature, source_column in resolved.items():
        data[feature] = pd.to_numeric(original[source_column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)

    # Fit a fresh detector on the repository's reference data, never on the
    # uploaded test file. This prevents injected faults contaminating the baseline.
    detectors_by_station = {}
    previous_by_station = {}
    identical_runs = {}

    output_rows = []
    for position, (_, source_row) in enumerate(original.iterrows()):
        row_values = data.iloc[position]
        station_value = source_row[station_column] if station_column else None
        station_key = (
            str(station_value) if pd.notna(station_value) else "__single_station__"
        )
        if station_key not in detectors_by_station:
            station_detector = AWSIntelligentDetector(
                physical_limits=STATION_DEFAULT_LIMITS.get(
                    station_key, AWSIntelligentDetector.DEFAULT_PHYSICAL_LIMITS
                )
            )
            station_detector.fit_baseline(
                baseline[FEATURES].to_dict(orient="records")
            )
            # Keep the trained model, but do not compare the first uploaded row
            # with the final row of an unrelated bundled reference time series.
            # Temporal/frozen-sensor checks must use this station's uploaded rows.
            station_detector.reset_history()
            detectors_by_station[station_key] = station_detector
        detector = detectors_by_station[station_key]
        missing_features = [
            feature for feature in FEATURES if pd.isna(row_values[feature])
        ]
        raw = {
            feature: (
                float(row_values[feature])
                if feature not in missing_features
                else np.nan
            )
            for feature in FEATURES
        }

        timestamp = source_row[timestamp_column] if timestamp_column else None
        if timestamp is not None and pd.isna(timestamp):
            timestamp = None
        station_id = station_value

        if missing_features:
            # Do not discard incomplete rows: record them as data-quality faults.
            detector.total_frames += 1
            detector.fault_count += 1
            anomaly = True
            severity = 1.0
            confidence = 0.99
            cause = "Missing / Invalid Sensor Data"
            explanation = (
                "Missing or non-numeric value in: "
                + ", ".join(missing_features)
                + ". The observation was retained and not passed to the ML model."
            )
            healed = detector._impute(None)
            previous_by_station.pop(station_key, None)
            identical_runs[station_key] = 0
            detector.reset_history()
        else:
            reading = {key: float(raw[key]) for key in FEATURES}
            previous_uploaded_reading = previous_by_station.get(station_key)
            identical_run = identical_runs.get(station_key, 0)

            if previous_uploaded_reading is not None and all(
                np.isclose(
                    reading[key], previous_uploaded_reading[key],
                    rtol=0.0, atol=1e-6,
                )
                for key in FEATURES
            ):
                identical_run += 1
            else:
                identical_run = 1

            # Three identical consecutive complete observations are a likely
            # frozen sensor/communication lock. Flag the third and later repeats.
            if identical_run >= 3:
                detector.total_frames += 1
                detector.fault_count += 1
                anomaly = True
                severity = 0.85
                confidence = 0.95
                cause = "Frozen Sensor / Comm Lock"
                explanation = (
                    f"All three weather parameters repeated unchanged for "
                    f"{identical_run} consecutive uploaded rows."
                )
                healed = detector._impute(None)
            else:
                (
                    anomaly,
                    severity,
                    confidence,
                    cause,
                    explanation,
                    healed,
                ) = detector.process_realtime_reading(reading, timestamp=timestamp)

            previous_by_station[station_key] = reading
            identical_runs[station_key] = identical_run

        result = {
            "Source_Row": position + 1,
            "Timestamp": timestamp,
            "Station_ID": station_id,
            "Raw_Temp": raw["temperature"],
            "Raw_Pres": raw["pressure"],
            "Raw_Hum": raw["humidity"],
            "Healed_Temp": healed["temperature"],
            "Healed_Pres": healed["pressure"],
            "Healed_Hum": healed["humidity"],
            "Anomaly": bool(anomaly),
            "Severity": float(severity),
            "Confidence": float(confidence),
            "Root_Cause": cause,
            "Explanation": explanation,
        }
        # Keep original uploaded columns in the export for traceability.
        for column in original.columns:
            result[f"Input_{column}"] = source_row[column]
        output_rows.append(result)

    results = pd.DataFrame(output_rows)
    summary = {
        "total": len(results),
        "anomalies": int(results["Anomaly"].sum()),
        "normal": int((~results["Anomaly"]).sum()),
        "missing_or_invalid": int(
            results["Root_Cause"].eq("Missing / Invalid Sensor Data").sum()
        ),
    }
    return results, summary


def initialise(data):
    baseline_rows = data[FEATURES].to_dict(orient="records")
    station_ids = [
        "AWS-PB-01 (Ludhiana)",
        "AWS-HP-04 (Shimla)",
        "AWS-RJ-09 (Jodhpur)",
    ]
    station_detectors = {}
    station_limits = {}
    for station_id in station_ids:
        limits = {
            key: tuple(value)
            for key, value in STATION_DEFAULT_LIMITS[station_id].items()
        }
        detector = AWSIntelligentDetector(physical_limits=limits)
        detector.fit_baseline(baseline_rows)
        detector.reset_history()
        station_detectors[station_id] = detector
        station_limits[station_id] = limits

    st.session_state.station_detectors = station_detectors
    st.session_state.station_limits = station_limits
    st.session_state.baseline = data
    st.session_state.stream_log = []
    st.session_state.alert_log = []
    st.session_state.step = 0
    st.session_state.last_reading_by_station = {station_id: None for station_id in station_ids}
    st.session_state.last_timestamp_by_station = {station_id: None for station_id in station_ids}


def next_reading(scenario, station_id):
    """Get the next baseline observation and optionally inject a test fault."""
    data = st.session_state.baseline
    row = data.iloc[st.session_state.step % len(data)]
    st.session_state.step += 1

    reading = {key: float(row[key]) for key in FEATURES}
    if scenario == "Temperature sensor spike (+20 °C)":
        reading["temperature"] += 20.0
    elif scenario == "Humidity out of range (120%)":
        reading["humidity"] = 120.0
    elif scenario == "Frozen sensor":
        history = st.session_state.station_detectors[station_id].history
        if history:
            frozen = history[-1].copy()
            while len(history) < 3:
                history.insert(0, frozen.copy())
            history[-3:] = [frozen.copy(), frozen.copy(), frozen.copy()]
            reading = frozen.copy()
    elif scenario == "Storm-front test (gradual valid change)":
        previous = st.session_state.last_reading_by_station.get(station_id) or reading
        reading = {
            "temperature": max(-5.0, previous["temperature"] - 0.4),
            "pressure": previous["pressure"] - 0.3,
            "humidity": min(99.0, previous["humidity"] + 1.5),
        }
    return reading


def process_one_frame(scenario, station_id):
    detector = st.session_state.station_detectors[station_id]
    reading = next_reading(scenario, station_id)
    previous_timestamp = st.session_state.last_timestamp_by_station.get(station_id)
    # The simulator advances in deterministic 10-minute steps so gradual
    # drift can be demonstrated without waiting for real wall-clock time.
    timestamp = (
        previous_timestamp + pd.Timedelta(minutes=10)
        if previous_timestamp is not None
        else pd.Timestamp.now(tz="UTC")
    )
    st.session_state.last_timestamp_by_station[station_id] = timestamp
    result = detector.process_realtime_reading(reading, timestamp=timestamp)
    is_anomaly, severity, confidence, cause, explanation, healed = result

    record = {
        "Alert_ID": f"ALT-{st.session_state.step:06d}",
        "Status": "Open" if is_anomaly else "Normal",
        "Timestamp": timestamp,
        "Station_ID": station_id,
        "Raw_Temp": reading["temperature"],
        "Raw_Pres": reading["pressure"],
        "Raw_Hum": reading["humidity"],
        "Healed_Temp": healed["temperature"],
        "Healed_Pres": healed["pressure"],
        "Healed_Hum": healed["humidity"],
        "Anomaly": bool(is_anomaly),
        "Severity": float(severity),
        "Confidence": float(confidence),
        "Root_Cause": cause,
        "Explanation": explanation,
        "Scenario": scenario,
    }
    st.session_state.stream_log.append(record)
    st.session_state.stream_log = st.session_state.stream_log[-MAX_LOG_ROWS:]
    if is_anomaly:
        st.session_state.alert_log.insert(0, record)
        st.session_state.alert_log = st.session_state.alert_log[:MAX_LOG_ROWS]
    st.session_state.last_reading_by_station[station_id] = reading



st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#eaf1ff; --muted:#9aabc4; --line:rgba(148,163,184,.18); --panel:rgba(17,31,54,.72); --cyan:#55d6e8; --blue:#779cff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%,rgba(36,91,145,.24),transparent 36%),radial-gradient(ellipse at 92% 8%,rgba(21,130,133,.13),transparent 30%),#07111f; color:var(--ink); }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1440px; padding-top:2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
h1 { font-size:2.45rem !important; line-height:1.12 !important; }
h2 { font-size:1.55rem !important; margin-top:.5rem !important; }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(24,43,70,.9),rgba(12,25,44,.9)); border:1px solid var(--line); border-radius:16px; padding:17px 18px; box-shadow:0 10px 30px rgba(0,0,0,.12); }
@keyframes riseIn { from { opacity:0; transform:translateY(9px); } to { opacity:1; transform:translateY(0); } }
.hero { animation:riseIn .65s ease-out both; }
[data-testid="stMetric"] { animation:riseIn .55s ease-out both; }
@media(prefers-reduced-motion:reduce){ .hero,[data-testid="stMetric"] { animation:none !important; } }
[data-testid="stMetricLabel"] p { color:#a9bad1 !important; font-size:.82rem !important; }
[data-testid="stMetricValue"] { color:#f3f7ff !important; font-family:'Space Grotesk',sans-serif; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0c1b30,#091525); border-right:1px solid var(--line); }
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#eaf1ff; }
.stButton>button,.stDownloadButton>button { border-radius:11px; border:1px solid rgba(119,156,255,.32); min-height:2.7rem; font-weight:600; }
.stButton>button[kind="primary"] { background:linear-gradient(100deg,#2878c7,#1aa6ad); border:0; color:white; }
.stButton>button:hover,.stDownloadButton>button:hover { border-color:var(--cyan); color:white; }
[data-testid="stFileUploader"] section { background:rgba(18,34,57,.65); border:1px dashed rgba(119,156,255,.4); border-radius:14px; }
[data-testid="stDataFrame"],[data-testid="stPlotlyChart"] { border:1px solid var(--line); border-radius:15px; overflow:hidden; background:rgba(12,25,44,.5); }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:13px; background:rgba(17,31,54,.45); }
.hero { padding:26px 30px; border:1px solid rgba(119,156,255,.25); border-radius:22px; background:linear-gradient(115deg,rgba(22,54,88,.95),rgba(12,42,58,.92) 58%,rgba(13,37,55,.9)); margin-bottom:1.2rem; box-shadow:0 18px 55px rgba(0,0,0,.18); }
.eyebrow { color:#75dce8; font-size:.75rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin-bottom:.7rem; }
.hero p { color:#b8c9df; font-size:1rem; margin:.55rem 0 0 0; }
.pill { display:inline-block; border:1px solid rgba(85,214,232,.32); background:rgba(85,214,232,.09); color:#8ce8ef; padding:5px 10px; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.04em; margin-right:6px; }
.section-note { color:#9aabc4; font-size:.9rem; margin-top:-.5rem; margin-bottom:1rem; }
hr { border-color:var(--line) !important; }
@media(max-width:700px){ h1{font-size:1.8rem !important;} .hero{padding:21px;} }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">SIH26073 · Weather intelligence platform</div>
  <h1>Atmospheric Sensor Intelligence</h1>
  <p>Monitor weather observations, investigate sensor anomalies, and review data quality through a hybrid rules + machine-learning workflow.</p>
  <div style="margin-top:17px">
    <span class="pill">HYBRID AI</span><span class="pill">ISOLATION FOREST</span><span class="pill">SENSOR HEALTH</span><span class="pill">CSV ANALYSIS</span>
  </div>
</div>
""", unsafe_allow_html=True)


if "station_detectors" not in st.session_state:
    try:
        initialise(load_baseline())
        st.session_state.data_source = DEFAULT_DATA
    except ValueError as error:
        st.error(str(error))
        st.stop()

# Migrate sessions created by an earlier dashboard version without discarding
# their station histories or resetting the current monitoring session.
if "station_limits" not in st.session_state:
    st.session_state.station_limits = {
        station_id: {
            feature: tuple(detector.PHYSICAL_LIMITS[feature])
            for feature in FEATURES
        }
        for station_id, detector in st.session_state.station_detectors.items()
    }
if "last_timestamp_by_station" not in st.session_state:
    st.session_state.last_timestamp_by_station = {
        station_id: None for station_id in st.session_state.station_detectors
    }

with st.sidebar:
    st.markdown("### 📁 Historical data")
    uploaded = st.file_uploader(
        "Upload AWS observations",
        type=["csv"],
        help=(
            "Upload a CSV with temperature, pressure and humidity columns. "
            "Optional timestamp/date and station_id columns are supported."
        ),
        key="batch_csv_uploader",
    )
    if st.button("Analyse all uploaded rows", type="primary", use_container_width=True):
        if uploaded is None:
            st.warning("Choose a CSV file first.")
        else:
            try:
                batch_results, batch_summary = analyse_uploaded_csv(
                    uploaded, st.session_state.baseline
                )
                st.session_state.batch_results = batch_results
                st.session_state.batch_summary = batch_summary
                st.session_state.batch_filename = uploaded.name
                st.success(
                    f"Analysed all {batch_summary['total']} uploaded rows."
                )
            except ValueError as error:
                st.error(str(error))

    if st.button("Clear batch results", use_container_width=True):
        st.session_state.pop("batch_results", None)
        st.session_state.pop("batch_summary", None)
        st.session_state.pop("batch_filename", None)

    st.divider()
    st.markdown("### 📡 Telemetry simulator")
    station_id = st.selectbox(
        "Station node",
        ["AWS-PB-01 (Ludhiana)", "AWS-HP-04 (Shimla)", "AWS-RJ-09 (Jodhpur)"],
    )
    st.caption("Station labels are demonstration labels, not live connections.")
    st.caption(
        "Timestamped readings use elapsed-time checks and rolling drift analysis. "
        "The simulator advances by 10 virtual minutes per generated observation."
    )
    with st.expander("Configure selected station sensor limits"):
        st.caption(
            "Editable prototype bounds for this station only. These defaults are "
            "not certified meteorological limits."
        )
        selected_limits = st.session_state.station_limits[station_id]
        edited_limits = {}
        for feature in FEATURES:
            lower_col, upper_col = st.columns(2)
            current_low, current_high = selected_limits[feature]
            with lower_col:
                lower = st.number_input(
                    f"{feature.title()} minimum",
                    value=float(current_low),
                    key=f"limit_{station_id}_{feature}_min",
                )
            with upper_col:
                upper = st.number_input(
                    f"{feature.title()} maximum",
                    value=float(current_high),
                    key=f"limit_{station_id}_{feature}_max",
                )
            edited_limits[feature] = (float(lower), float(upper))
        if all(low < high for low, high in edited_limits.values()):
            st.session_state.station_limits[station_id] = edited_limits
            st.session_state.station_detectors[station_id].set_physical_limits(
                edited_limits
            )
        else:
            st.warning("Each minimum must be lower than its maximum. Previous limits remain active.")
    scenario = st.selectbox(
        "Next observation",
        [
            "Normal observation",
            "Temperature sensor spike (+20 °C)",
            "Frozen sensor",
            "Humidity out of range (120%)",
            "Storm-front test (gradual valid change)",
        ],
    )
    generate = st.button("▶ Generate next reading", use_container_width=True)
    if st.button("Reset telemetry", use_container_width=True):
        initialise(st.session_state.baseline)
        st.rerun()

if generate:
    process_one_frame(scenario, station_id)

# Make the advanced detection features visible without requiring users to
# discover them in the sidebar or infer them from a hidden detector class.
st.subheader("Advanced detection engine")
st.markdown(
    "<div class=\"section-note\">Active configuration for the selected station. "
    "The simulator advances in virtual 10-minute intervals to make temporal "
    "checks and gradual drift observable during a short demo.</div>",
    unsafe_allow_html=True,
)
active_detector = st.session_state.station_detectors[station_id]
active_limits = st.session_state.station_limits[station_id]
engine_cols = st.columns(4)
engine_cols[0].metric("Timestamp checks", "Active", help="Elapsed-time normalised changes and timestamp ordering are evaluated.")
engine_cols[1].metric(
    "Drift window",
    f"{active_detector.min_drift_points} / {active_detector.drift_window}",
    help="Minimum timestamped observations required / rolling window size.",
)
engine_cols[2].metric("Station profile", station_id.split(" (")[0])
engine_cols[3].metric("ML baseline", "Fitted" if active_detector.is_trained else "Not fitted")
limits_view = pd.DataFrame(
    [
        {"Sensor": feature.title(), "Minimum": bounds[0], "Maximum": bounds[1]}
        for feature, bounds in active_limits.items()
    ]
)
with st.expander("View active station thresholds", expanded=True):
    st.dataframe(limits_view, use_container_width=True, hide_index=True)
st.info(
    "To see gradual drift detection: select **Storm-front test (gradual valid change)** "
    "in the sidebar and generate at least 6 readings for the same station. "
    "The simulator advances by 10 minutes per reading; this is demonstration time, "
    "not a real sensor sampling clock."
)

# Batch analysis is separate from the live demonstration stream.
st.header("Historical data intelligence")
st.markdown("<div class=\"section-note\">Batch analysis · Every uploaded row is retained, classified, and available for export.</div>", unsafe_allow_html=True)
if "batch_results" in st.session_state:
    batch = st.session_state.batch_results
    summary = st.session_state.batch_summary
    st.caption(
        f"File: **{st.session_state.batch_filename}** · "
        "Every source row is retained in the analysis and export."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Uploaded rows", summary["total"])
    b2.metric("Detected anomalies", summary["anomalies"])
    b3.metric("Normal rows", summary["normal"])
    b4.metric("Missing/invalid rows", summary["missing_or_invalid"])

    if summary["anomalies"]:
        st.warning(
            f"{summary['anomalies']} of {summary['total']} observations were flagged. "
            "Review the root-cause explanations before treating any replacement "
            "value as trustworthy."
        )
    else:
        st.success("No observations were flagged by the configured checks.")

    st.subheader("Observation review")
    display_columns = [
        "Source_Row", "Timestamp", "Station_ID", "Raw_Temp", "Raw_Pres",
        "Raw_Hum", "Anomaly", "Severity", "Confidence", "Root_Cause",
        "Healed_Temp", "Healed_Pres", "Healed_Hum",
    ]
    st.dataframe(
        batch[display_columns],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "⬇ Download complete analysed CSV",
        data=batch.to_csv(index=False).encode("utf-8"),
        file_name="aws_batch_analysis_results.csv",
        mime="text/csv",
        use_container_width=True,
        key="download_batch_results",
    )

    if summary["total"]:
        chart = go.Figure()
        chart.add_trace(
            go.Scatter(
                x=batch["Source_Row"], y=batch["Raw_Temp"],
                mode="lines+markers", name="Raw temperature",
            )
        )
        chart.add_trace(
            go.Scatter(
                x=batch["Source_Row"], y=batch["Healed_Temp"],
                mode="lines", name="Estimated temperature",
                line={"dash": "dash"},
            )
        )
        flagged = batch[batch["Anomaly"]]
        if not flagged.empty:
            chart.add_trace(
                go.Scatter(
                    x=flagged["Source_Row"], y=flagged["Raw_Temp"],
                    mode="markers", name="Flagged observations",
                    marker={"symbol": "x", "size": 12},
                )
            )
        chart.update_layout(
            title="Uploaded temperature observations",
            xaxis_title="Source row",
            yaxis_title="Temperature (°C)",
            height=380, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color":"#dce8f8"},
        )
        st.plotly_chart(chart, use_container_width=True)
        with st.expander("Review anomaly explanations"):
            flagged_columns = [
                "Source_Row", "Root_Cause", "Severity", "Confidence", "Explanation"
            ]
            st.dataframe(
                batch.loc[batch["Anomaly"], flagged_columns],
                use_container_width=True,
                hide_index=True,
            )
else:
    st.info(
        "Upload a historical AWS CSV in the sidebar and click "
        "**Analyse all uploaded rows**. This batch workflow analyses the complete "
        "file; it does not merely load it as a training baseline."
    )

st.divider()
st.header("Live telemetry laboratory")
st.markdown("<div class=\"section-note\">Interactive simulation · Generate controlled readings to explore the detector response.</div>", unsafe_allow_html=True)
st.caption(
    f"Active node: **{station_id}** · Reference baseline: "
    f"**{st.session_state.data_source}** · "
    f"{len(st.session_state.baseline)} valid reference observations"
)

logs = st.session_state.stream_log
latest = next(
    (record for record in reversed(logs) if record["Station_ID"] == station_id),
    None,
)
detector = st.session_state.station_detectors[station_id]
health_score = max(
    0.0,
    round(
        100.0 * (1.0 - detector.fault_count / max(1, detector.total_frames)),
        1,
    ),
)

m1, m2, m3, m4 = st.columns(4)
if latest:
    m1.metric("🌡️ Temperature", f"{latest['Raw_Temp']:.2f} °C")
    m2.metric("⏲️ Pressure", f"{latest['Raw_Pres']:.2f} hPa")
    m3.metric("💧 Humidity", f"{latest['Raw_Hum']:.2f} %")
else:
    m1.metric("🌡️ Temperature", "—")
    m2.metric("⏲️ Pressure", "—")
    m3.metric("💧 Humidity", "—")
m4.metric("🩺 Sensor health index", f"{health_score:.1f}%")

if latest:
    if latest["Anomaly"]:
        st.error(
            f"🚨 **{latest['Root_Cause']}** · Severity: "
            f"**{latest['Severity']:.2f}** · Confidence: "
            f"**{latest['Confidence']:.0%}**\n\n"
            f"**Explanation:** {latest['Explanation']}\n\n"
            f"**Estimated replacement:** T={latest['Healed_Temp']:.2f} °C, "
            f"P={latest['Healed_Pres']:.2f} hPa, H={latest['Healed_Hum']:.2f}%"
        )
    else:
        st.success(f"✅ **No anomaly flagged.** {latest['Explanation']}")
else:
    st.info("Choose a test scenario and click **Generate next reading** to begin.")

if logs:
    stream = pd.DataFrame(logs)
    stream = stream[stream["Station_ID"] == station_id].copy()
    left, right = st.columns(2)
    with left:
        fig_temp = go.Figure()
        fig_temp.add_trace(
            go.Scatter(
                x=stream["Timestamp"], y=stream["Raw_Temp"],
                mode="lines+markers", name="Observed temperature",
            )
        )
        fig_temp.add_trace(
            go.Scatter(
                x=stream["Timestamp"], y=stream["Healed_Temp"],
                mode="lines", name="Estimated replacement",
                line={"dash": "dash"},
            )
        )
        fig_temp.update_layout(
            title="Live temperature: observed vs estimated",
            height=360, xaxis_title="Time", yaxis_title="°C", template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color":"#dce8f8"},
        )
        st.plotly_chart(fig_temp, use_container_width=True)

    with right:
        fig_ph = go.Figure()
        fig_ph.add_trace(
            go.Scatter(
                x=stream["Timestamp"], y=stream["Raw_Pres"],
                mode="lines+markers", name="Pressure (hPa)",
            )
        )
        fig_ph.add_trace(
            go.Scatter(
                x=stream["Timestamp"], y=stream["Raw_Hum"],
                mode="lines+markers", name="Humidity (%)", yaxis="y2",
            )
        )
        fig_ph.update_layout(
            title="Live pressure and relative humidity",
            height=340,
            yaxis={"title": "hPa"},
            yaxis2={"title": "%", "overlaying": "y", "side": "right"}, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color":"#dce8f8"},
        )
        st.plotly_chart(fig_ph, use_container_width=True)

    st.subheader("Telemetry timeline")
    st.dataframe(
        stream.sort_values("Timestamp", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download live telemetry CSV",
        data=stream.to_csv(index=False).encode("utf-8"),
        file_name="aws_telemetry_log.csv",
        mime="text/csv",
        key="download_live_log",
    )

st.subheader("📊 Monitoring analytics")
if logs:
    all_stream = pd.DataFrame(logs)
    total_readings = len(all_stream)
    total_alerts = int(all_stream["Anomaly"].sum())
    analytics_cols = st.columns(4)
    analytics_cols[0].metric("Total readings", total_readings)
    analytics_cols[1].metric("Alerts raised", total_alerts)
    analytics_cols[2].metric(
        "Alert rate", f"{(100 * total_alerts / max(1, total_readings)):.1f}%"
    )
    analytics_cols[3].metric(
        "Stations active", int(all_stream["Station_ID"].nunique())
    )
    cause_counts = (
        all_stream.loc[all_stream["Anomaly"], "Root_Cause"]
        .value_counts()
        .rename_axis("Fault category")
        .reset_index(name="Alerts")
    )
    station_counts = (
        all_stream.groupby("Station_ID", as_index=False)
        .agg(Readings=("Anomaly", "size"), Alerts=("Anomaly", "sum"))
    )
    analytics_left, analytics_right = st.columns(2)
    with analytics_left:
        if not cause_counts.empty:
            cause_chart = go.Figure(go.Bar(
                x=cause_counts["Fault category"],
                y=cause_counts["Alerts"],
                text=cause_counts["Alerts"],
                textposition="auto",
            ))
            cause_chart.update_layout(
                title="Alert distribution by fault category",
                height=320,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#dce8f8"},
                xaxis_title="Fault category",
                yaxis_title="Alerts",
            )
            st.plotly_chart(cause_chart, use_container_width=True)
        else:
            st.info("No alerts yet. Generate a test scenario to populate analytics.")
    with analytics_right:
        st.markdown("**Station activity summary**")
        st.dataframe(station_counts, use_container_width=True, hide_index=True)
else:
    st.info("Monitoring analytics will appear after the first simulated reading.")

st.subheader("🚨 Alert investigation and acknowledgement")
if st.session_state.alert_log:
    alerts_df = pd.DataFrame(st.session_state.alert_log)
    filter_cols = st.columns(3)
    station_filter = filter_cols[0].selectbox(
        "Filter station",
        ["All stations"] + sorted(alerts_df["Station_ID"].dropna().unique().tolist()),
        key="alert_station_filter",
    )
    status_filter = filter_cols[1].selectbox(
        "Alert status", ["All", "Open", "Acknowledged"], key="alert_status_filter"
    )
    severity_filter = filter_cols[2].selectbox(
        "Minimum severity", ["All", "0.50+", "0.80+", "0.95+"],
        key="alert_severity_filter",
    )
    filtered_alerts = alerts_df.copy()
    if station_filter != "All stations":
        filtered_alerts = filtered_alerts[filtered_alerts["Station_ID"] == station_filter]
    if status_filter != "All":
        filtered_alerts = filtered_alerts[filtered_alerts["Status"] == status_filter]
    if severity_filter != "All":
        minimum = float(severity_filter.replace("+", ""))
        filtered_alerts = filtered_alerts[filtered_alerts["Severity"] >= minimum]
    st.caption(
        f"Showing {len(filtered_alerts)} of {len(alerts_df)} recorded alerts. "
        "Acknowledgement records review status only; it does not change detector output."
    )
    if not filtered_alerts.empty:
        st.dataframe(
            filtered_alerts[
                ["Alert_ID", "Timestamp", "Station_ID", "Status", "Scenario",
                 "Root_Cause", "Severity", "Confidence", "Explanation"]
            ],
            use_container_width=True,
            hide_index=True,
        )
        open_alerts = filtered_alerts[filtered_alerts["Status"] == "Open"]
        if not open_alerts.empty:
            alert_options = {
                f"{row.Alert_ID} · {row.Station_ID} · {row.Root_Cause}": row.Alert_ID
                for row in open_alerts.itertuples()
            }
            selected_alert_label = st.selectbox(
                "Select alert to acknowledge",
                list(alert_options.keys()),
                key="acknowledge_alert_select",
            )
            if st.button("Mark selected alert as acknowledged", key="acknowledge_alert_button"):
                selected_alert_id = alert_options[selected_alert_label]
                for alert in st.session_state.alert_log:
                    if alert["Alert_ID"] == selected_alert_id:
                        alert["Status"] = "Acknowledged"
                        break
                st.rerun()
    else:
        st.info("No alerts match the selected filters.")
else:
    st.info("No live demonstration anomalies have been recorded in this session.")

with st.expander("About this prototype and its data"):
    st.write(
        "The batch uploader analyses every uploaded CSV row against the separate "
        "bundled reference baseline. Missing/non-numeric readings are retained and "
        "flagged. The live demonstration stream is a separate workflow. Test "
        "scenarios are simulated fault injections, not live station telemetry. "
        "Verify dataset provenance before presenting data as real AWS observations."
    )
