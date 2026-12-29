# Intelligent AWS Anomaly Detection System

A Streamlit-based academic prototype for exploring anomaly detection in Automatic Weather Station (AWS) observations. It combines rule-based sensor validation with an Isolation Forest model to flag unusual temperature, pressure, and humidity readings.

> **Project status:** Academic prototype for SIH26073. It does not connect to live AWS hardware or an operational weather service. Fault-injection scenarios are simulated for demonstration and testing.

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key features](#key-features)
- [How it works](#how-it-works)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Dataset format](#dataset-format)
- [Getting started](#getting-started)
- [Deploy on Streamlit Community Cloud](#deploy-on-streamlit-community-cloud)
- [Using the dashboard](#using-the-dashboard)
- [Limitations and responsible interpretation](#limitations-and-responsible-interpretation)
- [Roadmap](#roadmap)
- [Author](#author)

## Overview

Automatic Weather Stations collect environmental observations that need to be checked for sensor errors and unusual values. This project demonstrates a hybrid approach to flagging potentially abnormal observations and presenting the results in an interactive dashboard.

The prototype monitors three parameters:

| Parameter | Unit |
|---|---|
| Temperature | °C |
| Atmospheric pressure | hPa |
| Relative humidity | % |

## Architecture

```text
CSV upload ──► schema/alias mapping ──► row validation ──► hybrid detector ──► results + export
                                                  ▲
Bundled reference CSV ──► Isolation Forest baseline ┘

Simulated telemetry ──► scenario generator ──► same detector ──► session history + alert log
```

The historical batch workflow and telemetry simulator are intentionally separate. Uploaded data is evaluated against the bundled reference baseline; it is not used to retrain that baseline during analysis.

## Key features

- **Interactive dashboard:** View the latest observation, telemetry history, charts, and anomaly audit log.
- **Hybrid detection:** Combine physical-boundary and temporal checks with an Isolation Forest baseline model.
- **Timestamp-aware detection:** Normalise sudden-change checks by elapsed time and flag non-increasing station timestamps.
- **Gradual sensor-drift detection:** Fit a rolling trend over timestamped observations and flag sustained rates above configurable prototype limits.
- **Visible detection diagnostics:** Show the selected station's active thresholds, timestamp-check status, ML baseline status, and drift-window requirements in the main dashboard. The simulator advances in virtual 10-minute steps so the gradual-drift scenario can be demonstrated without waiting in real time.
- **Station-specific limits:** Edit temperature, pressure, and humidity bounds independently for each demonstration station.
- **Demonstration scenarios:** Test a temperature spike, frozen sensor, out-of-range humidity, and gradual weather change.
- **Estimated replacement values:** Display rolling-median estimates for flagged readings.
- **Batch CSV analysis:** Process every uploaded observation against a separate reference baseline, retaining and flagging missing readings.
- **Complete export:** Download every analysed row with anomaly labels, explanations, estimated replacements, and original input fields.
- **Live stream export:** Download the separate simulated telemetry session.
- **Session audit trail:** Review flagged observations, severity, confidence, and explanations.
- **Station-isolated simulation:** Each demonstration station maintains its own detector and temporal history so readings from different stations are not compared as one continuous sensor stream.
- **Monitoring analytics:** Review session-wide alert counts, alert rates, station activity, and fault-category distribution.
- **Alert workflow:** Filter alerts by station, review status, and severity; acknowledge reviewed alerts without altering detector results.
- **Animated interface:** Subtle entrance animations respect the operating system's reduced-motion preference.

## How it works

The application now has two separate workflows:

### Historical CSV batch analysis

1. Upload a CSV and click **Analyse all uploaded rows**.
2. Map supported column aliases to temperature, pressure, and humidity. Optional timestamp/date and station ID columns are recognised.
3. Fit a fresh Isolation Forest detector on the bundled reference dataset, not on the uploaded test file.
4. Process every uploaded row in order, with separate temporal history for each station ID.
5. Retain missing/non-numeric observations and flag them as data-quality faults instead of silently dropping them.
6. Detect configured physical-boundary violations, elapsed-time-normalised spikes, repeated frozen readings, gradual drift, and model outliers.
7. When timestamps are supplied, require increasing timestamps per station and use actual elapsed time for change-rate checks. Without timestamps, the detector retains its backward-compatible per-observation change check; drift analysis is skipped.
8. Configure demonstration physical bounds for each live-simulator station in the sidebar. Uploaded stations use the prototype defaults unless their station configuration is supplied by the application.
7. Review row-level explanations and download the complete analysed CSV, including the original input columns.

### Live demonstration stream

The **Generate next reading** control remains a separate simulated stream. It processes one demonstration observation per click and has its own telemetry export. Each selectable demonstration station has an independent detector history. Session-wide analytics combine station activity, while the live sensor charts show the currently selected station. It does not represent batch analysis of an uploaded file.

The scenario selector injects controlled test values; these are demonstrations, not faults collected from physical sensors.

## Technology stack

- Python
- Streamlit
- pandas and NumPy
- scikit-learn (Isolation Forest)
- Plotly

## Project structure

```text
sih26073-aws-monitor/
├── app.py                 # Streamlit dashboard and session workflow
├── detector.py            # Hybrid anomaly detection logic
├── sample_aws_data.csv    # Bundled baseline/example dataset
├── requirements.txt       # Python dependencies
└── README.md
```

## Dataset format

Upload a CSV with these three weather parameters (one row per observation):

```csv
station_id,date,temperature,pressure,humidity
AWS001,2026-11-29 09:00:00,24.5,1012.8,62.0
AWS001,2026-11-29 09:10:00,25.1,1012.4,60.5
AWS002,2026-11-29 09:00:00,22.1,1014.2,68.0
```

Required numeric parameters and units:

- `temperature`: degrees Celsius
- `pressure`: hectopascals (hPa)
- `humidity`: relative humidity in percent

The batch uploader also recognises common aliases such as `temp`, `temp_c`, `atmospheric_pressure`, `pressure_hpa`, `rh`, and `relative_humidity`. Optional time columns include `timestamp`, `date`, `datetime`, and `time`; optional station columns include `station_id`, `station`, and `aws_id`.

Missing or non-numeric sensor values are retained as rows and flagged as **Missing / Invalid Sensor Data**. They are not silently removed. The batch analysis export contains every uploaded row, row-level anomaly fields, estimated replacement values, explanations, and the original input columns prefixed with `Input_`.

The batch workflow uses the bundled `sample_aws_data.csv` as its reference model baseline. Uploaded test data is evaluated against that separate baseline rather than being used to train itself. Each station ID gets its own temporal history.

**Data provenance matters:** Verify the source, station identity, units, collection period, and quality of any uploaded dataset before describing it as real AWS observations. The bundled CSV should not be presented as verified operational Indian AWS data unless its provenance has been independently established.

## Getting started

### Prerequisites

- Python 3.10 or later
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Naveen022004/sih26073-aws-monitor.git
cd sih26073-aws-monitor
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
2. Select **Create app**.
3. Choose repository `Naveen022004/sih26073-aws-monitor`.
4. Select branch `main` and main file path `app.py`.
5. Deploy and review the application logs if dependency installation or startup fails.

**Live demo:** [Open the AWS Anomaly Monitor](https://sih26073-aws-monitor-28sj4xdrevkxlstecef5w3.streamlit.app/). Availability depends on the Streamlit Community Cloud deployment status.

## Using the dashboard

1. Start the Streamlit app.
2. For historical data, upload a CSV in the sidebar and click **Analyse all uploaded rows**.
3. Review the uploaded-row, anomaly, normal, and missing/invalid counts.
4. Inspect the row-level anomaly results and explanations.
5. Click **Download complete analysed CSV** to export all processed observations.
6. For the separate live demonstration, choose a station label and test scenario, then click **Generate next reading**.
7. Use **Download live telemetry CSV** to export only the live demonstration session.

The station labels are demonstration labels; they do not establish a connection to the named physical locations. Alert acknowledgement is an in-session review status only; it is not persisted to a database or external incident-management system.

## Limitations and responsible interpretation

- The application is a prototype and does not ingest live AWS telemetry.
- Fault scenarios are simulated; they are not verified sensor-fault events.
- The Isolation Forest model is fitted to the selected baseline. Its output depends on the representativeness and quality of that data.
- The configured station physical limits, hourly change limits, and drift thresholds are demonstration settings, not universal meteorological standards. They require calibration against traceable station metadata and representative observations.
- Timestamp-aware checks depend on trustworthy timestamps and input row order. The detector flags non-increasing timestamps; it does not silently sort the source data.
- Drift detection is a rolling linear-trend heuristic. It can miss nonlinear faults and may flag genuine weather trends; it is not a certified sensor-calibration method.
- The displayed confidence and health index are prototype indicators, not calibrated probabilities or certified sensor-reliability measurements.
- Rolling-median replacement values are estimates and should not be treated as recovered ground-truth observations.
- Operational use would require representative labelled datasets, station-specific calibration, validation, monitoring, and domain-expert review.

## Roadmap

- Validate thresholds and drift behaviour using traceable, labelled AWS observations.
- Add model evaluation with precision, recall, F1-score, and false-alarm analysis on a documented test set.
- Add explainable model outputs and station-level diagnostics.
- Persist alerts and telemetry with an auditable database layer.
- Connect authenticated live telemetry only after a reliable ingestion and monitoring layer is implemented.

## Author

**Naveen Sindhu**  
[GitHub: @Naveen022004](https://github.com/Naveen022004)
