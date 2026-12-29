import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class AWSIntelligentDetector:
    """
    Hybrid rule-based + machine-learning anomaly detection for AWS observations.

    Timestamped observations use elapsed-time-normalised change limits and a
    rolling linear-trend drift check. Untimestamped inputs retain the legacy
    per-observation change check. Scores are heuristic prototype indicators,
    not calibrated probabilities or operational meteorological standards.
    """

    FEATURES = ("temperature", "pressure", "humidity")

    DEFAULT_PHYSICAL_LIMITS = {
        "temperature": (-10.0, 55.0),
        "pressure": (900.0, 1050.0),
        "humidity": (0.0, 100.0),
    }
    MAX_RATE_OF_CHANGE = {
        "temperature": 3.0,
        "pressure": 2.0,
        "humidity": 10.0,
    }
    MAX_CHANGE_PER_HOUR = {
        "temperature": 3.0,
        "pressure": 2.0,
        "humidity": 10.0,
    }
    MAX_DRIFT_PER_HOUR = {
        "temperature": 1.5,
        "pressure": 1.0,
        "humidity": 5.0,
    }

    def __init__(
        self,
        window_size=30,
        contamination=0.05,
        physical_limits=None,
        max_change_per_hour=None,
        max_drift_per_hour=None,
        drift_window=8,
        min_drift_points=6,
    ):
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 3:
            raise ValueError("window_size must be an integer of at least 3.")
        if not isinstance(contamination, (int, float)) or not 0.0 < contamination <= 0.5:
            raise ValueError("contamination must be greater than 0 and at most 0.5.")
        if not isinstance(drift_window, int) or drift_window < 3:
            raise ValueError("drift_window must be an integer of at least 3.")
        if not isinstance(min_drift_points, int) or not 3 <= min_drift_points <= drift_window:
            raise ValueError("min_drift_points must be between 3 and drift_window.")

        self.window_size = window_size
        self.drift_window = drift_window
        self.min_drift_points = min_drift_points
        self.model = make_pipeline(
            StandardScaler(),
            IsolationForest(contamination=float(contamination), random_state=42),
        )
        self.history = []
        self.is_trained = False
        self.fault_count = 0
        self.total_frames = 0
        self.PHYSICAL_LIMITS = self._validate_limits(
            physical_limits or self.DEFAULT_PHYSICAL_LIMITS,
            "physical_limits",
            allow_negative=True,
        )
        self.MAX_CHANGE_PER_HOUR = self._validate_rate_config(
            max_change_per_hour or self.MAX_CHANGE_PER_HOUR,
            "max_change_per_hour",
        )
        self.MAX_DRIFT_PER_HOUR = self._validate_rate_config(
            max_drift_per_hour or self.MAX_DRIFT_PER_HOUR,
            "max_drift_per_hour",
        )

    @classmethod
    def _validate_limits(cls, limits, name, allow_negative=False):
        if not isinstance(limits, dict) or set(limits) != set(cls.FEATURES):
            raise ValueError(f"{name} must define exactly: {', '.join(cls.FEATURES)}.")
        validated = {}
        for feature in cls.FEATURES:
            try:
                low, high = (float(value) for value in limits[feature])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}[{feature}] must be a numeric (low, high) pair.") from exc
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(f"{name}[{feature}] must contain finite values with low < high.")
            validated[feature] = (low, high)
        return validated

    @classmethod
    def _validate_rate_config(cls, config, name):
        if not isinstance(config, dict) or set(config) != set(cls.FEATURES):
            raise ValueError(f"{name} must define exactly: {', '.join(cls.FEATURES)}.")
        validated = {}
        for feature in cls.FEATURES:
            try:
                value = float(config[feature])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}[{feature}] must be numeric.") from exc
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name}[{feature}] must be finite and greater than zero.")
            validated[feature] = value
        return validated

    def set_physical_limits(self, limits):
        """Replace this station detector's physical limits after validation."""
        self.PHYSICAL_LIMITS = self._validate_limits(limits, "physical_limits")

    def reset_history(self):
        """Clear temporal observations without discarding the fitted ML baseline."""
        self.history = []

    @classmethod
    def _validated_reading(cls, reading):
        if not isinstance(reading, dict):
            raise ValueError("A reading must be a dictionary.")
        missing = [feature for feature in cls.FEATURES if feature not in reading]
        if missing:
            raise ValueError("Reading is missing required fields: " + ", ".join(missing))
        values = {}
        for feature in cls.FEATURES:
            try:
                value = float(reading[feature])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{feature} must be a numeric value.") from exc
            if not np.isfinite(value):
                raise ValueError(f"{feature} must be finite; NaN and infinity are not valid.")
            values[feature] = value
        return values

    @staticmethod
    def _parse_timestamp(timestamp):
        if timestamp is None:
            return None
        try:
            parsed = pd.Timestamp(timestamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("timestamp must be a valid date/time value or None.") from exc
        if pd.isna(parsed):
            raise ValueError("timestamp must be a valid date/time value or None.")
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize("UTC")
        else:
            parsed = parsed.tz_convert("UTC")
        return parsed

    @staticmethod
    def compute_dew_point(temp, humidity):
        """Magnus-Tetens dew-point estimate in °C for RH in (0, 100%]."""
        temp = float(temp)
        humidity = float(humidity)
        if not np.isfinite(temp) or not np.isfinite(humidity):
            raise ValueError("Temperature and humidity must be finite.")
        if not 0.0 < humidity <= 100.0:
            raise ValueError("Humidity must be greater than 0 and at most 100 percent.")
        a, b = 17.27, 237.7
        alpha = ((a * temp) / (b + temp)) + np.log(humidity / 100.0)
        return (b * alpha) / (a - alpha)

    def fit_baseline(self, historical_data):
        """Fit a scaled Isolation Forest on validated historical observations."""
        if historical_data is None:
            raise ValueError("historical_data must contain at least 10 observations.")
        df = pd.DataFrame(historical_data)
        missing = [feature for feature in self.FEATURES if feature not in df.columns]
        if missing:
            raise ValueError("Baseline is missing required fields: " + ", ".join(missing))
        df = df.loc[:, self.FEATURES].apply(pd.to_numeric, errors="coerce")
        values = df.to_numpy(dtype=float)
        if len(df) < 10:
            raise ValueError("Baseline must contain at least 10 observations.")
        if not np.isfinite(values).all():
            raise ValueError("Baseline readings must contain only finite numeric values.")
        for feature, (low, high) in self.PHYSICAL_LIMITS.items():
            if ((df[feature] < low) | (df[feature] > high)).any():
                raise ValueError(f"Baseline {feature} values must be within [{low}, {high}].")
        self.model.fit(df)
        self.is_trained = True
        self.history = df.tail(self.window_size).to_dict(orient="records")
        self.fault_count = 0
        self.total_frames = 0

    def _drift_result(self, history, reading, timestamp):
        if timestamp is None:
            return None
        points = [
            item for item in history
            if item.get("_timestamp") is not None
        ][-(self.drift_window - 1):]
        points = points + [{**reading, "_timestamp": timestamp}]
        if len(points) < self.min_drift_points:
            return None
        elapsed_hours = np.array(
            [(item["_timestamp"] - points[0]["_timestamp"]).total_seconds() / 3600.0
             for item in points],
            dtype=float,
        )
        if not np.isfinite(elapsed_hours).all() or np.any(np.diff(elapsed_hours) <= 0):
            return None
        for feature in self.FEATURES:
            values = np.array([item[feature] for item in points], dtype=float)
            slope = float(np.polyfit(elapsed_hours, values, 1)[0])
            limit = self.MAX_DRIFT_PER_HOUR[feature]
            if abs(slope) > limit:
                return (
                    feature,
                    slope,
                    limit,
                    min(1.0, round(abs(slope) / (limit * 2.0), 2)),
                )
        return None

    def process_realtime_reading(self, current_reading, timestamp=None):
        """
        Evaluate one observation.

        Returns (is_anomaly, severity, confidence, root_cause, explanation, imputed).
        Timestamp is optional for backwards compatibility. Timestamped inputs
        use elapsed-time change limits and rolling drift detection.
        """
        reading = self._validated_reading(current_reading)
        parsed_timestamp = self._parse_timestamp(timestamp)
        self.total_frames += 1

        is_anomaly = False
        severity = 0.0
        confidence = 0.98
        root_cause = "Nominal Operation"
        explanation = "No configured physical, temporal, drift, or multivariate check flagged this observation."
        imputed = reading.copy()

        for param, (low, high) in self.PHYSICAL_LIMITS.items():
            val = reading[param]
            if val < low or val > high:
                self.fault_count += 1
                return (
                    True, 1.0, 0.99, "Hard Boundary Fault",
                    f"{param.capitalize()} ({val}) exceeded this station's configured bounds [{low}, {high}].",
                    self._impute(param),
                )

        if self.history:
            last = self.history[-1]
            last_timestamp = last.get("_timestamp")
            if parsed_timestamp is not None and last_timestamp is not None:
                elapsed_hours = (parsed_timestamp - last_timestamp).total_seconds() / 3600.0
                if elapsed_hours <= 0:
                    self.fault_count += 1
                    return (
                        True, 0.95, 0.99, "Invalid Timestamp Sequence",
                        "The observation timestamp is not later than the previous timestamp for this station.",
                        self._impute(None),
                    )
                for param in self.FEATURES:
                    delta = abs(reading[param] - float(last[param]))
                    allowed = self.MAX_CHANGE_PER_HOUR[param] * elapsed_hours
                    if delta > allowed:
                        self.fault_count += 1
                        severity = min(1.0, round(delta / max(allowed * 2.0, 1e-9), 2))
                        return (
                            True, severity, 0.94, "Time-Normalised Sensor Spike",
                            f"{param.capitalize()} changed by {delta:.2f} in {elapsed_hours:.2f} hours; "
                            f"the configured limit for this interval is {allowed:.2f}.",
                            self._impute(param),
                        )
            else:
                for param in self.FEATURES:
                    delta = abs(reading[param] - float(last[param]))
                    if delta > self.MAX_RATE_OF_CHANGE[param]:
                        self.fault_count += 1
                        sev = min(1.0, round(delta / (self.MAX_RATE_OF_CHANGE[param] * 2), 2))
                        return (
                            True, sev, 0.94, "Non-Meteorological Spike",
                            f"Change of {delta:.2f} in {param} exceeded the configured "
                            "per-observation limit because a complete timestamp interval was unavailable.",
                            self._impute(param),
                        )

            if len(self.history) >= 3 and all(
                np.allclose(
                    pd.DataFrame(self.history).loc[:, self.FEATURES][col].iloc[-3:],
                    reading[col],
                    atol=1e-4,
                    rtol=0.0,
                )
                for col in self.FEATURES
            ):
                self.fault_count += 1
                return (
                    True, 0.85, 0.95, "Frozen Sensor / Comm Lock",
                    "All monitored parameters remained unchanged across consecutive frames.",
                    self._impute(None),
                )

        drift = self._drift_result(self.history, reading, parsed_timestamp)
        if drift is not None:
            feature, slope, limit, drift_severity = drift
            self.fault_count += 1
            return (
                True, drift_severity, 0.90, "Gradual Sensor Drift",
                f"{feature.capitalize()} shows a rolling trend of {slope:.2f} per hour, "
                f"above the configured drift limit of {limit:.2f} per hour.",
                self._impute(feature),
            )

        if self.is_trained:
            features = pd.DataFrame([[reading[f] for f in self.FEATURES]], columns=self.FEATURES)
            pred = self.model.predict(features)[0]
            score = float(-self.model.score_samples(features)[0])
            if pred == -1:
                self.fault_count += 1
                sev = float(np.clip(round(score * 1.5, 2), 0.45, 0.92))
                return (
                    True, sev, 0.88, "Multivariate Outlier",
                    "The joint temperature-pressure-humidity pattern differs from the fitted reference baseline.",
                    self._impute(None),
                )

        history_item = reading.copy()
        history_item["_timestamp"] = parsed_timestamp
        self.history.append(history_item)
        if len(self.history) > self.window_size:
            self.history.pop(0)
        return is_anomaly, severity, confidence, root_cause, explanation, imputed

    def _impute(self, target_param):
        """Estimate replacement values from available rolling history medians."""
        if not self.history:
            return {"temperature": 24.0, "pressure": 1013.0, "humidity": 60.0}
        hist_df = pd.DataFrame(self.history)
        imputed = {}
        for param in self.FEATURES:
            if param == target_param or target_param is None:
                imputed[param] = round(float(hist_df[param].median()), 2)
            else:
                imputed[param] = round(float(hist_df[param].iloc[-1]), 2)
        return imputed
