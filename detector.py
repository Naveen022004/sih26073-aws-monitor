import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class AWSIntelligentDetector:
    """
    Hybrid AI + rule-based anomaly detection for AWS observations.
    Monitors temperature (°C), pressure (hPa), and relative humidity (%).
    """

    FEATURES = ("temperature", "pressure", "humidity")

    def __init__(self, window_size=30, contamination=0.05):
        if not isinstance(window_size, int) or window_size < 3:
            raise ValueError("window_size must be an integer of at least 3.")
        if not 0.0 < contamination <= 0.5:
            raise ValueError("contamination must be greater than 0 and at most 0.5.")

        self.window_size = window_size
        self.model = IsolationForest(contamination=contamination, random_state=42)
        self.history = []
        self.is_trained = False
        self.fault_count = 0
        self.total_frames = 0

        self.PHYSICAL_LIMITS = {
            "temperature": (-10.0, 55.0),
            "pressure": (900.0, 1050.0),
            "humidity": (0.0, 100.0),
        }
        self.MAX_RATE_OF_CHANGE = {
            "temperature": 3.0,
            "pressure": 2.0,
            "humidity": 10.0,
        }

    @classmethod
    def _validated_reading(cls, reading):
        """Return a finite numeric reading or raise a descriptive ValueError."""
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

    def compute_dew_point(self, temp, humidity):
        """Magnus-Tetens estimate of dew point in °C."""
        a, b = 17.27, 237.7
        alpha = ((a * temp) / (b + temp)) + np.log(max(humidity, 0.1) / 100.0)
        return (b * alpha) / (a - alpha)

    def fit_baseline(self, historical_data):
        """Fit the Isolation Forest on validated historical observations."""
        if not historical_data:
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

        self.model.fit(df)
        self.is_trained = True
        self.history = df.tail(self.window_size).to_dict(orient="records")

    def process_realtime_reading(self, current_reading):
        """
        Evaluate one telemetry frame.
        Returns (is_anomaly, severity, confidence, root_cause, explanation, imputed).
        Invalid input raises ValueError before detector state is changed.
        """
        reading = self._validated_reading(current_reading)
        self.total_frames += 1
        t = reading["temperature"]
        p = reading["pressure"]
        h = reading["humidity"]

        is_anomaly = False
        severity = 0.0
        confidence = 0.98
        root_cause = "Nominal Operation"
        explanation = "All parameters align with diurnal cycles and thermodynamic laws."
        imputed = reading.copy()

        # Stage 1: Hard physical limits.
        for param, (low, high) in self.PHYSICAL_LIMITS.items():
            val = reading[param]
            if val < low or val > high:
                self.fault_count += 1
                return (
                    True, 1.0, 0.99, "Hard Boundary Fault",
                    f"{param.capitalize()} ({val}) exceeded physical sensor bounds [{low}, {high}].",
                    self._impute(param),
                )

        # Stage 2: Temporal rate-of-change and frozen-sensor checks.
        if len(self.history) >= 3:
            hist_df = pd.DataFrame(self.history)
            last = self.history[-1]

            if all(
                np.allclose(hist_df[col].iloc[-3:], reading[col], atol=1e-4)
                for col in self.FEATURES
            ):
                self.fault_count += 1
                return (
                    True, 0.85, 0.95, "Frozen Sensor / Comm Lock",
                    "Zero variance across 3 consecutive frames; sensor bus likely hung.",
                    self._impute(None),
                )

            for param in self.FEATURES:
                delta = abs(reading[param] - float(last[param]))
                if delta > self.MAX_RATE_OF_CHANGE[param]:
                    self.fault_count += 1
                    sev = min(1.0, round(delta / (self.MAX_RATE_OF_CHANGE[param] * 2), 2))
                    return (
                        True, sev, 0.94, "Non-Meteorological Spike",
                        f"Sudden jump of {delta:.2f} in {param} violates atmospheric inertia.",
                        self._impute(param),
                    )

        # Stage 3: Multivariate ML and thermodynamic consistency.
        if self.is_trained:
            features = pd.DataFrame([[t, p, h]], columns=self.FEATURES)
            pred = self.model.predict(features)[0]
            score = float(-self.model.score_samples(features)[0])
            dp = self.compute_dew_point(t, h)

            if t < dp - 0.5:
                self.fault_count += 1
                return (
                    True, 0.90, 0.96, "Thermodynamic Inconsistency",
                    f"Temp ({t:.1f}°C) fell below Dew Point ({dp:.1f}°C) without saturation balance.",
                    self._impute(None),
                )
            if pred == -1:
                self.fault_count += 1
                sev = float(np.clip(round(score * 1.5, 2), 0.45, 0.92))
                return (
                    True, sev, 0.88, "Multivariate Drift",
                    "Joint distribution of T-P-H deviates from learned seasonal baseline.",
                    self._impute(None),
                )

        self.history.append(reading.copy())
        if len(self.history) > self.window_size:
            self.history.pop(0)

        return is_anomaly, severity, confidence, root_cause, explanation, imputed

    def _impute(self, target_param):
        """Estimate a replacement from the rolling history median."""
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
