import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class AWSIntelligentDetector:
    """
    Hybrid rule-based + machine-learning anomaly detection for AWS observations.
    Monitors temperature (°C), pressure (hPa), and relative humidity (%).

    Confidence and severity are heuristic demonstration scores, not calibrated
    probabilities. Physical limits are configurable prototype defaults.
    """

    FEATURES = ("temperature", "pressure", "humidity")

    def __init__(self, window_size=30, contamination=0.05):
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 3:
            raise ValueError("window_size must be an integer of at least 3.")
        if not isinstance(contamination, (int, float)) or not 0.0 < contamination <= 0.5:
            raise ValueError("contamination must be greater than 0 and at most 0.5.")

        self.window_size = window_size
        # Standardisation prevents pressure's larger numeric scale from
        # dominating temperature and humidity in the multivariate model.
        self.model = make_pipeline(
            StandardScaler(),
            IsolationForest(contamination=float(contamination), random_state=42),
        )
        self.history = []
        self.is_trained = False
        self.fault_count = 0
        self.total_frames = 0

        self.PHYSICAL_LIMITS = {
            "temperature": (-10.0, 55.0),
            "pressure": (900.0, 1050.0),
            "humidity": (0.0, 100.0),
        }
        # These are per-observation demonstration thresholds, not rates per unit time.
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

    @staticmethod
    def compute_dew_point(temp, humidity):
        """Magnus-Tetens dew-point estimate in °C for RH in (0, 100]."""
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
                raise ValueError(
                    f"Baseline {feature} values must be within [{low}, {high}]."
                )

        self.model.fit(df)
        self.is_trained = True
        self.history = df.tail(self.window_size).to_dict(orient="records")
        self.fault_count = 0
        self.total_frames = 0

    def process_realtime_reading(self, current_reading):
        """
        Evaluate one telemetry frame.
        Returns (is_anomaly, severity, confidence, root_cause, explanation, imputed).
        Invalid input raises ValueError before detector state is changed.
        """
        reading = self._validated_reading(current_reading)
        self.total_frames += 1

        is_anomaly = False
        severity = 0.0
        confidence = 0.98
        root_cause = "Nominal Operation"
        explanation = "No configured physical, temporal, or multivariate check flagged this observation."
        imputed = reading.copy()

        # Stage 1: Hard physical limits.
        for param, (low, high) in self.PHYSICAL_LIMITS.items():
            val = reading[param]
            if val < low or val > high:
                self.fault_count += 1
                return (
                    True, 1.0, 0.99, "Hard Boundary Fault",
                    f"{param.capitalize()} ({val}) exceeded configured prototype bounds [{low}, {high}].",
                    self._impute(param),
                )

        # Stage 2: Temporal checks use only observations from this stream/station.
        if len(self.history) >= 3:
            hist_df = pd.DataFrame(self.history)
            last = self.history[-1]

            if all(
                np.allclose(hist_df[col].iloc[-3:], reading[col], atol=1e-4, rtol=0.0)
                for col in self.FEATURES
            ):
                self.fault_count += 1
                return (
                    True, 0.85, 0.95, "Frozen Sensor / Comm Lock",
                    "All monitored parameters remained unchanged across consecutive frames.",
                    self._impute(None),
                )

            for param in self.FEATURES:
                delta = abs(reading[param] - float(last[param]))
                if delta > self.MAX_RATE_OF_CHANGE[param]:
                    self.fault_count += 1
                    sev = min(1.0, round(delta / (self.MAX_RATE_OF_CHANGE[param] * 2), 2))
                    return (
                        True, sev, 0.94, "Non-Meteorological Spike",
                        f"Change of {delta:.2f} in {param} exceeded the configured "
                        "per-observation demonstration threshold.",
                        self._impute(param),
                    )

        # Stage 3: Multivariate model. Dew point is not used as an error test:
        # by definition, dew point cannot exceed air temperature at valid RH.
        if self.is_trained:
            features = pd.DataFrame([[reading[f] for f in self.FEATURES],], columns=self.FEATURES)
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

        self.history.append(reading.copy())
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
