import unittest

import numpy as np
import pandas as pd

from detector import AWSIntelligentDetector


def baseline_rows(count=40):
    return [
        {
            "temperature": 20.0 + (index % 5) * 0.2,
            "pressure": 1010.0 + (index % 4) * 0.3,
            "humidity": 55.0 + (index % 6) * 0.5,
        }
        for index in range(count)
    ]


class DetectorInputValidationTests(unittest.TestCase):
    def test_valid_baseline_trains_scaled_detector(self):
        detector = AWSIntelligentDetector()
        detector.fit_baseline(baseline_rows())
        self.assertTrue(detector.is_trained)
        self.assertEqual(len(detector.history), 30)
        self.assertIn("standardscaler", detector.model.named_steps)

    def test_baseline_rejects_too_few_rows(self):
        with self.assertRaisesRegex(ValueError, "at least 10"):
            AWSIntelligentDetector().fit_baseline(baseline_rows(9))

    def test_baseline_rejects_non_finite_values(self):
        rows = baseline_rows()
        rows[0]["temperature"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            AWSIntelligentDetector().fit_baseline(rows)

    def test_baseline_rejects_out_of_range_values(self):
        rows = baseline_rows()
        rows[0]["humidity"] = 120
        with self.assertRaisesRegex(ValueError, "within"):
            AWSIntelligentDetector().fit_baseline(rows)

    def test_custom_station_limits_are_validated_and_applied(self):
        limits = {
            "temperature": (-20, 45),
            "pressure": (650, 1050),
            "humidity": (0, 100),
        }
        detector = AWSIntelligentDetector(physical_limits=limits)
        result = detector.process_realtime_reading(
            {"temperature": 20, "pressure": 700, "humidity": 55}
        )
        self.assertFalse(result[0])
        detector.set_physical_limits({
            "temperature": (-5, 40),
            "pressure": (900, 1050),
            "humidity": (0, 100),
        })
        result = detector.process_realtime_reading(
            {"temperature": 20, "pressure": 700, "humidity": 55}
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Hard Boundary Fault")

    def test_invalid_station_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "low < high"):
            AWSIntelligentDetector(physical_limits={
                "temperature": (50, 40),
                "pressure": (900, 1050),
                "humidity": (0, 100),
            })

    def test_reading_rejects_missing_field_without_changing_state(self):
        detector = AWSIntelligentDetector()
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            detector.process_realtime_reading({"temperature": 20, "pressure": 1012})
        self.assertEqual(detector.total_frames, 0)
        self.assertEqual(detector.fault_count, 0)

    def test_reading_rejects_nan_and_infinity(self):
        for invalid in (np.nan, np.inf, -np.inf):
            detector = AWSIntelligentDetector()
            reading = {"temperature": 20, "pressure": 1012, "humidity": invalid}
            with self.subTest(value=invalid):
                with self.assertRaisesRegex(ValueError, "finite"):
                    detector.process_realtime_reading(reading)
                self.assertEqual(detector.total_frames, 0)

    def test_invalid_timestamp_does_not_change_detector_state(self):
        detector = AWSIntelligentDetector()
        with self.assertRaisesRegex(ValueError, "valid date/time"):
            detector.process_realtime_reading(
                {"temperature": 20, "pressure": 1012, "humidity": 55},
                timestamp="not-a-date",
            )
        self.assertEqual(detector.total_frames, 0)

    def test_out_of_range_reading_is_flagged(self):
        detector = AWSIntelligentDetector()
        result = detector.process_realtime_reading(
            {"temperature": 20, "pressure": 1012, "humidity": 120}
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Hard Boundary Fault")
        self.assertEqual(detector.total_frames, 1)

    def test_dew_point_is_not_above_air_temperature(self):
        for temperature in (-5, 0, 20, 40):
            for humidity in (10, 50, 100):
                dew_point = AWSIntelligentDetector.compute_dew_point(
                    temperature, humidity
                )
                self.assertLessEqual(dew_point, temperature + 1e-9)

    def test_dew_point_rejects_invalid_humidity(self):
        with self.assertRaisesRegex(ValueError, "Humidity"):
            AWSIntelligentDetector.compute_dew_point(20, 0)

    def test_detector_processes_valid_reading_after_training(self):
        detector = AWSIntelligentDetector()
        detector.fit_baseline(baseline_rows())
        detector.reset_history()
        result = detector.process_realtime_reading(
            {"temperature": 20.4, "pressure": 1010.6, "humidity": 56.0}
        )
        self.assertEqual(len(result), 6)
        self.assertIsInstance(result[0], bool)
        self.assertEqual(detector.total_frames, 1)

    def test_frozen_stream_is_detected_after_history_is_populated(self):
        detector = AWSIntelligentDetector()
        detector.fit_baseline(baseline_rows())
        detector.reset_history()
        reading = {"temperature": 20.0, "pressure": 1010.0, "humidity": 55.0}
        for index in range(3):
            detector.process_realtime_reading(reading, timestamp=pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=10 * index))
        result = detector.process_realtime_reading(
            reading, timestamp=pd.Timestamp("2026-01-01 00:30")
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Frozen Sensor / Comm Lock")

    def test_timestamp_change_limit_scales_with_elapsed_time(self):
        detector = AWSIntelligentDetector()
        first = {"temperature": 20, "pressure": 1010, "humidity": 55}
        detector.process_realtime_reading(first, timestamp="2026-01-01T00:00:00Z")
        # 1 °C over 30 minutes is above the 0.5 °C interval limit.
        result = detector.process_realtime_reading(
            {"temperature": 21, "pressure": 1010, "humidity": 55},
            timestamp="2026-01-01T00:30:00Z",
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Time-Normalised Sensor Spike")

    def test_non_monotonic_timestamp_is_flagged(self):
        detector = AWSIntelligentDetector()
        reading = {"temperature": 20, "pressure": 1010, "humidity": 55}
        detector.process_realtime_reading(reading, timestamp="2026-01-01T01:00:00Z")
        result = detector.process_realtime_reading(
            reading, timestamp="2026-01-01T00:59:00Z"
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Invalid Timestamp Sequence")

    def test_missing_timestamps_keep_legacy_observation_check(self):
        detector = AWSIntelligentDetector()
        detector.process_realtime_reading(
            {"temperature": 20, "pressure": 1010, "humidity": 55}
        )
        result = detector.process_realtime_reading(
            {"temperature": 24, "pressure": 1010, "humidity": 55}
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Non-Meteorological Spike")

    def test_gradual_drift_is_detected_from_timestamped_window(self):
        detector = AWSIntelligentDetector()
        start = pd.Timestamp("2026-01-01T00:00:00Z")
        result = None
        for index in range(7):
            reading = {
                "temperature": 20.0 + index * 0.3,
                "pressure": 1010.0,
                "humidity": 55.0,
            }
            result = detector.process_realtime_reading(
                reading, timestamp=start + pd.Timedelta(minutes=10 * index)
            )
        self.assertIsNotNone(result)
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Gradual Sensor Drift")

    def test_drift_is_skipped_when_timestamps_are_missing(self):
        detector = AWSIntelligentDetector()
        for index in range(7):
            result = detector.process_realtime_reading({
                "temperature": 20.0 + index * 0.3,
                "pressure": 1010.0,
                "humidity": 55.0,
            })
        self.assertNotEqual(result[3], "Gradual Sensor Drift")


if __name__ == "__main__":
    unittest.main()
