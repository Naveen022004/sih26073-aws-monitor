import unittest

import numpy as np

from detector import AWSIntelligentDetector


def baseline_rows(count=20):
    return [
        {
            "temperature": 20.0 + (index % 5) * 0.2,
            "pressure": 1010.0 + (index % 4) * 0.3,
            "humidity": 55.0 + (index % 6) * 0.5,
        }
        for index in range(count)
    ]


class DetectorInputValidationTests(unittest.TestCase):
    def test_valid_baseline_trains_detector(self):
        detector = AWSIntelligentDetector()
        detector.fit_baseline(baseline_rows())
        self.assertTrue(detector.is_trained)
        self.assertEqual(len(detector.history), 20)

    def test_baseline_rejects_too_few_rows(self):
        with self.assertRaisesRegex(ValueError, "at least 10"):
            AWSIntelligentDetector().fit_baseline(baseline_rows(9))

    def test_baseline_rejects_non_finite_values(self):
        rows = baseline_rows()
        rows[0]["temperature"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite numeric"):
            AWSIntelligentDetector().fit_baseline(rows)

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

    def test_out_of_range_reading_is_still_flagged(self):
        detector = AWSIntelligentDetector()
        result = detector.process_realtime_reading(
            {"temperature": 20, "pressure": 1012, "humidity": 120}
        )
        self.assertTrue(result[0])
        self.assertEqual(result[3], "Hard Boundary Fault")
        self.assertEqual(detector.total_frames, 1)


if __name__ == "__main__":
    unittest.main()
