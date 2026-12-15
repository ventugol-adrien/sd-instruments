import unittest
from unittest.mock import patch

from sd_instruments import TimingContext, timed


class TimingTests(unittest.TestCase):
    def test_context_records_seconds_and_logs(self):
        with (
            patch("sd_instruments.timing.perf_counter", side_effect=[10.0, 10.25]),
            self.assertLogs("sd_instruments.timing", level="INFO") as captured,
        ):
            with TimingContext("embed") as timer:
                self.assertIsNone(timer.elapsed)

        self.assertAlmostEqual(timer.elapsed, 0.25)
        self.assertIn("embed finished in 0.250s", captured.output[0])

    def test_decorator_preserves_metadata_result_and_timing(self):
        @timed(label="generate")
        def render(value: int) -> int:
            return value + 1

        with (
            patch("sd_instruments.timing.perf_counter", side_effect=[2.0, 2.5]),
            self.assertLogs("sd_instruments.timing", level="INFO") as captured,
        ):
            result = render(4)

        self.assertEqual(result, 5)
        self.assertEqual(render.__name__, "render")
        self.assertIn("generate finished in 0.500s", captured.output[0])

    def test_decorator_logs_failure_without_suppressing_it(self):
        @timed
        def fail() -> None:
            raise ValueError("inference failed")

        with self.assertLogs("sd_instruments.timing", level="INFO") as captured:
            with self.assertRaisesRegex(ValueError, "inference failed"):
                fail()

        self.assertIn("fail failed in ", captured.output[0])


if __name__ == "__main__":
    unittest.main()
