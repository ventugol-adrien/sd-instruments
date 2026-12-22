import sys
import unittest
from unittest.mock import Mock, patch

from sd_instruments import GPUProfile, gpu_range


@patch.dict(sys.modules, {"torch": Mock()})
class GPUProfileTests(unittest.TestCase):
    @patch("torch.Event")
    def test_nested_ranges_and_decorator(self, event):
        events = [Mock() for _ in range(6)]
        event.side_effect = events
        for start, ms in zip(events[::2], (10, 3, 2)):
            start.elapsed_time.return_value = ms
        reports = []

        @GPUProfile("render", report=reports.append)
        def render():
            for _ in range(2):
                with gpu_range("block"):
                    pass
            return 42

        self.assertEqual(render(), 42)
        self.assertIn("render calls=1 self_ms=5.000 total_ms=10.000", reports[0])
        self.assertIn("block calls=2 self_ms=5.000", reports[0])
        events[1].synchronize.assert_called_once()
        for end in events[3::2]:
            end.synchronize.assert_not_called()

    @patch("torch.Event")
    def test_failure_restores_inactive_ranges(self, event):
        with self.assertRaisesRegex(ValueError, "failed"), GPUProfile("render"):
            raise ValueError("failed")
        event.reset_mock()
        with gpu_range("inactive"):
            event.assert_not_called()
