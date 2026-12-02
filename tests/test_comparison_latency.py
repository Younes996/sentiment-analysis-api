import unittest

from src.comparison.latency import summarize_latencies

class TestComparisonMetrics(unittest.TestCase):

    def test_summarize_latencies(self) -> None:
        latencies = list(range(20, 0, -1))
        result = summarize_latencies(latencies)
        expected = {
            "median_ms": 10.5,
            "p95_ms": 19.0,
        }
        self.assertEqual(result, expected)

    def test_summarize_latencies_with_empty_list(self) -> None:
        with self.assertRaises(ValueError):
            summarize_latencies([])
