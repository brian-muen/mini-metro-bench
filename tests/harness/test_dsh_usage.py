"""dsh's session log gives the token usage the headless stdout does not (``read_session_usage``)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from harness.providers.dsh_usage import cost_usd, read_session_usage

MESSAGES = [
    {"type": "session", "version": 4, "id": "session-x"},
    {
        "type": "assistant/message",
        "seq": 1,
        "data": {
            "usage": {
                "inputTokens": 511,
                "outputTokens": 49,
                "totalTokens": 5808,
                "cacheReadTokens": 5248,
            }
        },
    },
    {"type": "tool-result", "seq": 2, "data": {}},
    {
        "type": "assistant/message",
        "seq": 3,
        "data": {
            "usage": {
                "inputTokens": 58,
                "outputTokens": 7,
                "totalTokens": 5825,
                "cacheReadTokens": 5760,
            }
        },
    },
]


class DshPriceTest(unittest.TestCase):
    def test_invalid_or_incomplete_rates_are_not_used_as_prices(self):
        stats = {"input_tokens": 10, "cached_input_tokens": 20, "output_tokens": 5}
        for rates in (
            {},
            {"input": -1, "cached": 0, "output": 0},
            {"input": 1, "cached": float("nan"), "output": 1},
            {"input": 1, "cached": 0, "output": float("inf")},
        ):
            with self.subTest(rates=rates), self.assertRaisesRegex(ValueError, "rates"):
                cost_usd(stats, rates)


@unittest.skipIf(shutil.which("zstd") is None, "zstd is not installed")
class DshUsageTest(unittest.TestCase):
    def test_usage_is_summed_over_the_model_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "dsh-home"
            session = home / "sessions" / "project" / "session-x"
            session.mkdir(parents=True)
            text = "\n".join(json.dumps(m) for m in MESSAGES) + "\n"
            raw = session / "session.v4.jsonl"
            raw.write_text(text)
            subprocess.run(
                [
                    "zstd",
                    "-q",
                    "-f",
                    str(raw),
                    "-o",
                    str(session / "session.v4.jsonl.zstd"),
                ],
                check=True,
            )
            raw.unlink()
            stats = read_session_usage(home)
        self.assertEqual(stats["model_calls"], 2)
        self.assertEqual(stats["input_tokens"], 511 + 58)
        self.assertEqual(stats["cached_input_tokens"], 5248 + 5760)
        self.assertEqual(stats["output_tokens"], 49 + 7)
        self.assertNotIn("cost_usd", stats)

    def test_only_explicit_rates_enable_cost_estimation(self):
        prices = {"input": 2.0, "cached": 1.0, "output": 4.0}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            session = home / "sessions" / "test"
            session.mkdir(parents=True)
            raw = session / "session.v4.jsonl"
            raw.write_text("\n".join(map(json.dumps, MESSAGES)))
            subprocess.run(
                ["zstd", "-q", str(raw), "-o", str(raw) + ".zstd"], check=True
            )
            stats = read_session_usage(home, price_per_million=prices)
        self.assertAlmostEqual(cost_usd(stats, prices), 0.01237)
        self.assertEqual(stats["cost_usd"], 0.0124)

    def test_no_session_means_no_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            stats = read_session_usage(Path(directory) / "dsh-home")
        self.assertEqual(stats["model_calls"], 0)
        self.assertNotIn("cost_usd", stats)


if __name__ == "__main__":
    unittest.main()
