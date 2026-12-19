"""Regression checks for model files containing both comparison methods."""
import importlib.util
import json
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "paired_statistics", Path(__file__).resolve().parents[1] / "scripts" / "paired_statistics.py")
statistics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statistics)


class ScoreLoadingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "scores.jsonl"
        self.rows = [
            {"method": method, "protocol": "full87", "model": "test-model",
             "task_name": "task-a", "attempt_id": attempt, "reward": reward,
             "allowed_reward_values": "0; 0.5; 1"}
            for method, rewards in [("SE-GoS", [0.5, 1]), ("SkillDAG", [0, 0.5])]
            for attempt, reward in enumerate(rewards, start=1)
        ]

    def load(self, method="SE-GoS"):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        return statistics.load_scores(self.path, 1, model="test-model",
                                      method=method, protocol="full87")

    def test_methods_with_shared_attempt_ids_are_paired_separately(self):
        self.assertEqual(self.load(), ({"task-a": Decimal("0.75")}, ["test-model"]))
        self.assertEqual(self.load("SkillDAG"), ({"task-a": Decimal("0.25")}, ["test-model"]))

    def test_duplicate_within_method_is_rejected(self):
        self.rows.append(dict(self.rows[0]))
        with self.assertRaisesRegex(AssertionError, "Duplicate attempt"):
            self.load()

    def test_wrong_model_or_protocol_is_rejected_even_in_other_method(self):
        for field in ("model", "protocol"):
            with self.subTest(field=field):
                original = self.rows[-1][field]
                self.rows[-1][field] = "unexpected"
                with self.assertRaisesRegex(AssertionError, "Unexpected"):
                    self.load()
                self.rows[-1][field] = original

    def test_missing_method_is_rejected(self):
        self.rows = self.rows[2:]
        with self.assertRaises(AssertionError):
            self.load()

    def test_attempts_must_be_one_and_two(self):
        for value in (3, True, 1.0):
            with self.subTest(value=value):
                self.rows[0]["attempt_id"] = value
                with self.assertRaisesRegex(AssertionError, "Invalid attempt"):
                    self.load()

    def test_reward_precision_is_validated(self):
        self.rows[0]["reward"] = 0.499999
        with self.assertRaisesRegex(AssertionError, "Undeclared score"):
            self.load()


if __name__ == "__main__":
    unittest.main()
