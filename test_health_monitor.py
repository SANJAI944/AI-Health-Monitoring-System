import unittest
from unittest.mock import patch

from health_monitor import chatbot, demo_data, train


class ModelTests(unittest.TestCase):
    def test_split_and_prediction(self):
        model, X, y = train(demo_data())
        self.assertEqual(len(y), 12)
        self.assertEqual(X.shape, (12, 8))
        self.assertTrue(set(model.predict(X)) <= {"A", "B", "C"})

    def test_invalid_features(self):
        with self.assertRaises(ValueError):
            train(demo_data().assign(Age="unknown"))

    def test_missing_label(self):
        with self.assertRaises(ValueError):
            train(demo_data().assign(DemoGroup=None))

    def test_invalid_input_then_retry(self):
        model, _, _ = train(demo_data())
        with patch("builtins.input", side_effect=["bad", "nan"] + ["1"] * 8), patch("builtins.print") as out:
            chatbot(model)
            self.assertIn("Model class:", out.call_args.args[0])

    def test_quit(self):
        model, _, _ = train(demo_data())
        with patch("builtins.input", return_value="q"), patch("builtins.print") as out:
            chatbot(model)
            self.assertEqual(out.call_count, 1)
