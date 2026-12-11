"""Unit tests for scripts/evaluate.py metric, parser, and baseline comparison logic."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import evaluate


class TestEvaluateMetrics(unittest.TestCase):
    def test_parse_labels_csv_handles_food_grams_and_non_food(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "labels.csv"
            csv_path.write_text(
                "image,dishes,grams\n"
                "meal1.jpg,biryani;sambar,250;100\n"
                "meal2.jpg,dosa,\n"
                "empty.jpg,,\n",
                encoding="utf-8",
            )
            samples = evaluate.parse_labels_csv(csv_path)
            self.assertEqual(len(samples), 3)
            self.assertEqual(samples[0].dishes, ["biryani", "sambar"])
            self.assertEqual(samples[0].grams, [250.0, 100.0])
            self.assertFalse(samples[0].is_non_food)
            self.assertIsNone(samples[1].grams)
            self.assertTrue(samples[2].is_non_food)

    def test_parse_labels_csv_rejects_mismatched_grams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "labels.csv"
            csv_path.write_text(
                "image,dishes,grams\na.jpg,biryani;sambar,200\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                evaluate.parse_labels_csv(csv_path)

    def test_compute_metrics_accuracy_recall_fp_calories_latency_confusion(
        self,
    ) -> None:
        records = [
            {
                "sample": evaluate.EvalSample(
                    image="indian_biryani_01.jpg",
                    dishes=["biryani", "sambar"],
                    grams=[200.0, 100.0],
                    subset="indian",
                ),
                "response": {
                    "detections": [
                        {"food": "Biryani", "conf": 85.0},
                        {
                            "food": "Raita",
                            "conf": 40.0,
                            "top_3": [{"food": "Raita"}, {"food": "Sambar"}],
                        },
                    ],
                    "nutrients": {"Calories (kcal)": 500.0},
                },
                "latency_ms": 100.0,
            },
            {
                "sample": evaluate.EvalSample(
                    image="food101_pizza.jpg",
                    dishes=["dosa"],
                    grams=None,
                    subset="food101",
                ),
                "response": {
                    "detections": [{"food": "Idli", "conf": 70.0}],
                    "nutrients": {"Calories (kcal)": 120.0},
                },
                "latency_ms": 200.0,
            },
            {
                "sample": evaluate.EvalSample(
                    image="nonfood_chair.jpg",
                    dishes=[],
                    grams=None,
                    subset="non_food",
                ),
                "response": {
                    "detections": [{"food": "Pizza", "conf": 55.0}],
                    "nutrients": {"Calories (kcal)": 266.0},
                },
                "latency_ms": 300.0,
            },
        ]

        kcal_map = {"biryani": 200.0, "sambar": 55.0}  # GT = 2*200 + 1*55 = 455 kcal
        metrics = evaluate.compute_metrics(
            records, calories_lookup=lambda d: kcal_map.get(d)
        )

        self.assertEqual(metrics["total_images"], 3)
        self.assertEqual(metrics["food_images"], 2)
        self.assertEqual(metrics["non_food_images"], 1)
        self.assertEqual(metrics["top1_accuracy"], 50.0)
        self.assertEqual(metrics["top3_accuracy"], 50.0)
        self.assertEqual(metrics["mean_detection_recall"], 50.0)
        self.assertEqual(metrics["non_food_false_positives"], 1)
        self.assertEqual(metrics["median_latency_ms"], 200.0)
        self.assertEqual(metrics["calories_eval_count"], 1)
        self.assertAlmostEqual(
            metrics["avg_calories_error_pct"],
            abs(500.0 - 455.0) / 455.0 * 100.0,
            places=2,
        )
        self.assertEqual(metrics["per_dish_confusion"]["biryani"]["top1_hits"], 1)
        self.assertEqual(
            metrics["per_dish_confusion"]["dosa"]["top_predicted_as"]["idli"], 1
        )
        self.assertEqual(metrics["subsets"]["indian"]["top1_accuracy"], 100.0)
        self.assertEqual(metrics["subsets"]["food101"]["top1_accuracy"], 0.0)
        self.assertEqual(metrics["subsets"]["non_food"]["non_food_false_positives"], 1)
        self.assertEqual(evaluate.infer_subset("snack_cola_01.jpg", False), "snacks")
        self.assertEqual(evaluate.infer_subset("custom.jpg", True), "non_food")

    def test_compare_with_baseline_threshold(self) -> None:
        baseline = {"top3_accuracy": 80.0, "mean_detection_recall": 75.0}
        ok_cur = {"top3_accuracy": 79.2, "mean_detection_recall": 74.5}
        passed, _ = evaluate.compare_with_baseline(ok_cur, baseline)
        self.assertTrue(passed)

        bad_cur = {"top3_accuracy": 78.5, "mean_detection_recall": 75.0}
        passed_bad, msgs = evaluate.compare_with_baseline(bad_cur, baseline)
        self.assertFalse(passed_bad)
        self.assertTrue(any("REGRESSION" in m for m in msgs))

    def test_run_evaluation_end_to_end_with_mock_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            eval_dir = tmp_path / "eval_data"
            (eval_dir / "images").mkdir(parents=True)
            (eval_dir / "images" / "a.jpg").write_bytes(b"fake")
            (eval_dir / "labels.csv").write_text(
                "image,dishes,grams\na.jpg,pizza,100\n", encoding="utf-8"
            )

            baseline_path = tmp_path / "baseline.json"
            out_path = tmp_path / "run.json"

            def fake_infer(_: Path) -> dict:
                return {
                    "detections": [{"food": "Pizza", "conf": 90.0}],
                    "nutrients": {"Calories (kcal)": 266.0},
                }

            rc_base = evaluate.run_evaluation(
                eval_dir=eval_dir,
                output_path=baseline_path,
                compare=False,
                baseline_path=baseline_path,
                infer_fn=fake_infer,
                calories_lookup=lambda _: 266.0,
            )
            self.assertEqual(rc_base, 0)
            self.assertTrue(baseline_path.exists())

            rc_cmp = evaluate.run_evaluation(
                eval_dir=eval_dir,
                output_path=out_path,
                compare=True,
                baseline_path=baseline_path,
                notes="Only Indian model running",
                infer_fn=fake_infer,
                calories_lookup=lambda _: 266.0,
            )
            self.assertEqual(rc_cmp, 0)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["top1_accuracy"], 100.0)
            self.assertEqual(saved["notes"], "Only Indian model running")


if __name__ == "__main__":
    unittest.main()
