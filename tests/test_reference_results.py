"""Validate the distributed manuscript reference estimates."""
import json
from importlib.resources import files
import unittest


def read_reference(name):
    resource = files("pd_eeg.analysis").joinpath("data").joinpath(name)
    return json.loads(resource.read_text(encoding="utf-8"))


class ReferenceResultsTests(unittest.TestCase):
    def test_s_w_and_primary_lr(self):
        figures = read_reference("benchmark.json")["figures"]
        s = {(r["cohort"], r["model"], r["metric"]): r["point"]
             for r in figures["s_absolute_intervals"]["records"]}
        w = {(r["cohort"], r["model"], r["metric"]): r["point"]
             for r in figures["w_both"]["records"]}
        self.assertEqual(len(s), 48)
        self.assertEqual(s.keys(), w.keys())
        for cohort, name, expected in [
            ("778", "BE-MSNet", (0.8458, 0.7417, 0.9913, 0.9378)),
            ("490", "BE-MSNet", (0.7248, 0.7000, 0.9265, 0.8488)),
            ("778", "Spectral LR", (0.5000, 0.4896, 0.7437, 0.6561)),
            ("490", "Spectral LR", (0.6416, 0.6200, 0.7727, 0.6872)),
        ]:
            measures = [t[(cohort, name, metric)] for t in (s, w)
                        for metric in ("auc", "balanced_accuracy")]
            self.assertEqual(tuple(round(m, 4) for m in measures), expected)
        pairs = figures["s_paired_differences"]["records"]
        self.assertEqual(len(pairs), 44)
        for r in pairs:
            key = r["cohort"], r["metric"]
            self.assertAlmostEqual(r["point"], s[(key[0], "BE-MSNet", key[1])] -
                                   s[(key[0], r["model"], key[1])], places=12)
        for r in figures["within_recording_vs_subject_independent"]["records"]:
            key = r["cohort"], r["model"], r["metric"]
            self.assertAlmostEqual(r["S"], s[key], places=12)
            self.assertAlmostEqual(r["W"], w[key], places=12)
            self.assertAlmostEqual(r["descriptive_W_minus_S"], w[key] - s[key], places=12)

    def test_frozen_transfer_keeps_direction_and_point_estimates(self):
        panels = read_reference("comparison_figures.json")["figures"]["direct_transfer"]["panels"]
        self.assertEqual({p["direction"] for p in panels}, {"778_to_490", "490_to_778"})
        self.assertTrue(all(len(p["records"]) == 3 for p in panels))
        scores = {(p["direction"], p["metric"], r["model"]): r["point"]
                  for p in panels for r in p["records"]}
        self.assertEqual(scores[("778_to_490", "auc", "BE-MSNet")], .6560)
        self.assertEqual(scores[("490_to_778", "auc", "BE-MSNet")], .6875)
        self.assertEqual(scores[("778_to_490", "auc", "Spectral LR")], .7296)

    def test_matched_ablation_reference(self):
        data = read_reference("ablation.json")
        self.assertEqual(data["seeds"], [11, 22, 33])
        for cohort, auc in (("ds002778", 0.8667), ("ds003490", 0.7376)):
            models = data["cohorts"][cohort]
            full = models["full"]["ensemble"]
            self.assertEqual(round(full["auc"]["point"], 4), auc)
            for model in ("raw_only", "single_scale", "mean_only"):
                row = models[model]
                for metric in ("auc", "balanced_accuracy"):
                    expected = row["ensemble"][metric]["point"] - full[metric]["point"]
                    self.assertAlmostEqual(row["paired_difference"][metric]["point"], expected)

    def test_representation_control(self):
        data = read_reference("representation.json")
        self.assertEqual(data["parameters_per_model"], 67190)
        self.assertEqual(data["input_shape"], [18, 512])
        self.assertEqual(data["seeds"], [11, 22, 33])
        pairs = {r["metric"]: r for r in data["paired_differences"]}
        self.assertAlmostEqual(pairs["auc"]["point"], -.008)
        self.assertAlmostEqual(pairs["balanced_accuracy"]["point"], .02)
        for r in pairs.values():
            self.assertLessEqual(r["ci95"][0], 0)
            self.assertGreaterEqual(r["ci95"][1], 0)

