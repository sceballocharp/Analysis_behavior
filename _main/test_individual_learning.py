"""Scientific binning, threshold inversion and plotting regression checks."""
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logit
from individual_learning import (calculate_binned_performance, learning_sigmoid,
                                 fit_learning_curve, assigned_animal_batches,
                                 plot_individual_learning)
from individual_learning import plot_trials_to_criterion


def batch(sessions):
    return dict(animal_name="M1", performance_by_file={s: {} for s in sessions},
                trial_performance_by_file=sessions)


class IndividualLearningTests(unittest.TestCase):
    def test_trial_cut_before_binning_keeps_original_positions(self):
        payload = batch({"s1": dict(trial_type=[1, 2] * 500, correct=[1] * 1000),
                         "s2": dict(trial_type=[1, 2] * 1000, correct=[1] * 2000)})
        table = calculate_binned_performance(payload, trial_cut={"start_trial": 1, "end_trial": 2050, "reason": "low end"})
        self.assertEqual(table.trial_end.max(), 2050)
        self.assertEqual(len(table), 82)
        self.assertEqual(table.attrs["n_retained_trials"], 2050)
        table = calculate_binned_performance(payload, trial_cut={"start_trial": 12, "end_trial": 67})
        self.assertEqual(table.trial_start.tolist(), [12, 37])
        self.assertEqual(table.trial_end.tolist(), [36, 61])
        self.assertEqual(table.attrs["n_discarded_trials"], 6)
        self.assertEqual(len(payload["trial_performance_by_file"]["s2"]["correct"]), 2000)

    def tearDown(self):
        plt.close("all")

    def test_weighting_session_restart_and_tail_positions(self):
        data = dict(trial_type=[1] * 20 + [2] * 5 + [1] * 4,
                    correct=[1] * 20 + [0] * 5 + [1] * 4)
        table = calculate_binned_performance(batch({"second": data, "first": data}))
        np.testing.assert_allclose(table.overall_pct, [80, 80])
        np.testing.assert_allclose(table.balanced_pct, [50, 50])
        self.assertEqual(table.trial_start.tolist(), [1, 30])
        self.assertEqual(table.trial_end.tolist(), [25, 54])
        self.assertEqual(table.session.tolist(), ["second", "first"])
        self.assertEqual(table.attrs["n_discarded_trials"], 8)
        self.assertEqual(table.attrs["n_trials"], 58)

    def test_missing_condition_unscored_empty_and_missing_session(self):
        payload = batch({"go": dict(trial_type=[1] * 25, correct=[1] * 24 + [np.nan]),
                         "unscored": dict(trial_type=[2] * 25, correct=[np.nan] * 25)})
        payload["performance_by_file"]["missing"] = {}
        table = calculate_binned_performance(payload)
        self.assertEqual(table.overall_pct.iloc[0], 100)
        self.assertTrue(table.balanced_pct.isna().all())
        self.assertTrue(np.isnan(table.overall_pct.iloc[1]))
        self.assertEqual(table.n_scored.tolist(), [24, 0])
        self.assertEqual(table.attrs["missing_sessions"], ["missing"])
        self.assertEqual(len(calculate_binned_performance(batch({})).columns), 11)

    def test_known_sigmoid_crossings(self):
        x = np.linspace(10, 1000, 80)
        params = (.4, .9, 450, 110)
        fit = fit_learning_curve(x, learning_sigmoid(x, *params))
        for threshold in (70, 75, 80):
            expected = 450 + 110 * logit((threshold / 100 - .4) / .54)
            self.assertAlmostEqual(fit["crossings"][threshold], expected, places=2)

    def test_no_extrapolated_or_constant_crossings(self):
        x = np.linspace(0, 100, 30)
        fit = fit_learning_curve(x, learning_sigmoid(x, .3, .5, 50, 20))
        self.assertTrue(all(value is None for value in fit["crossings"].values()))
        self.assertIsNone(fit_learning_curve(x, np.full(30, 90))["parameters"])
        self.assertIsNone(fit_learning_curve(x[:3], x[:3])["parameters"])

    def test_duplicate_sessions_and_conflicts(self):
        payload = batch({"session": dict(trial_type=[1, 2], correct=[1, 0])})
        exports = {"a": payload, "b": payload}
        merged = assigned_animal_batches(exports, {"a": "Control", "b": "Control"})
        self.assertEqual(len(merged["Control"]["M1"]["performance_by_file"]), 1)
        with self.assertRaises(ValueError):
            assigned_animal_batches(exports, {"a": "Control", "b": "Treated"})
        other = batch({"session": dict(trial_type=[2, 1], correct=[1, 0])})
        with self.assertRaises(ValueError):
            assigned_animal_batches({"a": payload, "b": other}, {"a": "C", "b": "C"})

    def test_two_columns_and_empty_data(self):
        payload = batch({"short": dict(trial_type=[1], correct=[1])})
        figures, results = plot_individual_learning({"a": payload}, {"a": "C"})
        self.assertEqual([a.get_title() for a in figures[0].axes], ["Overall", "Balanced"])
        self.assertEqual(set(results["C"]["M1"]["methods"]), {"overall", "balanced"})
        figures[0].canvas.draw()

    def test_criterion_selection_statistics_and_exclusions(self):
        def record(overall, balanced):
            return {"methods": {method: dict(parameters=(.4, .9, 450, 110),
                    status="Fit available", crossings=dict(zip((70, 75, 80), values)))
                    for method, values in (("overall", overall), ("balanced", balanced))}}
        results = {"Control": {"A": record([100, 200, 300], [400, 500, 600]),
                               "B": record([200, 400, None], [600, 700, None])},
                   "Treated": {"C": record([None] * 3, [None] * 3)}}
        figure, summary = plot_trials_to_criterion(results, "balanced", 75)
        self.assertEqual(summary["Control"]["individual_trials"], {"A": 500, "B": 700})
        self.assertEqual(summary["Control"]["mean"], 600)
        self.assertAlmostEqual(summary["Control"]["sem"], 100)
        self.assertEqual(summary["Treated"]["n"], 0)
        self.assertTrue(np.isnan(summary["Treated"]["mean"]))
        self.assertIn("C", summary["Treated"]["excluded"])
        figure.canvas.draw()
        _, summary = plot_trials_to_criterion(results, "overall", 80)
        self.assertEqual(summary["Control"]["mean"], 300)
        self.assertTrue(np.isnan(summary["Control"]["sem"]))


if __name__ == "__main__":
    unittest.main()
