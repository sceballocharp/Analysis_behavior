"""Check condition-based training windows without reopening session files."""
import unittest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from group_fork_training import training_fork_windows, plot_training_fork_distributions, plot_group_fork_averages


def batch(n=400):
    return dict(animal_name="M1", performance_by_file={"s1": {}, "s2": {}},
                trial_performance_by_file={session: dict(
                    trial_type=np.tile([1, 2], n // 2), correct=np.ones(n),
                    fork_duration_ms=np.arange(offset, offset + n, dtype=float))
                    for session, offset in (("s1", 0), ("s2", n))})


class TrainingForkTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_first_last_150_each_condition_across_sessions(self):
        result = training_fork_windows(batch())
        np.testing.assert_array_equal(result["Go"]["windows"]["Beginning"]["values"], np.arange(0, 300, 2))
        np.testing.assert_array_equal(result["Go"]["windows"]["End"]["values"], np.arange(500, 800, 2))
        np.testing.assert_array_equal(result["NoGo"]["windows"]["Beginning"]["values"], np.arange(1, 301, 2))
        self.assertEqual(result["Go"]["overlap_trials"], 0)

    def test_missing_values_do_not_shift_selected_windows_and_zero_is_kept(self):
        payload = batch()
        payload["trial_performance_by_file"]["s1"]["fork_duration_ms"][2] = np.nan
        result = training_fork_windows(payload)["Go"]["windows"]["Beginning"]
        self.assertEqual(result["n_selected"], 150)
        self.assertEqual(result["n_excluded"], 1)
        self.assertEqual(len(result["values"]), 149)
        self.assertIn(0, result["values"])
        self.assertNotIn(300, result["values"])

    def test_short_histories_and_overlap(self):
        result = training_fork_windows(batch(100))["Go"]
        self.assertEqual(result["n_total"], 100)
        self.assertEqual(result["overlap_trials"], 100)
        self.assertEqual(result["windows"]["End"]["n_selected"], 100)

    def test_missing_legacy_data_is_not_silently_skipped(self):
        payload = batch()
        del payload["trial_performance_by_file"]["s1"]["fork_duration_ms"]
        with self.assertRaisesRegex(ValueError, "Update selected PKLs"):
            training_fork_windows(payload)

    def test_one_figure_per_animal_two_condition_panels(self):
        other = batch()
        other["animal_name"] = "M2"
        figures, results, warnings = plot_training_fork_distributions(
            {"a": batch(), "b": other}, {"a": "C", "b": "C"})
        self.assertEqual(len(figures), 2)
        self.assertFalse(warnings)
        self.assertEqual(set(results["C"]), {"M1", "M2"})
        self.assertEqual([ax.get_title() for ax in figures[0].axes], ["Go", "NoGo"])
        figures[0].canvas.draw()

    def test_group_averages_weight_animals_equally(self):
        a, b = training_fork_windows(batch()), training_fork_windows(batch())
        for condition in ("Go", "NoGo"):
            for period in ("Beginning", "End"):
                a[condition]["windows"][period]["values"] = np.zeros(150)
                b[condition]["windows"][period]["values"] = np.array([100.])
        b["NoGo"]["windows"]["End"]["values"] = np.array([])
        figure, summary = plot_group_fork_averages({"Control": {"A": a, "B": b}})
        stat = summary["Control"]["Go"]["Beginning"]
        self.assertEqual(stat["n"], 2)
        self.assertEqual(stat["mean"], 50)
        self.assertAlmostEqual(stat["sem"], 50)
        single = summary["Control"]["NoGo"]["End"]
        self.assertEqual(single["n"], 1)
        self.assertTrue(np.isnan(single["sem"]))
        self.assertEqual(single["excluded"], ["B"])
        figure.canvas.draw()


if __name__ == "__main__":
    unittest.main()
