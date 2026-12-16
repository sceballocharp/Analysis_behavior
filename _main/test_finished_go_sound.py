"""Finished workflow: folder selection, aggregation and requested figure exports."""
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from finished_go_sound import load_finished_go_dataset, plot_finished_go_dataset, plot_finished_go_comparison, rebuild_fm_pkls, rebuild_hf_pkls


class FinishedGoSoundTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.tmp.name)
        self.server = self.root / "server"
        self.local = self.root / "local"
        self.server.mkdir()
        self.local.mkdir()
        self.dataset = dict(key="sounds", server_folder=str(self.server),
                            local_folder=str(self.local), output_prefix="mean_GO_SOUNDS_across_mice")

    def tearDown(self):
        plt.close("all")
        self.tmp.cleanup()

    def write_batch(self, folder, name, delta=0):
        y = 10 + 80 / (1 + np.exp(-(np.arange(7) - 3))) + delta
        data = dict(animal_name=name, hit_by_sound={i + 1: dict(FAs_pct=float(value), n_trials=20)
                                                   for i, value in enumerate(y)})
        with (folder / f"{name}.pkl").open("wb") as stream:
            pickle.dump(data, stream)

    def test_server_preferred_and_local_fallback(self):
        self.write_batch(self.local, "Local")
        folder, data = load_finished_go_dataset(self.dataset)
        self.assertEqual(folder, self.local)
        self.assertEqual(data["mouse_names"], ["Local"])
        self.write_batch(self.server, "Server")
        folder, data = load_finished_go_dataset(self.dataset)
        self.assertEqual(folder, self.server)
        self.assertEqual(data["mouse_names"], ["Server"])

    def test_both_datasets_create_requested_png_and_pdf(self):
        self.write_batch(self.server, "A")
        self.write_batch(self.server, "B", delta=2)
        folder, data = load_finished_go_dataset(self.dataset)
        self.assertEqual(data["go_matrix"].shape, (2, 7))
        for prefix in ("mean_GO_SOUNDS_across_mice", "mean_GO_SOUNDS_HF_across_mice"):
            result = plot_finished_go_dataset(data, folder, prefix)
            self.assertEqual(len(result["figures"]), 2)
            self.assertFalse(result["warnings"])
            self.assertIsNotNone(result["fit_result"])
            self.assertTrue((folder / f"{prefix}.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((folder / f"{prefix}_withsigmoid.pdf").read_bytes().startswith(b"%PDF"))

    def test_missing_folders_reported(self):
        with self.assertRaises(FileNotFoundError):
            load_finished_go_dataset(self.dataset)

    def test_rebuild_uses_requested_animals_ir_and_file_names(self):
        config = dict(nwb_root=str(self.server), output_folder=str(self.local),
                      animals=["2911", "2912", "2913", "2914"])
        def analyze(**kwargs):
            self.assertEqual(kwargs["hit_source"], "IR")
            self.assertEqual(kwargs["nwb_root"], self.server / f"M{kwargs['animal_name']}")
            return dict(animal_name=kwargs["animal_name"], hit_by_sound={1: dict(FAs_pct=50)})
        with patch("finished_go_sound.run_nwb_batch_analysis", side_effect=analyze) as run:
            saved, errors = rebuild_fm_pkls(config)
        self.assertEqual(run.call_count, 4)
        self.assertFalse(errors)
        self.assertEqual(len(saved), 4)
        for animal in config["animals"]:
            with (self.local / f"animal_{animal}_batch_dict.pkl").open("rb") as stream:
                self.assertEqual(pickle.load(stream)["animal_name"], animal)

    def test_failed_rebuild_preserves_existing_pkl(self):
        target = self.local / "animal_2911_batch_dict.pkl"
        original = pickle.dumps(dict(previous="results"))
        target.write_bytes(original)
        config = dict(nwb_root=str(self.server), output_folder=str(self.local), animals=["2911"])
        with patch("finished_go_sound.run_nwb_batch_analysis", side_effect=ValueError("Bad source")):
            saved, errors = rebuild_fm_pkls(config)
        self.assertFalse(saved)
        self.assertEqual(len(errors), 1)
        self.assertEqual(target.read_bytes(), original)

    def test_hf_rebuild_uses_licks_and_protocol_subfolder(self):
        config = dict(folder_root=str(self.server), protocol_folder="Eya_HfGoNoGo_withCatchss",
                      output_folder=str(self.local), animals=["M902", "M903", "M904", "M905"])
        calls = []
        def runner(**kwargs):
            calls.append(kwargs)
            self.assertEqual(kwargs["hit_source"], "Licks")
            self.assertFalse(kwargs["continue_on_error"])
            self.assertEqual(kwargs["folder_root"], self.server / kwargs["animal_name"] / config["protocol_folder"])
            return dict(animal_name=kwargs["animal_name"], performance_by_session={"s1": {}},
                        hit_by_sound={1: dict(FAs_pct=50)})
        saved, errors = rebuild_hf_pkls(config, runner)
        self.assertFalse(errors)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(saved), 4)
        for animal in config["animals"]:
            with (self.local / f"animal_{animal}_batch_dict.pkl").open("rb") as stream:
                self.assertEqual(pickle.load(stream)["animal_name"], animal)

    def test_partial_hf_failure_preserves_existing_pkl_and_continues(self):
        target = self.local / "animal_M902_batch_dict.pkl"
        original = pickle.dumps(dict(previous="results"))
        target.write_bytes(original)
        config = dict(folder_root=str(self.server), protocol_folder="Eya_HfGoNoGo_withCatchss",
                      output_folder=str(self.local), animals=["M902", "M903"])
        def runner(**kwargs):
            return dict(hit_by_sound={1: dict(FAs_pct=50)}, performance_by_session=(
                {"bad_session": {"error": "broken recording"}} if kwargs["animal_name"] == "M902" else {"good": {}}))
        saved, errors = rebuild_hf_pkls(config, runner)
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(saved), 1)
        self.assertEqual(target.read_bytes(), original)
        self.assertTrue((self.local / "animal_M903_batch_dict.pkl").exists())

    def test_comparison_reuses_both_curves_and_fits(self):
        def record(offset):
            return dict(source_folder="example", group_go=dict(sound_in_khz=[4, 8, 12],
                mean_go_pct=np.array([20, 50, 80]) + offset, sem_go_pct=[2, 3, 2], mouse_names=["M1", "M2"]),
                fit_result=dict(fit_x=[4, 8, 12], fit_y=np.array([22, 49, 79]) + offset,
                                params=dict(x_mid=8), r_squared=.99))
        results = dict(sounds=record(0), sounds_hf=record(5))
        figure, data = plot_finished_go_comparison(results)
        self.assertEqual(set(data), {"FM_PTsCatch", "HF_PTsCatch"})
        np.testing.assert_array_equal(data["HF_PTsCatch"]["mean_go_pct"], [25, 55, 85])
        self.assertIs(data["FM_PTsCatch"]["fit_result"], results["sounds"]["fit_result"])
        figure.canvas.draw()
        with self.assertRaisesRegex(ValueError, "HF_PTsCatch"):
            plot_finished_go_comparison({"sounds": results["sounds"]})


if __name__ == "__main__":
    unittest.main()
