"""Shared raw-folder engine: real aggregation, discovery and CLI export boundary."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import behavior_functions as behavior


class FolderBatchAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.root = Path(self.tmp.name)
        self.sessions = []
        for branch in ("a", "b"):
            folder = self.root / "M902" / branch / "20260101" / "session"
            folder.mkdir(parents=True)
            for name in ("parameters.dat", "TrialType.bin", "TTLtrigsounds.bin", "Trial_log.csv"):
                (folder / name).touch()
            self.sessions.append(folder)
        signal = np.zeros(5000)
        for start in (1150, 1250, 1350, 1450, 1550):
            signal[start:start + 10] = 3
        markers = np.zeros(50)
        markers[[0, 10, 30]] = 99
        self.session = dict(parameters={"ResponseWindow_s": 1}, dataIR=dict(full=signal, mean=signal.mean()),
                            trialID=dict(full=markers), nTotalTrials=3,
                            ResultsTable=pd.DataFrame(dict(SoundId=[1, 2, 1])))

    def tearDown(self):
        self.tmp.cleanup()

    def run_batch(self, **kwargs):
        with patch.object(behavior, "load_session_data_fromFolder", return_value=self.session), \
             patch.object(behavior, "extract_performance", return_value={"n_trials": np.int64(3)}):
            return behavior.run_folder_batch_analysis(self.root, "M902", hit_source="Licks", verbose=False, **kwargs)

    def test_discovery_aggregation_and_duplicate_names(self):
        result = self.run_batch()
        self.assertEqual(result["n_sessions"], 2)
        self.assertEqual(set(result["performance_by_session"]), {"20260101_session", "20260101_session_2"})
        self.assertEqual(result["hit_by_sound"][2]["n_trials"], 2)
        self.assertEqual(result["hit_by_sound"][2]["n_FAs"], 2)
        self.assertEqual(result["hit_by_sound"][2]["FAs_pct"], 100)
        self.assertEqual(len(result["trials_by_sound_id"][1]), 4)
        self.assertFalse(list(self.root.rglob("*.json")))
        self.assertFalse(list(self.root.rglob("*.pkl")))

    def test_continue_on_error_and_fail_fast(self):
        for fail_fast in (False, True):
            with patch.object(behavior, "load_session_data_fromFolder", side_effect=[self.session, ValueError("bad recording")]), \
                 patch.object(behavior, "extract_performance", return_value={}):
                if fail_fast:
                    with self.assertRaisesRegex(ValueError, "bad recording"):
                        behavior.run_folder_batch_analysis(self.root, "M902", "Licks", continue_on_error=False, verbose=False)
                else:
                    result = behavior.run_folder_batch_analysis(self.root, "M902", "Licks", verbose=False)
                    self.assertEqual(result["performance_by_session"][str(self.sessions[1])]["error"], "bad recording")
                    self.assertEqual(result["hit_by_sound"][2]["n_trials"], 1)

    def test_cli_wrapper_keeps_json_export(self):
        source = Path(__file__).with_name("behavior_gui_v10.py")
        names = {"run_nogui_folder_batch", "_to_builtin", "_to_json_key", "_safe_name"}
        methods = [node for node in ast.parse(source.read_text(encoding="utf-8")).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
        payload = self.run_batch()
        namespace = dict(Path=Path, json=json, run_folder_batch_analysis=lambda **kwargs: payload)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
        outdir = self.root / "exports"
        result = namespace["run_nogui_folder_batch"](self.root, "M902", outdir, "Licks")
        saved = json.loads((outdir / "M902_folder_batch_performance.json").read_text())
        self.assertEqual(saved["hit_by_sound"]["2"]["FAs_pct"], 100)
        self.assertEqual(result["performance_by_session"]["20260101_session"]["data"]["n_trials"], 3)

    def test_invalid_roots_and_no_matches(self):
        with self.assertRaises(FileNotFoundError):
            behavior.run_folder_batch_analysis(self.root / "missing", "M902")
        with self.assertRaises(FileNotFoundError):
            behavior.run_folder_batch_analysis(self.root, "M999")


if __name__ == "__main__":
    unittest.main()
