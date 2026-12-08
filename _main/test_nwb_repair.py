"""Regression checks against the two investigated legacy layouts."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pynwb
import ndx_sound  # register before reading extension fixtures

from nwb_repair import repair_nwb

DATA = Path(__file__).parent / '_data'
DMTS = DATA / 'Sebastian_M1241_100116_DMTS_full_notRandom_Data.nwb'
SOUND = DATA / '1260_2026-12-03_Ascending70dBFinal2.nwb'


class RepairTests(unittest.TestCase):
    def test_roundtrip_both_layouts(self):
        for source, rows, params in [(DMTS, 46, 129), (SOUND, 212, 63)]:
            with self.subTest(source=source.name), tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
                before = hashlib.sha256(source.read_bytes()).digest()
                output = Path(folder) / 'corrected.nwb'
                repair_nwb(source, output, allow_trial_mapping=True)
                self.assertEqual(before, hashlib.sha256(source.read_bytes()).digest())
                self.assertEqual(pynwb.validate(path=str(output)), [])
                fresh = subprocess.run([sys.executable, '-c',
                    'from pynwb import NWBHDF5IO; import sys; '
                    'io=NWBHDF5IO(sys.argv[1], "r"); n=io.read(); '
                    'assert n.trials is not None; '
                    '[v.data[:] for objects in (n.acquisition, n.stimulus, n.stimulus_template) '
                    'for v in objects.values() if hasattr(v, "data")]; io.close()', str(output)],
                    capture_output=True, text=True, timeout=90)
                self.assertEqual(fresh.returncode, 0, fresh.stderr)
                with pynwb.NWBHDF5IO(str(output), 'r') as reader:
                    nwb = reader.read()
                    self.assertEqual(len(nwb.trials.to_dataframe()), rows)
                    self.assertEqual(len(nwb.acquisition['Parameters'].to_dataframe()), params)
                    self.assertTrue(any(name.startswith('pybehavior_repair_') for name in nwb.scratch))
                    if source == SOUND:
                        self.assertEqual(len(nwb.stimulus_template), 21)
                        for template in nwb.stimulus_template.values():
                            self.assertEqual(template.data[:].shape, (1,))

    def test_inference_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            output = Path(folder)/'corrected.nwb'
            with self.assertRaisesRegex(ValueError, 'boundaries'):
                repair_nwb(DMTS, output)
            self.assertFalse(output.exists())

    def test_refuses_overwrite(self):
        with self.assertRaisesRegex(ValueError, 'original'):
            repair_nwb(SOUND, SOUND)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            output = Path(folder)/'corrected.nwb'
            output.write_bytes(b'keep me')
            with self.assertRaisesRegex(ValueError, 'already exists'):
                repair_nwb(SOUND, output)
            self.assertEqual(output.read_bytes(), b'keep me')

    def test_refuses_invalid_trial_timing(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            source, output = Path(folder)/'bad.nwb', Path(folder)/'out.nwb'
            shutil.copy2(DMTS, source)
            with h5py.File(source, 'a') as handle:
                handle['intervals/trials/trial_end_s'][0] = np.nan
            with self.assertRaisesRegex(ValueError, 'Invalid trial boundaries'):
                repair_nwb(source, output, allow_trial_mapping=True)
            self.assertFalse(output.exists())

    def test_refuses_unknown_payload_loss(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            source, output = Path(folder)/'custom.nwb', Path(folder)/'out.nwb'
            shutil.copy2(SOUND, source)
            with h5py.File(source, 'a') as handle:
                handle.create_dataset('acquisition/UnknownLegacy/payload', data=[42])
            with self.assertRaisesRegex(ValueError, 'lose.*UnknownLegacy'):
                repair_nwb(source, output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
