"""Validate the public evidence interface without running a training workflow."""
from pathlib import Path
import tempfile
import unittest
import numpy as np

from trace_hsi import TraceModel, assemble_evidence, load_evidence


class InputTests(unittest.TestCase):
    def test_rejects_missing_or_mismatched_arrays(self):
        data = load_evidence()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'evidence.npz'
            bad = dict(data)
            del bad['whole_material']
            np.savez(path, **bad)
            with self.assertRaisesRegex(ValueError, 'whole_material'):
                load_evidence(path)
            bad = dict(data)
            bad['whole_material'] = bad['whole_material'][:-1]
            np.savez(path, **bad)
            with self.assertRaises(ValueError):
                load_evidence(path)

    def test_rejects_invalid_gates_and_nonfinite_evidence(self):
        model = TraceModel()
        data = load_evidence()
        x = assemble_evidence(data['whole_spectral'], data['whole_material'], data['whole_spatial'])
        for bad in [np.full(len(x), .5), np.full(len(x), np.nan), np.zeros((len(x), 1))]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                model.whole(x, bad)
        x[0, 0] = np.inf
        with self.assertRaises(ValueError):
            model.whole(x, data['whole_context_gate'])


if __name__ == '__main__':
    unittest.main()
