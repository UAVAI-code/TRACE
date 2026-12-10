"""Portable NumPy evaluation of the frozen TRACE distribution network.

The model combines occurrence states and positive error histograms. Its
parameters are frozen; inputs are precomputed, standardized evidence vectors.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import expit, softmax

from .readout import calibrate_table, compatible_total, map_probability
from .regional import aggregate_regional_tables

SPECTRAL = [0, 3, 4]
MATERIAL = [1, 5, 18, 19, 20]
SPATIAL = [2] + list(range(6, 18)) + list(range(21, 46))


def assemble_evidence(spectral, material, spatial):
    """Combine three reference-standardized vectors in the frozen model order.

    Leading dimensions must agree. The returned last dimension is 46.
    These are processed evidence vectors, not raw image channels.
    """
    arrays = [np.asarray(value, dtype=np.float32) for value in (spectral, material, spatial)]
    if any(value.ndim < 1 for value in arrays):
        raise ValueError('Evidence must have at least one vector dimension.')
    shape = arrays[0].shape[:-1]
    for value, indices in zip(arrays, (SPECTRAL, MATERIAL, SPATIAL)):
        if value.shape != shape + (len(indices),) or not np.isfinite(value).all():
            raise ValueError('Expected finite spectral/material/spatial vectors with matching leading dimensions.')
    x = np.empty(shape + (46,), dtype=np.float32)
    for value, indices in zip(arrays, (SPECTRAL, MATERIAL, SPATIAL)):
        x[..., indices] = value
    return x


class TraceModel:
    """DC1 example fold with three whole-input and three regional members."""

    def __init__(self, weights_dir=None):
        directory = Path(weights_dir) if weights_dir is not None else Path(__file__).resolve().parent / 'assets' / 'weights'
        with np.load(directory / 'trace_dc1.npz', allow_pickle=False) as z:
            self.weights = {key: z[key].copy() for key in z.files}
        self.calibration = json.loads((directory / 'calibration.json').read_text(encoding='utf-8'))
        self.tolerances = np.array(self.calibration['tolerances'])
        self.cap = self.calibration['component_error_cap']
        if not np.array_equal(self.tolerances, [.01, .02, .05]):
            raise ValueError('This model bundle requires the tolerance grid (0.01, 0.02, 0.05).')

    def member(self, x, context_gate, scope='whole', member=0):
        """Return one member's raw component table and three total tail risks."""
        if scope not in ('whole', 'region') or member not in (0, 1, 2):
            raise ValueError('Unknown model scope or ensemble member.')
        x = np.asarray(x, dtype=np.float32)
        q = np.asarray(context_gate, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 46 or q.shape != (len(x),) or not len(x):
            raise ValueError('Expected evidence (N,46) and context gate (N,).')
        if not np.isfinite(x).all() or not np.isfinite(q).all() or ((q != 0) & (q != 1)).any():
            raise ValueError('Evidence must be finite and context gates binary.')
        prefix = f'{scope}.{member}.'

        def mlp(value, name):
            w = self.weights
            hidden = np.tanh(value @ w[prefix + name + '.0.weight'].T + w[prefix + name + '.0.bias'])
            return hidden @ w[prefix + name + '.2.weight'].T + w[prefix + name + '.2.bias']

        sm = np.concatenate([x[:, SPECTRAL], x[:, [1, 5]] * (1-q[:, None]),
                             x[:, [18, 19, 20]] * q[:, None], q[:, None], x], axis=1)
        pu = softmax(mlp(sm, 'base.u.net'), axis=1)
        pv = softmax(mlp(x, 'base.v.net'), axis=1)
        h = mlp(x, 'base.context')
        pi = softmax(h[:, :4], axis=1)
        rho = expit(h[:, 4])
        grid = self.weights['tail_table']
        position = rho * np.float32(len(grid)-1)
        low = position.astype(np.int64)
        high = np.minimum(low+1, len(grid)-1)
        fraction = (position-low).astype(np.float32)
        table = grid[low]*(1-fraction[:, None, None, None]) + grid[high]*fraction[:, None, None, None]
        kernel = table[:, :, 1:, 1:]
        kernel = kernel-kernel.mean(axis=2, keepdims=True)-kernel.mean(axis=3, keepdims=True)+kernel.mean(axis=(2, 3), keepdims=True)
        # torch.std uses sample variance (correction=1) in the frozen network.
        kernel = kernel/np.maximum(kernel.std(axis=(2, 3), ddof=1, keepdims=True), np.float32(.15))
        strength = 2*np.tanh(mlp(x, 'interaction'))
        joint = pu[:, :, None]*pv[:, None, :]
        joint *= np.exp(np.clip(np.sum(strength[:, :, None, None]*kernel, axis=1), -10, 10))
        for _ in range(20):
            joint *= (pu/np.maximum(joint.sum(axis=2), 1e-12))[:, :, None]
            joint *= (pv/np.maximum(joint.sum(axis=1), 1e-12))[:, None, :]
        joint /= np.maximum(joint.sum(axis=(1, 2), keepdims=True), 1e-12)
        full = np.empty((len(x), 11, 11), dtype=np.float32)
        full[:, 0, 0] = pi[:, 0]
        full[:, 0, 1:] = pi[:, 2, None]*pv
        full[:, 1:, 0] = pi[:, 1, None]*pu
        full[:, 1:, 1:] = pi[:, 3, None, None]*joint
        total = np.sum(table*full[:, None, :, :], axis=(2, 3))
        return full, total

    def whole(self, x, context_gate):
        """Three native outputs at each of .01, .02, .05: T, R_est, R_sp."""
        members = [self.member(x, context_gate, 'whole', i) for i in range(3)]
        raw_joint = np.mean([item[0] for item in members], axis=0, dtype=float)
        raw_joint /= raw_joint.sum(axis=(1, 2), keepdims=True)
        raw_total = np.mean([item[1] for item in members], axis=0, dtype=float)
        table = calibrate_table(raw_joint, self.calibration['positive_bin_edges'], self.cap,
                                self.calibration['whole_components'], exact=True)
        total = map_probability(raw_total, self.calibration['whole_total'])
        total, changed = compatible_total(table, total, self.cap)
        u = table.sum(axis=2)
        v = table.sum(axis=1)
        return {'trust': 1-total, 'estimation_risk': 1-np.cumsum(u, axis=1)[:, :-1],
                'spatial_loss_risk': 1-np.cumsum(v, axis=1)[:, :-1],
                'component_table': table, 'compatibility_corrected_inputs': changed}

    def regions(self, x, context_gate, area_weights, *,
                estimation_tolerance=.02, spatial_tolerance=.02):
        """Preserve correspondence, then average local component tables by area.

        Inputs have shape (N,R,46), (N,R), and (R,) or (N,R).
        Each component tolerance must be one of 0.01, 0.02 and 0.05.
        Joint failure risk is an expected failed-area fraction, not the
        probability that any region fails.
        """
        x = np.asarray(x, dtype=np.float32)
        q = np.asarray(context_gate, dtype=np.float32)
        if (x.ndim != 3 or x.shape[2] != 46 or q.shape != x.shape[:2]
                or not x.shape[0] or not x.shape[1]):
            raise ValueError('Expected regional evidence (N,R,46) and gates (N,R).')
        local = []
        for i in range(3):
            J, _ = self.member(x.reshape(-1, 46), q.reshape(-1), 'region', i)
            J = J.astype(float)
            J /= J.sum(axis=(1, 2), keepdims=True)
            F = calibrate_table(J, self.calibration['positive_bin_edges'], self.cap,
                                self.calibration['regional_components'][i], exact=False)
            local.append(F.reshape(x.shape[:2]+(4, 4)))
        return aggregate_regional_tables(
            np.stack(local), area_weights,
            estimation_tolerance=estimation_tolerance,
            spatial_tolerance=spatial_tolerance,
        )
