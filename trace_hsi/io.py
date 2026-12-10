"""Load the bundled example or a custom evidence archive with the same schema."""
from pathlib import Path
import numpy as np

from .model import assemble_evidence
from .regional import area_weights

ASSETS = Path(__file__).resolve().parent / 'assets'
EXAMPLE_PATH = ASSETS / 'data' / 'example_evidence.npz'
REQUIRED_KEYS = (
    'case_names', 'region_names', 'whole_spectral', 'whole_material',
    'whole_spatial', 'whole_context_gate', 'regional_spectral',
    'regional_material', 'regional_spatial', 'regional_context_gate',
    'region_weights',
)


def load_evidence(path=None):
    """Load finite standardized evidence; no labels are read by inference.

    The returned dictionary owns its arrays, so it is independent of the open
    archive. Its keys follow assets/data/README.md. Passing no path loads the
    bundled example, independently of the current working directory.
    """
    source = Path(path) if path is not None else EXAMPLE_PATH
    with np.load(source, allow_pickle=False) as archive:
        missing = set(REQUIRED_KEYS) - set(archive.files)
        if missing:
            raise ValueError('Missing evidence arrays: ' + ', '.join(sorted(missing)))
        data = {name: archive[name].copy() for name in REQUIRED_KEYS}
    whole = assemble_evidence(data['whole_spectral'], data['whole_material'], data['whole_spatial'])
    regions = assemble_evidence(data['regional_spectral'], data['regional_material'], data['regional_spatial'])
    if whole.ndim != 2 or regions.ndim != 3 or not len(whole) or not regions.shape[1]:
        raise ValueError('Expected whole evidence (N,46) and regional evidence (N,R,46), with N,R positive.')
    n, r = regions.shape[:2]
    if len(whole) != n:
        raise ValueError('Whole and regional evidence must describe the same number of inputs.')
    for name, shape in [('whole_context_gate', (n,)), ('regional_context_gate', (n, r))]:
        q = data[name]
        if q.shape != shape or not np.isfinite(q).all() or ((q != 0) & (q != 1)).any():
            raise ValueError(name + ' must contain binary gates with shape ' + str(shape) + '.')
    for name, shape in [('case_names', (n,)), ('region_names', (r,))]:
        if data[name].shape != shape or data[name].dtype.kind not in 'US':
            raise ValueError(name + ' must contain text identifiers with shape ' + str(shape) + '.')
    area_weights(data['region_weights'], (n, r))
    return data
