"""Check file integrity, frozen predictions and probability properties."""
from pathlib import Path
import hashlib
import json
import numpy as np

from .io import ASSETS, load_evidence
from .model import TraceModel, assemble_evidence
from .readout import max_violation


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _checksums(root, manifest_name):
    hashes = json.loads((root / manifest_name).read_text(encoding='utf-8'))
    for name, expected in hashes.items():
        path = Path(name)
        _require(not path.is_absolute() and '..' not in path.parts, 'Invalid path in file manifest.')
        target = root / path
        _require(target.is_file(), 'Missing file: ' + name)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        _require(actual == expected, 'File checksum mismatch: ' + name)
    return len(hashes)


def verify(release_root=None):
    """Verify installed assets, or also the complete source tree when supplied."""
    assets_checked = _checksums(ASSETS, 'SHA256SUMS.json')
    source_checked = 0 if release_root is None else _checksums(Path(release_root), 'SHA256SUMS.json')
    data = load_evidence()
    model = TraceModel()
    xw = assemble_evidence(data['whole_spectral'], data['whole_material'], data['whole_spatial'])
    xr = assemble_evidence(data['regional_spectral'], data['regional_material'], data['regional_spatial'])
    whole = model.whole(xw, data['whole_context_gate'])
    region = model.regions(xr, data['regional_context_gate'], data['region_weights'])
    golden = json.loads((ASSETS / 'expected_outputs.json').read_text(encoding='utf-8'))
    actual = {
        'whole_trust': whole['trust'],
        'whole_estimation_risk': whole['estimation_risk'],
        'whole_spatial_loss_risk': whole['spatial_loss_risk'],
        'regional_joint_failure_area': region['joint_failure_area'],
        'regional_joint_qualified_area': region['joint_qualified_area'],
        'regional_pooled_product_joint_failure_area': region['pooled_product_joint_failure_area'],
    }
    errors = {}
    for key, value in actual.items():
        reference = np.asarray(golden[key])
        _require(value.shape == reference.shape, 'Reference shape mismatch: ' + key)
        errors[key] = float(np.max(abs(value - reference)))
        _require(errors[key] < 3e-6, 'Frozen reference mismatch: ' + key)
        _require(np.isfinite(value).all() and (value >= -1e-10).all()
                 and (value <= 1 + 1e-10).all(), 'Invalid probability: ' + key)
    singleton = model.whole(xw[:1], data['whole_context_gate'][:1])
    _require(np.allclose(singleton['trust'], whole['trust'][:1], atol=3e-6, rtol=0),
             'Whole inference depends on unrelated batch entries.')
    _require((np.diff(whole['trust'], axis=1) >= -1e-9).all(), 'Trust is not monotone.')
    for key in ['estimation_risk', 'spatial_loss_risk']:
        _require((np.diff(whole[key], axis=1) <= 1e-9).all(), key + ' is not monotone.')
    F, P = region['aggregate_table'], region['pooled_product_table']
    _require(np.allclose(F.sum(axis=(1, 2)), 1, atol=1e-6, rtol=0), 'Regional masses do not sum to one.')
    for axis in (1, 2):
        _require(np.allclose(F.sum(axis=axis), P.sum(axis=axis), atol=1e-6, rtol=0),
                 'Regional controls changed aggregate component marginals.')
    _require(np.allclose(whole['component_table'].sum(axis=(1, 2)), 1, atol=1e-8, rtol=0),
             'Whole component masses do not sum to one.')
    violation = float(max_violation(whole['component_table'], 1 - whole['trust'], model.cap).max())
    _require(violation < 1e-8, 'Total and component probabilities are incompatible.')
    report = {
        'assets_checked': assets_checked, 'source_files_checked': source_checked,
        'maximum_reference_error': max(errors.values()), 'reference_errors': errors,
        'maximum_compatibility_violation': violation,
    }
    print(f'PASS | {assets_checked} assets | {source_checked} source files | '
          f'frozen reference error {report["maximum_reference_error"]:.3g} | '
          f'compatibility violation {violation:.3g}')
    return report


def main():
    verify()


if __name__ == '__main__':
    main()
