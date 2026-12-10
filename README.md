# TRACE hyperspectral trust assessment demo

TRACE combines precomputed spectral, material and spatial evidence to predict whether material proportion estimates meet an error limit.
This package contains frozen inference code, one example scene in five spatial arrangements, model parameters and probability calibration maps.
The associated manuscript has been submitted for publication, and this repository will be updated with the full code and data upon acceptance.

## Run the example

Python 3.10–3.13 is required. The runtime dependencies are NumPy 2.2.6 and SciPy 1.15.2.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python verify_demo.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.
Results are written to `outputs/results.json` and `outputs/results.csv` under the current working directory.
The terminal and CSV display whole-input results at error tolerance 0.02; JSON includes 0.01, 0.02 and 0.05.

The package can also be installed:

```bash
python -m pip install .
trace-hsi-demo --output results
trace-hsi-verify
```

`python -m trace_hsi` is equivalent to `trace-hsi-demo`.
The installed package includes the example, weights and calibration files, so these commands work from another directory.

## Interpret the results

| Field | Meaning |
| --- | --- |
| `trust` | Probability that total abundance RMSE stays within its error limit |
| `estimation_risk` | Probability that estimation error exceeds its component limit |
| `spatial_loss_risk` | Probability that changes in material proportions caused by spatial mixing or blurring exceed their limit |
| `expected_joint_failure_area` | Expected area fraction where both regional component errors exceed their limits |
| `expected_joint_qualified_area` | Expected area fraction where both regional component errors stay within their limits |
| `pooled_product_joint_failure_area` | Comparison obtained by separately pooling the two component distributions within each ensemble member, multiplying them, then averaging member queries |

The three whole-input probabilities describe different events and need not sum to one.
Regional area fractions are expectations, not probabilities that an image contains at least one failed region.
Whole-input evidence is extracted from the complete observation; it is not an average of regional evidence.

The finite-grid correction keeps the calibrated component table fixed and adjusts total-error probabilities at limits 0.01, 0.02 and 0.05.
Regional queries can use any pair of these component limits:

```bash
python demo.py --estimation-tolerance 0.01 --spatial-tolerance 0.05 --output results
```

## Python interface

```python
from trace_hsi import TraceModel, assemble_evidence, load_evidence

data = load_evidence()  # or load_evidence("custom_evidence.npz")
model = TraceModel()
x = assemble_evidence(data["whole_spectral"], data["whole_material"], data["whole_spatial"])
result = model.whole(x, data["whole_context_gate"])
print(result["trust"][:, 1])  # whole-input error limit 0.02

xr = assemble_evidence(data["regional_spectral"], data["regional_material"], data["regional_spatial"])
regional = model.regions(xr, data["regional_context_gate"], data["region_weights"])
print(regional["joint_failure_area"])
```

Custom inputs must use the same evidence construction and reference standardization as the frozen model.
The context gates are binary indicators computed from observations; they are not error labels.
The complete input schema is in [the data description](trace_hsi/assets/data/README.md).

## Package layout

```text
demo.py                       Run the example
verify_demo.py                Check source files and frozen outputs
pyproject.toml                Package metadata and console commands
requirements.txt              Runtime dependencies
trace_hsi/
  model.py                    Frozen NumPy neural inference
  readout.py                  Calibration and finite-grid compatibility
  regional.py                 Regional aggregation and joint queries
  io.py                       Evidence archive loading and validation
  cli.py                      Command-line interface
  verification.py             Asset and numerical verification
  assets/
    data/example_evidence.npz  One scene in five arrangements
    data/README.md            Input schema and example construction
    weights/trace_dc1.npz      Whole-input and regional ensembles
    weights/calibration.json  Probability maps and error intervals
    expected_outputs.json     Independent frozen-inference reference
    SHA256SUMS.json            Asset integrity hashes
tests/                        Regression and input validation tests
PROVENANCE.json               Frozen model and data provenance
SHA256SUMS.json               Source-tree integrity hashes
```

## Verification and scope

```bash
python verify_demo.py
python -m unittest discover -s tests -v
```

The demo runs on the CPU without PyTorch, a GPU or external model downloads.
Verification compares the final probabilities and regional queries with independently stored original PyTorch predictions.
Tests cover equal component marginals with different spatial overlap, ensemble order, unequal region areas and invalid inputs.

The example uses the DC1 fold, with three whole-input models and three regional models.
Its five arrangements share one generated scene and do not constitute five independent scenes or an accuracy benchmark.
This release starts from standardized evidence; raw-cube feature extraction, training, other dictionary folds and full experiments remain separate.

Code, frozen parameters and derived example evidence are covered by the MIT license in `LICENSE`.
The upstream material-library attribution is in `THIRD_PARTY_NOTICES.md`.
See [中文说明](README_zh.md) and [changes](CHANGELOG.md).
