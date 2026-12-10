# Changes

## 0.1.1 — 2026-12-10

- Added installation with `pip install .`, module execution and console commands.
- Kept the example, weights and calibration maps together inside the package.
- Corrected the pooled-product regional control: compute its product within each ensemble member, then average member queries.
- Added regional queries at all nine pairs of component limits from 0.01, 0.02 and 0.05.
- Added tests for spatial overlap, ensemble order, unequal region areas and invalid inputs.
- Updated the standalone verification to check the corrected control against frozen reference predictions.

The frozen model parameters and example evidence are unchanged. Trust and the two component risk predictions retain their original numerical reference.

## 0.1.0 — 2026-12-08

Initial frozen-inference example.
