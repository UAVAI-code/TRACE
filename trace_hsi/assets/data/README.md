# Example evidence dataset

`example_evidence.npz` is a NumPy archive readable with `allow_pickle=False`.
It contains derived numerical evidence from one generated DC1 abundance field.
The physical scene seed is 78301, its spatial texture is stripes, the material-separation setting is 0.25, and the component reference level is 0.03.
The spectral perturbation is white noise.
No raw material spectrum, image cube, abundance ground truth or error label is bundled.

## Five arrangements

| Case | Top left | Top right | Bottom left | Bottom right |
| --- | --- | --- | --- | --- |
| `one_colocated` | Clean | Clean | Clean | Both perturbations |
| `one_separated` | Clean | Clean | Spectral | Spatial |
| `two_colocated` | Clean | Clean | Both perturbations | Both perturbations |
| `two_separated` | Spectral | Spectral | Spatial | Spatial |
| `mixed` | Clean | Spectral | Spatial | Both perturbations |

The whole field covers 48 × 48 pixels, with four equal-area 24 × 24 regions.
Whole-field evidence was extracted directly on each whole observation.
It is not obtained by averaging regional evidence.
Regional evidence was extracted separately on each region.

## Archive keys

| Key | Shape | Description |
| --- | --- | --- |
| `case_names` | (5,) | Arrangement identifiers |
| `region_names` | (4,) | Region order |
| `whole_spectral` | (5, 3) | Standardized spectral evidence |
| `whole_material` | (5, 5) | Standardized material evidence |
| `whole_spatial` | (5, 38) | Standardized spatial evidence plus reference/context descriptors |
| `whole_context_gate` | (5,) | Observation-derived material-head gate |
| `regional_spectral` | (5, 4, 3) | Regional spectral evidence |
| `regional_material` | (5, 4, 5) | Regional material evidence |
| `regional_spatial` | (5, 4, 38) | Regional spatial/reference evidence |
| `regional_context_gate` | (5, 4) | Regional observation-derived gates |
| `region_weights` | (4,) | Area weights, each 0.25 |

Array entries in the three evidence groups follow the frozen model's feature order and reference standardization.
The descriptor counts describe the software interface, not fusion weights or independent information sources.
All predictors are observation/reference quantities.
`expected_outputs.json` contains original-implementation predictions used only by the separate verification script.

The DC1 material dictionary was used upstream from the HySUPP data collection.
The shared archive contains derived evidence only.
See `THIRD_PARTY_NOTICES.md` and `PROVENANCE.json` in the source root for source attribution and artifact hashes.
