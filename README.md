# UAV cross-view geolocalization: spatial decoding evaluation

Code, de-identified predictions and reproducibility manifests for analysing how spatial decoding of dense response maps affects metre-level accuracy and model rankings in UAV cross-view geolocalization.

## Contents

- `ground_window_*.py`, `prepare_ground_window.py`, `summarize_ground_window.py`, `build_report_bundle.py`: ground-window evaluation and summary scripts.
- `ground_window_native_pre_predictions.csv`, `ground_window_native_pre_by_scale.csv`, `ground_window_native_pre_result.json`: per-query predictions and summaries for the ground-window analysis. Paths are stored as relative tile names.
- `supplementary/S1_CrossViewVan/`: decoder definitions, controls, paired bootstrap, and per-crop predictions for CrossView-Van.
- `supplementary/S2_UL14/`: readout-transfer evaluation script, predictions, and manifest for the UL14 frozen checkpoint.
- `supplementary/S3_Matched60/`: per-seed predictions and paired contrasts for the matched three-seed comparison.
- `supplementary/S4_GroundWidth/`: ground-width evaluation code, predictions, and results.
- `supplementary/reproducibility_manifest.json` and `.sha256`, `normalization_manifest.json`: file hashes and provenance.
- `static_validation.json`: static checks of the released files.

## Scope

Model checkpoints are not included. The source datasets (CrossView-Van and UL14) are third-party data and must be obtained under their original terms. The predictions in this repository allow the reported metrics to be recomputed without re-running inference.

## Reproducing the metrics

Install Python 3 with NumPy and pandas, then run the scripts from the repository root. Each supplementary folder's README lists its inputs and the command that regenerates its results. Check the released files against `supplementary/reproducibility_manifest.sha256`.

## License

Code is released under the MIT License (see `LICENSE`). Predictions and derived summaries are released under the same terms. Source datasets keep their original licences.
