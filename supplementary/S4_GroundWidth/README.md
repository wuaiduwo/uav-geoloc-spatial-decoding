# Fixed ground-width Hann readout audit

This supplementary set compares the existing H0 readout (32 px Hann support) with a nominal 50 m Hann support on the **same frozen Native Pre response maps**. It covers all 3,344 CrossView-Van queries and 36,784 tiles. The selected checkpoint SHA-256 is `0fb7c3c64400702c56a1f03f8b1c8d7e4d1e23c918f75682ddc54a5e8638e038`.

`predictions/native_pre_ground_width_predictions.csv` contains one sanitized row per tile, with normalized `query_id` and `tile_index`; it includes both decoders' coordinates, geodesic errors, threshold outcomes, the per-tile even kernel widths, realized support in meters, and input tensor hashes. It has no server or dataset paths. `analysis/native_pre_ground_width_by_scale.csv` reports MA@3m, mean ground error, paired differences, and query-cluster bootstrap intervals for each of the eleven crop scales. `analysis/native_pre_ground_width_result.json` gives the overall paired summary. `analysis/ground_window_eval_result.json` records the inference audit.

The two files `predictions/native_pre_readout_predictions.csv` and `predictions/difference_post_readout_predictions.csv` provide the normalized per-tile outputs used for the ranking analysis. `analysis/ranking_paired_bootstrap.json` and `code/recompute_ranking_bootstrap.py` reproduce the R0/H0 paired contrast. These are the selected checkpoints from the main analysis, not independent training seeds.

## Recompute the summary table

With Python, NumPy, and pandas installed, run from this directory:

```bash
python code/recompute_ground_window_stats.py
```

This reads only the sanitized tile CSV and rewrites the two files under `analysis/`. It uses 10,000 percentile bootstrap replicates with seed `20261204`; the query is the resampling unit, retaining all eleven tiles together for the overall estimate and one paired tile per query within each crop scale.

`code/ground_window_eval.py` is the inference evaluator used for the full run. It accepts the model project, checkpoint, evaluation data, source/input manifests, archived prediction file, and output directory as command-line arguments. The model checkpoint and source imagery are not distributed; the run used strict checkpoint loading and audited 42 source files. The archived H0 coordinate was reproduced on all 36,784 tiles, model state and checkpoint hashes were unchanged, and there were no optimizer or backward calls.

## Window and coordinate definitions

For each tile, row and column ground spacing are computed from its geographic bounds at the query's UAV latitude using the repository's haversine `Distance` implementation. Each axis width is the nearest even pixel count to 50 m divided by that axis's spacing. The normalized separable Hann kernel is formed by taking `np.hanning(n+2)`, removing its zero endpoints, normalizing each one-dimensional vector, then taking their outer product. This filter is applied to the same FP32 sigmoid response used by H0; the map remains 256 by 256 and uses the same Argmax procedure.

H0 uses the 32 by 32 cropped `np.hanning(34)` outer-product kernel. Both filters use `cv2.filter2D` defaults, including anchor `(-1,-1)` (effective anchor `(16,16)` for the even 32 px kernel) and `BORDER_DEFAULT` / `BORDER_REFLECT_101`; `cv2.resize(...,(256,256))` uses the default linear mode and is an identity-size resize here. Coordinates use `lon=tl_E+(br_E-tl_E)c/256` and `lat=tl_N-(tl_N-br_N)r/256`. Ground error is the repository haversine distance with Earth radius 6,378.137 km; MA@3m counts errors less than or equal to 3 m.

The experiment uses one selected checkpoint, so its intervals express query-sampling variability only. The result is not a multi-seed estimate and does not isolate the other changes in background content or target placement across crop scales.
