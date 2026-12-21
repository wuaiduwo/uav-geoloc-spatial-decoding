# S1. CrossView-Van full-set readout evidence

This archive contains per-tile outputs from five frozen checkpoints: an ungated Xu-architecture reference and the selected Native Pre, Difference Pre, Native Post, and Difference Post configurations. Each CSV has 36,784 rows: 3,344 query IDs and 11 satellite tiles per query. The query_id values (q00000, etc.) follow first appearance in the source CSV; tile_index is the satellite crop index 0–10. Local filesystem paths were removed. The source row order is preserved.

The six readouts and fixed kernel settings are in decoder_controls_spec.json. H0 (FP32 Sigmoid, normalized 32×32 Hanning aggregation, resize to 256×256, Argmax) is the reference. R0 is raw-logit Argmax; R1 is Argmax after FP32 Sigmoid; H1 filters logits; G0 applies the second-moment-matched Gaussian after Sigmoid; B0 applies the fixed box filter after Sigmoid. Parameters were fixed without ground-truth tuning.

The CSVs contain per-tile coordinates, metric errors, RDS and threshold-hit indicators for all six readouts. normalization_manifest.json at the supplementary root records each source CSV hash and the corresponding normalized-file hash. Checkpoint hashes are in the root reproducibility manifest. Model weights and source images are not included.
