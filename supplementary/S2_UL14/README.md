# S2. UL14 frozen-checkpoint readout audit

This is a read-only evaluation of full10_epoch_060.pth on the UL14 val_part split (four held-out campuses, 2,331 queries, 27,972 tiles). The GPU run used CUDA device 0, batch size 8, two data-loader workers, and did not create an optimizer, call backward, train, or modify the checkpoint. The before/after model-state digest is identical.

ul14_readout_manifest.json records checkpoint, protocol, split, source-code, kernel, and prediction digests; exact metrics; and the archived historical decoder comparison. The normalized per-tile file retains query order and tile index without server paths. Its source CSV SHA-256 is fc662e09c226e8ef2f62576d5c825adb9884eb645e25f96b70899bddc727960f; the normalized file digest is in the manifest.

For reuse, set UL14_MODEL_ROOT, UL14_VAL_DATA, UL14_JWD_PATH, and UL14_EASYDICT_PATH in eval_xwp_full10_readout_transfer.py to the local code, data, utility, and EasyDict paths. The packaged script has portable path defaults; its as-run source digest is recorded separately from the packaged-script digest. H0 here uses the paper's normalized 32×32 Hanning kernel. The archived UL14 official evaluation used a 33×33 kernel, so its result is reported separately.
