"""One-pass read-only CUDA evaluation: raw-logit argmax and official decoder.

One process is launched per checkpoint/source tree. The script does not create
an optimizer, perform backward, call optimizer.step, or save model tensors.
Only coordinates and input hashes are written.
"""
import argparse, csv, hashlib, inspect, json, math, os, random, shutil, sys, time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def tensor_sha(t):
    a = t.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def model_state_sha(model, torch):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode()); h.update(tensor_sha(tensor).encode())
    return h.hexdigest()


def seed_all(seed, torch, np):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True


def source_audit(project, expected_path):
    expected = json.loads(Path(expected_path).read_text(encoding="utf-8-sig"))
    mismatches, missing = [], []
    for rel, want in expected.items():
        path = Path(project) / rel
        if not path.is_file():
            missing.append(rel); continue
        got = file_sha(path)
        if got != want:
            mismatches.append({"file": rel, "expected": want, "actual": got})
    require(not missing and not mismatches,
            "SOURCE_IDENTITY_FAIL missing=" + repr(missing[:8]) + " mismatch=" + repr(mismatches[:8]))
    return {"files": len(expected), "status": "PASS", "hashes": expected}



def fixed_control_kernels(np):
    h = np.outer(np.hanning(34),np.hanning(34)); h /= h.sum(); h = h[1:-1,1:-1]
    coords = np.arange(32,dtype=np.float64)-15.5
    # This scalar was frozen by the completed CPU kernel-moment audit.
    target = 35.580312971682375
    sigma = 6.198907516597632
    g=np.exp(-.5*(coords/sigma)**2);g/=g.sum()
    u=np.zeros(32,dtype=np.float64);u[6:26]=1/20
    return {"H0":h,"G0":np.outer(g,g),"B0":np.outer(u,u)}, {
        "gaussian_sigma_px":sigma,"gaussian_target_variance":target,
        "box_nonzero_width":20,"box_variance":33.25,
        "parameter_selection":"kernel moments only; no GT tuning",
        "kernel_width":32,"center":15.5,"filter":"original OpenCV defaults"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["native_pre", "native_post", "difference_post"])
    ap.add_argument("--project", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--expected-checkpoint-sha256", required=True)
    ap.add_argument("--source-hashes", required=True)
    ap.add_argument("--input-manifest", required=True)
    ap.add_argument("--expected-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device-index", type=int, default=2)
    ap.add_argument("--baseline-csv", required=True)
    ap.add_argument("--baseline-sha256", required=True)
    ap.add_argument("--deadline-unix", required=True, type=float)
    ap.add_argument("--execute-approved", action="store_true")
    args = ap.parse_args()
    if not args.execute_approved:
        print(json.dumps({"execution":"NOT_STARTED", "model_forwards":0,
                          "decoders":["R0","R1","H0","H1","G0","B0"]}))
        return

    project = Path(args.project).resolve(); checkpoint = Path(args.checkpoint).resolve()
    out = Path(args.output_dir).resolve(); out.mkdir(parents=True, exist_ok=False)
    require(project.is_dir() and checkpoint.is_file(), "Project/checkpoint unavailable")
    require(file_sha(checkpoint) == args.expected_checkpoint_sha256, "CHECKPOINT_SHA_MISMATCH")
    source = source_audit(project, args.source_hashes)
    require(file_sha(args.baseline_csv) == args.baseline_sha256, "BASELINE_CSV_SHA_MISMATCH")
    baseline = list(csv.DictReader(open(args.baseline_csv, newline="", encoding="utf-8-sig")))
    require(len(baseline) == 36784, "BASELINE_ROW_COUNT")
    require(shutil.disk_usage(out).free >= 5*1024**3, "DISK_FREE_BELOW_5_GIB")

    # Import only after the complete source tree and checkpoint identities pass.
    os.chdir(project); sys.path.insert(0, str(project))
    import numpy as np
    import cv2
    import torch
    from PIL import __version__ as pil_version
    require(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
    torch.cuda.set_device(args.device_index)
    device = torch.device("cuda:" + str(args.device_index))
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    require(free_bytes >= 8 * 1024**3, "CUDA_FREE_MEMORY_BELOW_8_GIB")

    expected = list(csv.DictReader(open(args.expected_csv, newline="", encoding="utf-8-sig")))
    require(Path(args.expected_csv).stem == "expected_" + args.model,
            "MODEL_SPECIFIC_ARCHIVED_PREDICTION_CSV_REQUIRED")
    require(len(expected) == 36784, "EXPECTED_CSV_ROW_COUNT")
    require([int(r["index"]) for r in expected] == list(range(36784)), "EXPECTED_ORDER_INDEX")
    manifest = json.loads(Path(args.input_manifest).read_text(encoding="utf-8-sig"))
    require(file_sha(args.input_manifest) == "a325334f09798fdfae74a2ef506d17ae3b41fd220a41f2d9e6c9aa64b4173a88",
            "FROZEN_INPUT_MANIFEST_SHA_MISMATCH")
    records = manifest.get("records")
    require(len(records) == 36784, "FROZEN_MANIFEST_ROW_COUNT")
    require(int(manifest.get("seed", -1)) == 1 and int(manifest.get("workers", -1)) == 6,
            "FROZEN_MANIFEST_SEED_WORKER_MISMATCH")
    require([r["Satellite"] for r in records] == [r["satellite"] for r in expected], "MANIFEST_ORDER_MISMATCH")
    for i, rec in enumerate(records):
        row = expected[i]
        require(rec["dem1"] == row["rgb_path"] and rec["dem2"] == row["hillshade_path"],
                "MANIFEST_MODALITY_PATH_MISMATCH index=" + str(i))

    # The archived config is passed as a JSON object to avoid importing train.py's CLI/main.
    config_path = Path(args.source_hashes).with_name(args.model + "_config.json")
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    require(cfg["checkpoint_sha256"] == args.expected_checkpoint_sha256, "CONFIG_CHECKPOINT_MISMATCH")
    require(cfg["decode"] == "sigmoid -> Hanning32 -> cv2.resize256 default linear -> full argmax",
            "CONFIG_DECODE_MISMATCH")
    require(cfg["eval_fp32"] is True and cfg["options"]["num_worker"] == 6, "CONFIG_EVAL_MODE_MISMATCH")
    opt = SimpleNamespace(**cfg["options"])
    opt.data_dir = args.data_dir
    opt.gpu_ids = str(args.device_index); opt.use_gpu = True
    opt.centerR = 32; opt.UAVhw = [96, 96]; opt.Satellitehw = [256, 256]

    seed_all(1, torch, np)
    torch.backends.cudnn.allow_tf32 = bool(cfg["runtime"].get("cudnn_allow_tf32", True))
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["runtime"].get("matmul_allow_tf32", True))
    torch.backends.cudnn.benchmark = bool(cfg["runtime"].get("cudnn_benchmark", False))
    torch.backends.cudnn.deterministic = bool(cfg["runtime"].get("cudnn_deterministic", True))
    from models.model import make_model
    from datasets.make_dataloader import make_dataset
    from tools.JWD_M import Distance

    model = make_model(opt, pretrain=False)
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    state = torch.load(str(checkpoint), **load_kwargs)
    require(isinstance(state, dict) and all(torch.is_tensor(v) for v in state.values()), "CHECKPOINT_NOT_BARE_STATE_DICT")
    model.load_state_dict(state, strict=True)
    require(all(torch.equal(v, state[k]) for k, v in model.state_dict().items()), "STRICT_STATE_LOAD_MISMATCH")
    del state
    model.to(device).eval()
    require(not any(m.training for m in model.modules()), "MODEL_NOT_EVAL")
    model_before = model_state_sha(model, torch)
    checkpoint_before = file_sha(checkpoint)

    loader_native = make_dataset(opt, train=False)
    ds = loader_native.dataset
    native_records = ds.list_all_info
    require(len(native_records) == 36784, "NATIVE_DATASET_ROW_COUNT")
    native_set = {(r["Satellite"], r["dem1"], r["dem2"]) for r in native_records}
    frozen_set = {(r["Satellite"], r["dem1"], r["dem2"]) for r in records}
    require(native_set == frozen_set, "NATIVE_DATASET_MEMBERSHIP_DIFFERS")
    ds.list_all_info = records

    # Match the manual same-input evaluation loader: reset seed before constructing
    # its dedicated generator, batch=1, ordered, 6 workers, original transforms intact.
    generator = torch.Generator()
    seed_all(1, torch, np); generator.manual_seed(1)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=6,
                                         pin_memory=True, drop_last=False, generator=generator)
    kernel = np.outer(np.hanning(34), np.hanning(34)); kernel /= kernel.sum(); kernel = kernel[1:-1, 1:-1]
    require(kernel.shape == (32, 32), "HANNING_KERNEL_SHAPE")
    # Fixed by kernel second moments, never by localization GT or scores.
    kernels, control_spec = fixed_control_kernels(np)
    require(np.array_equal(kernels["H0"], kernel), "H0_KERNEL_CHANGED")

    # The official archived Prediction CSV is also an input identity contract.
    chain = hashlib.sha256(); gps_cache = {}; totals = defaultdict(float)
    fields = ["index", "query", "satellite", "raw_pred_row", "raw_pred_col", "raw_error_m", "raw_RDS",
              "raw_MA_3m", "raw_MA_5m", "raw_MA_10m", "official_pred_row", "official_pred_col",
              "official_error_m", "official_RDS", "official_MA_3m", "official_MA_5m", "official_MA_10m",
              "archived_pred_row", "archived_pred_col", "archived_error_m", "official_coordinate_match",
              "coordinate_changed", "rgb_tensor_sha256", "hillshade_tensor_sha256", "satellite_tensor_sha256"]
    for prefix in ("R1", "H1", "G0", "B0"):
        fields += [prefix+"_"+key for key in ("pred_row","pred_col","error_m","RDS","MA_3m","MA_5m","MA_10m")]
    fields += ["sigmoid_peak_ties", "max_raw_logit", "ground_row_width", "ground_col_width", "ground_row", "ground_col", "ground_error_m", "ground_MA_3m", "ground_row_support_m", "ground_col_support_m"]
    started = time.monotonic(); forward_count = 0; archive_mismatch_count = 0
    archive_geo_error_max_abs_diff = 0.0
    torch.cuda.reset_peak_memory_stats(device)
    output_csv = out / "decoder_controls_predictions.csv"
    progress_path = out / "progress.jsonl"
    with output_csv.open("x", newline="", encoding="utf-8-sig") as f, progress_path.open("x", encoding="utf-8") as log:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        with torch.inference_mode():
            for i, batch in enumerate(loader):
                require(i < 36784 and forward_count < 36784, "FORWARD_BUDGET_EXHAUSTED")
                require(time.time() < args.deadline_unix and time.monotonic()-started < 4800,
                        "FROZEN_WALL_BUDGET_EXHAUSTED")
                if i % 1000 == 0:
                    require(shutil.disk_usage(out).free >= 3*1024**3, "DISK_FREE_BELOW_3_GIB")
                    require(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) < 1024**3,
                            "NEW_OUTPUT_BUDGET_EXHAUSTED")
                row = expected[i]; info = records[i]
                require(baseline[i]["query"] == row["query"] and baseline[i]["satellite"] == row["satellite"],
                        "BASELINE_ORDER_MISMATCH")
                sat = str(batch[7][0])
                require(sat == row["satellite"] == info["Satellite"], "DATALOADER_ORDER_MISMATCH index=" + str(i))
                require(str(batch[5][0]) == row["rgb_path"] and str(batch[6][0]) == row["hillshade_path"],
                        "INPUT_PATH_MISMATCH index=" + str(i))
                label_r = float(batch[3].item()); label_c = float(batch[4].item())
                require(label_r == float(row["label_row"]) and label_c == float(row["label_col"]),
                        "LABEL_MISMATCH index=" + str(i))
                hashes = [tensor_sha(x) for x in batch[:3]]
                require(hashes == [row["rgb_tensor_sha256"], row["hillshade_tensor_sha256"], row["satellite_tensor_sha256"]],
                        "INPUT_TENSOR_SHA_MISMATCH index=" + str(i))
                chain.update(("\n".join([sat] + hashes) + "\n").encode("utf-8"))
                inputs = [x.to(device, non_blocking=True) for x in batch[:3]]
                require([tuple(x.shape) for x in inputs] == [(1,3,96,96),(1,3,96,96),(1,3,256,256)],
                        "INPUT_SHAPE_MISMATCH")
                logits, loc = model(*inputs)
                forward_count += 1
                require(torch.cuda.max_memory_reserved(device) <= 2*1024**3, "RESERVED_MEMORY_OVER_2_GIB")
                require(loc is None, "UNEXPECTED_OFFSET_OUTPUT")
                require(tuple(logits.shape) == (1,1,256,256) and bool(torch.isfinite(logits).all()),
                        "INVALID_RAW_LOGITS")
                raw_flat = int(torch.argmax(logits[0, 0]).item())
                raw_r, raw_c = raw_flat // 256, raw_flat % 256
                require((raw_r,raw_c) == (int(baseline[i]["raw_pred_row"]), int(baseline[i]["raw_pred_col"])),
                        "RAW_COORDINATE_REPLAY_MISMATCH index="+str(i))
                raw_map = logits[0,0].detach().cpu().numpy()
                sigmoid = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
                hanning = cv2.filter2D(sigmoid, -1, kernel)
                final_map = cv2.resize(hanning, (256, 256))
                final_flat = int(np.argmax(final_map)); final_r, final_c = final_flat // 256, final_flat % 256
                archive_r, archive_c = int(float(row["pred_row"])), int(float(row["pred_col"]))
                archive_match = (final_r, final_c) == (archive_r, archive_c)
                archive_mismatch_count += int(not archive_match)
                require(archive_match, "H0_ARCHIVE_COORDINATE_MISMATCH index="+str(i))
                require((final_r,final_c) == (int(baseline[i]["official_pred_row"]), int(baseline[i]["official_pred_col"])),
                        "H0_BASELINE_COORDINATE_MISMATCH index="+str(i))
                qpath = Path(row["query"])
                if row["query"] not in gps_cache:
                    gps_cache[row["query"]] = json.loads((qpath / "GPS_info.json").read_text(encoding="utf-8"))
                gps = gps_cache[row["query"]]
                tile_geo = gps["Satellite"][Path(sat).name]

                def error_m(r, c):
                    lon = float(tile_geo["tl_E"]) + (float(tile_geo["br_E"]) - float(tile_geo["tl_E"])) * c / 256.0
                    lat = float(tile_geo["tl_N"]) - (float(tile_geo["tl_N"]) - float(tile_geo["br_N"])) * r / 256.0
                    return float(Distance(float(gps["LAS_mid"]["lat"]), float(gps["LAS_mid"]["lon"]), lat, lon))

                # 50 m rectangular support, chosen before observing outcomes.
                # Keep an even width and the same OpenCV anchor convention as H0.
                row_spacing = float(Distance(float(tile_geo["tl_N"]), float(tile_geo["tl_E"]), float(tile_geo["br_N"]), float(tile_geo["tl_E"]))) / 256.0
                col_spacing = float(Distance(float(gps["LAS_mid"]["lat"]), float(tile_geo["tl_E"]), float(gps["LAS_mid"]["lat"]), float(tile_geo["br_E"]))) / 256.0
                def even_width(spacing):
                    return max(2, int(np.floor(50.0 / spacing / 2.0 + 0.5)) * 2)
                nr, nc = even_width(row_spacing), even_width(col_spacing)
                kr = np.hanning(nr + 2)[1:-1]; kr /= kr.sum()
                kc = np.hanning(nc + 2)[1:-1]; kc /= kc.sum()
                fixed = cv2.filter2D(sigmoid, -1, np.outer(kr, kc))
                gr, gc = divmod(int(np.argmax(fixed)), 256)
                ground_error = error_m(gr, gc)
                re = error_m(raw_r, raw_c); fe = error_m(final_r, final_c)
                archived_error = error_m(archive_r, archive_c)
                archive_geo_error_max_abs_diff = max(
                    archive_geo_error_max_abs_diff,
                    abs(archived_error - float(row["distance_m"]))
                )
                require(abs(archived_error - float(row["distance_m"])) <= 1e-8,
                        "ARCHIVED_COORDINATE_GEO_ERROR_MISMATCH index=" + str(i))
                rr = math.exp(-10.0 * math.sqrt((((raw_r-label_r)/256.0)**2 + ((raw_c-label_c)/256.0)**2) / 2.0))
                fr = math.exp(-10.0 * math.sqrt((((final_r-label_r)/256.0)**2 + ((final_c-label_c)/256.0)**2) / 2.0))
                vals = {"raw_RDS": rr, "raw_MA_3m": int(re <= 3), "raw_MA_5m": int(re <= 5), "raw_MA_10m": int(re <= 10),
                        "official_RDS": fr, "official_MA_3m": int(fe <= 3), "official_MA_5m": int(fe <= 5), "official_MA_10m": int(fe <= 10)}
                extra = {"sigmoid_peak_ties":int((sigmoid == sigmoid.max()).sum()),
                         "max_raw_logit":float(raw_map.max()), "ground_row_width":nr, "ground_col_width":nc, "ground_row":gr, "ground_col":gc, "ground_error_m":ground_error, "ground_MA_3m":int(ground_error<=3), "ground_row_support_m":nr*row_spacing, "ground_col_support_m":nc*col_spacing}
                control_maps = {"R1":sigmoid,
                    "H1":cv2.resize(cv2.filter2D(raw_map,-1,kernel),(256,256)),
                    "G0":cv2.resize(cv2.filter2D(sigmoid,-1,kernels["G0"]),(256,256)),
                    "B0":cv2.resize(cv2.filter2D(sigmoid,-1,kernels["B0"]),(256,256))}
                for prefix, control_map in control_maps.items():
                    require(bool(np.isfinite(control_map).all()), "NONFINITE_CONTROL_MAP "+prefix)
                    peak = int(np.argmax(control_map)); cr, cc = peak//256, peak%256
                    ce = error_m(cr,cc)
                    score = math.exp(-10.0*math.sqrt((((cr-label_r)/256.0)**2+((cc-label_c)/256.0)**2)/2.0))
                    extra.update({prefix+"_pred_row":cr, prefix+"_pred_col":cc, prefix+"_error_m":ce})
                    vals.update({prefix+"_RDS":score, prefix+"_MA_3m":int(ce<=3),
                                 prefix+"_MA_5m":int(ce<=5), prefix+"_MA_10m":int(ce<=10)})
                for k, v in vals.items(): totals[k] += float(v)
                writer.writerow({"index": i, "query": row["query"], "satellite": sat,
                    "raw_pred_row": raw_r, "raw_pred_col": raw_c, "raw_error_m": re,
                    "official_pred_row": final_r, "official_pred_col": final_c, "official_error_m": fe,
                    "archived_pred_row": archive_r, "archived_pred_col": archive_c,
                    "archived_error_m": archived_error, "official_coordinate_match": int(archive_match),
                    "coordinate_changed": int((raw_r,raw_c)!=(final_r,final_c)),
                    "rgb_tensor_sha256": hashes[0], "hillshade_tensor_sha256": hashes[1],
                    "satellite_tensor_sha256": hashes[2], **vals, **extra})
                if (i + 1) % 1000 == 0 or i == 36783:
                    f.flush(); os.fsync(f.fileno())
                    progress = {"model": args.model, "processed": i+1, "total": 36784,
                                "elapsed_seconds": time.monotonic()-started,
                                "cuda_allocated_bytes": torch.cuda.memory_allocated(device),
                                "cuda_reserved_bytes": torch.cuda.memory_reserved(device)}
                    log.write(json.dumps(progress)+"\n"); log.flush()
                    print(json.dumps(progress), flush=True)

    require(forward_count == 36784, "FORWARD_COUNT_INCOMPLETE")
    require(chain.hexdigest() == read_json(Path(args.input_manifest).with_name("input_stream_identity.json")).get("chain_sha256"),
            "INPUT_CHAIN_SHA_MISMATCH")
    state_after = model_state_sha(model, torch)
    require(state_after == model_before, "MODEL_STATE_CHANGED")
    require(file_sha(checkpoint) == checkpoint_before == args.expected_checkpoint_sha256, "CHECKPOINT_CHANGED")
    require(not any(p.grad is not None for p in model.parameters()), "GRADIENTS_PRESENT")
    require(forward_count == 36784, "FORWARD_COUNT")
    result = {
        "status": "COMPLETE_FIXED_DECODER_CONTROLS", "model": args.model,
        "checkpoint_sha256": checkpoint_before, "source_audit": {"status": source["status"], "files": source["files"]},
        "input_chain_sha256": chain.hexdigest(), "forward_count": forward_count,
        "archived_coordinate_match_count": forward_count - archive_mismatch_count,
        "archived_coordinate_mismatch_count": archive_mismatch_count,
        "archived_geo_error_max_abs_diff_m": archive_geo_error_max_abs_diff,
        "optimizer_created": False, "optimizer_steps": 0, "backward_calls": 0,
        "model_eval": True, "inference_mode": True, "autocast": False, "dtype": "FP32",
        "model_state_before_sha256": model_before, "model_state_after_sha256": state_after,
        "checkpoint_unchanged": True, "elapsed_seconds": time.monotonic()-started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "cuda_free_bytes_at_start": free_bytes, "cuda_total_bytes": total_bytes,
        "runtime": {"torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__, "PIL": pil_version},
        "metrics_percent": {k: v / 36784 * 100 for k, v in totals.items()},
        "historical_training_equivalence": "strictly paired protocol, researcher-confirmed",
        "control_spec":control_spec, "decoders":["R0","R1","H0","H1","G0","B0"],
        "baseline_csv_sha256":args.baseline_sha256, "raw_coordinate_replay":"PASS_ALL_36784",
        "stored_dense_maps":False, "training_authorized":False,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    main()
