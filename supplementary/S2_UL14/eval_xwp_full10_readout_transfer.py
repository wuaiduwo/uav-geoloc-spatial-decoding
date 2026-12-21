"""Frozen four-readout transfer evaluation for the UL14 full10 epoch-60 model.

One forward pass per validation tile; no optimizer, backward pass, or checkpoint
write. H0/H1 use the same 32x32 Hanning kernel as the CrossView-Van paper.
"""
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset


ROOT = Path(os.environ.get("UL14_MODEL_ROOT", "/path/to/PaperB_UL14/xwp_baseline"))
DATA = Path(os.environ.get("UL14_VAL_DATA", "/path/to/SiamUAV_data/val_part"))
CHECKPOINT = ROOT / "full10_epoch_060.pth"
OLD_PREDICTIONS = ROOT / "full10_official_predictions.csv"
OUT = ROOT / "readout_transfer_paperA_20261204"
JWD_PATH = Path(os.environ.get("UL14_JWD_PATH", "/path/to/JWD_M.py"))
EASYDICT_PATH = Path(os.environ.get("UL14_EASYDICT_PATH", "/path/to/easydict/__init__.py"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_sha(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        a = value.detach().cpu().contiguous().numpy()
        h.update(name.encode("utf-8"))
        h.update(str(a.shape).encode("ascii"))
        h.update(str(a.dtype).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def metric_summary(rows, prefix):
    result = {"tiles": len(rows)}
    result["rds_pct"] = float(np.mean([r[prefix + "_rds"] for r in rows]) * 100.0)
    for threshold in (3, 5, 10):
        result["ma{}m_pct".format(threshold)] = float(
            np.mean([r[prefix + "_distance_m"] <= threshold for r in rows]) * 100.0
        )
    return result


def gpu_memory_bytes():
    text = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"]
    ).decode("utf-8").strip()
    free_mib, total_mib = [int(x.strip()) for x in text.split(",")]
    return free_mib * 1024 * 1024, total_mib * 1024 * 1024


def main():
    if OUT.exists():
        raise RuntimeError("Output directory already exists; refusing to overwrite")
    if not CHECKPOINT.is_file() or not OLD_PREDICTIONS.is_file():
        raise FileNotFoundError("Expected fixed checkpoint or archived H0 predictions missing")

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.append(str(ROOT / "vendor"))
    # SSPT imports EasyDict through an unused architecture branch. The active
    # Python 3.8 environment lacks it, so load the unmodified pure-Python
    # EasyDict module already installed in another server environment.
    if not EASYDICT_PATH.is_file():
        raise FileNotFoundError("Existing EasyDict compatibility module is unavailable")
    easy_spec = importlib.util.spec_from_file_location("easydict", str(EASYDICT_PATH))
    easy_module = importlib.util.module_from_spec(easy_spec)
    easy_spec.loader.exec_module(easy_module)
    sys.modules["easydict"] = easy_module
    from models.model import make_model

    spec = importlib.util.spec_from_file_location("jwd", str(JWD_PATH))
    jwd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jwd)

    protocol_path = ROOT / "full10_protocol.json"
    split_path = ROOT / "split_full10.json"
    protocol_sha = sha256(protocol_path)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    queries = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    if queries != split["validation_queries"]:
        raise RuntimeError("Validation query list differs from the frozen split")

    items = []
    for query in queries:
        qdir = DATA / query
        labels = json.loads((qdir / "labels.json").read_text(encoding="utf-8"))
        gps = json.loads((qdir / "GPS_info.json").read_text(encoding="utf-8"))
        uav = next(p for p in sorted((qdir / "UAV").iterdir()) if p.stem == "0")
        for sat in sorted((qdir / "Satellite").iterdir()):
            if sat.name in labels and sat.stat().st_size:
                items.append((query, uav, sat, labels[sat.name], gps["UAV"], gps["Satellite"][sat.name]))
    if len(items) != 27972:
        raise RuntimeError("Expected 27,972 tiles, found {}".format(len(items)))

    class TileDataset(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, index):
            query, uav, sat, label, _, _ = items[index]

            def load_rgb(path, side):
                with Image.open(path) as image:
                    arr = np.asarray(image.convert("RGB").resize((side, side), Image.BICUBIC), dtype=np.float32) / 255.0
                return torch.from_numpy(arr).permute(2, 0, 1)

            with Image.open(sat) as image:
                height, width = image.height, image.width
            row = int(label[0] / height * 256)
            col = int(label[1] / width * 256)
            return load_rgb(uav, 96), load_rgb(sat, 256), row, col, index

    options = SimpleNamespace(**yaml.safe_load((ROOT / "opts.yaml").read_text(encoding="utf-8")))
    model = make_model(options, pretrain=False)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu")
    if checkpoint.get("epoch") != 60 or checkpoint.get("protocol_sha256") != protocol_sha:
        raise RuntimeError("Checkpoint epoch/protocol identity mismatch")
    model.load_state_dict(checkpoint["model"], strict=True)
    checkpoint_sha = sha256(CHECKPOINT)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    free_bytes, total_bytes = gpu_memory_bytes()
    if free_bytes < 8 * 1024 ** 3:
        raise RuntimeError("GPU 0 has less than 8 GiB free; stopping before inference")
    model.to(device).eval()
    state_before = state_sha(model)
    loader = DataLoader(TileDataset(), batch_size=8, num_workers=2, shuffle=False, pin_memory=False)

    hann = np.outer(np.hanning(34), np.hanning(34))
    hann = hann / hann.sum()
    hann = hann[1:-1, 1:-1]
    if hann.shape != (32, 32):
        raise RuntimeError("Unexpected Hanning kernel shape")
    cv2.setNumThreads(1)
    records = []
    start = time.time()

    with torch.no_grad():
        for uav, satellite, rows, cols, indices in loader:
            prediction, _ = model(uav.to(device, non_blocking=False), uav.to(device, non_blocking=False), satellite.to(device, non_blocking=False))
            raw_maps = prediction.float().detach().cpu().numpy()[:, 0]
            sigmoid_maps = torch.sigmoid(prediction.float()).detach().cpu().numpy()[:, 0]

            for raw, probability, gt_row, gt_col, index in zip(
                raw_maps, sigmoid_maps, rows.tolist(), cols.tolist(), indices.tolist()
            ):
                query, _, sat, _, uav_gps, sat_gps = items[index]
                readouts = {
                    "R0": raw,
                    "R1": probability,
                    "H0": cv2.resize(cv2.filter2D(probability, -1, hann), (256, 256)),
                    "H1": cv2.resize(cv2.filter2D(raw, -1, hann), (256, 256)),
                }
                record = {
                    "index": index,
                    "query": query,
                    "tile": sat.name,
                    "campus": query.split("_")[0],
                    "gt_row": gt_row,
                    "gt_col": gt_col,
                }
                for name, response in readouts.items():
                    pred_row, pred_col = map(int, np.unravel_index(int(response.argmax()), response.shape))
                    pixel_error = float(np.hypot(pred_row - gt_row, pred_col - gt_col))
                    rds = float(np.exp(-10.0 * pixel_error / (256.0 * np.sqrt(2.0))))
                    lon = sat_gps["tl_E"] + (sat_gps["br_E"] - sat_gps["tl_E"]) * pred_col / 256.0
                    lat = sat_gps["tl_N"] + (sat_gps["br_N"] - sat_gps["tl_N"]) * pred_row / 256.0
                    distance_m = float(jwd.Distance(uav_gps["N"], uav_gps["E"], lat, lon))
                    record[name + "_row"] = pred_row
                    record[name + "_col"] = pred_col
                    record[name + "_rds"] = rds
                    record[name + "_distance_m"] = distance_m
                records.append(record)
            if len(records) % 2048 < len(rows):
                print("TILES {} / {}".format(len(records), len(items)), flush=True)

    if len(records) != len(items):
        raise RuntimeError("Inference did not cover the complete validation set")
    state_after = state_sha(model)
    if state_before != state_after:
        raise RuntimeError("Model state changed during inference")

    old_rows = list(csv.DictReader(OLD_PREDICTIONS.open("r", newline="", encoding="utf-8")))
    if len(old_rows) != len(records):
        raise RuntimeError("Archived official Hanning33 output has the wrong row count")
    if any((r["query"], r["tile"]) != (x["query"], x["tile"]) for r, x in zip(old_rows, records)):
        raise RuntimeError("Archived official output ordering differs from this evaluation")
    old_match_count = sum(
        int(r["row"]) == x["H0_row"] and int(r["col"]) == x["H0_col"]
        for r, x in zip(old_rows, records)
    )

    OUT.mkdir(parents=False, exist_ok=False)
    prediction_path = OUT / "ul14_epoch060_R0_R1_H0_H1_predictions.csv"
    with prediction_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    metrics = {name: metric_summary(records, name) for name in ("R0", "R1", "H0", "H1")}
    old_h0_metrics = {
        "tiles": len(old_rows),
        "rds_pct": float(np.mean([float(r["rds"]) for r in old_rows]) * 100.0),
        "ma3m_pct": float(np.mean([float(r["distance_m"]) <= 3.0 for r in old_rows]) * 100.0),
        "ma5m_pct": float(np.mean([float(r["distance_m"]) <= 5.0 for r in old_rows]) * 100.0),
        "ma10m_pct": float(np.mean([float(r["distance_m"]) <= 10.0 for r in old_rows]) * 100.0),
    }
    source_paths = [ROOT / "models/model.py", ROOT / "models/make_model.py", ROOT / "models/SSPTmodel.py", ROOT / "opts.yaml", protocol_path, split_path, JWD_PATH, EASYDICT_PATH, Path(__file__)]
    source_hashes = {str(p): sha256(p) for p in source_paths}
    result = {
        "status": "COMPLETE_FROZEN_READOUT_EVALUATION",
        "dataset": "UL14 SiamUAV_data val_part; four held-out campuses",
        "epoch": 60,
        "tiles": len(records),
        "queries": len(queries),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_sha,
        "protocol_sha256": protocol_sha,
        "source_sha256": source_hashes,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_free_bytes_before": int(free_bytes),
        "gpu_total_bytes": int(total_bytes),
        "batch_size": 8,
        "dataloader_workers": 2,
        "torch_version": torch.__version__,
        "readouts": {
            "R0": "argmax of raw FP32 logits",
            "R1": "argmax after FP32 sigmoid",
            "H0": "FP32 sigmoid, normalized 32x32 Hanning filter, resize to 256x256, argmax",
            "H1": "raw FP32 logits, normalized 32x32 Hanning filter, resize to 256x256, argmax",
        },
        "hanning_kernel_sha256_float64": hashlib.sha256(hann.tobytes()).hexdigest(),
        "metrics_percent": metrics,
        "historical_official_decoder": {
            "definition": "sigmoid Hann33, as used by the archived UL14 official evaluation",
            "prediction_csv_sha256": sha256(OLD_PREDICTIONS),
            "metrics_percent": old_h0_metrics,
            "coordinate_match_vs_paper_H0_hann32": float(old_match_count / len(records) * 100.0),
            "coordinate_matches": old_match_count,
        },
        "model_state_sha256_before": state_before,
        "model_state_sha256_after": state_after,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_calls": 0,
        "checkpoint_unchanged": sha256(CHECKPOINT) == checkpoint_sha,
        "elapsed_seconds": time.time() - start,
        "prediction_csv": prediction_path.name,
        "prediction_csv_sha256": sha256(prediction_path),
        "training_performed": False,
    }
    report_path = OUT / "ul14_epoch060_readout_metrics.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("READOUT_EVAL_DONE " + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
