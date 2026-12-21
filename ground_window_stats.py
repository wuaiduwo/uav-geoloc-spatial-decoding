"""Sanitize predictions and produce paired query-cluster scale summaries."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "ground_window_native_pre_predictions.csv"
BASE = ROOT / "supplementary/S1_CrossViewVan/predictions/native_pre.csv"
OUT = ROOT / "supplementary/S4_GroundWidth"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261204)
reps = 10000

raw = pd.read_csv(RAW, encoding="utf-8-sig")
base = pd.read_csv(BASE)
assert len(raw) == len(base) == 36784
assert raw["index"].to_numpy().tolist() == list(range(36784))
assert raw["official_coordinate_match"].eq(1).all()
assert np.array_equal(raw["official_pred_row"], base["official_pred_row"])
assert np.array_equal(raw["official_pred_col"], base["official_pred_col"])
assert np.array_equal(raw["raw_pred_row"], base["raw_pred_row"])
assert np.array_equal(raw["raw_pred_col"], base["raw_pred_col"])

tile = base[["query_id", "tile_index"]].copy()
tile["map_size"] = 3.0 + .2 * tile["tile_index"]
cols = {
    "H0_row": raw["official_pred_row"], "H0_col": raw["official_pred_col"],
    "H0_error_m": raw["official_error_m"], "H0_RDS": raw["official_RDS"],
    "H0_MA_3m": raw["official_MA_3m"], "H0_MA_5m": raw["official_MA_5m"],
    "H0_MA_10m": raw["official_MA_10m"], "ground_kernel_rows_px": raw["ground_row_width"],
    "ground_kernel_cols_px": raw["ground_col_width"], "ground_row_support_m": raw["ground_row_support_m"],
    "ground_col_support_m": raw["ground_col_support_m"], "ground_row": raw["ground_row"],
    "ground_col": raw["ground_col"], "ground_error_m": raw["ground_error_m"],
    "ground_MA_3m": raw["ground_MA_3m"], "rgb_tensor_sha256": base["rgb_tensor_sha256"],
    "hillshade_tensor_sha256": base["hillshade_tensor_sha256"], "satellite_tensor_sha256": base["satellite_tensor_sha256"]
}
for k, v in cols.items(): tile[k] = v
tile["MA3_delta_pp_ground_minus_H0"] = 100 * (tile["ground_MA_3m"] - tile["H0_MA_3m"])
tile.to_csv(OUT / "native_pre_ground_width_predictions.csv", index=False, float_format="%.8f")

wide = tile.pivot(index="query_id", columns="tile_index", values=["H0_MA_3m", "ground_MA_3m", "H0_error_m", "ground_error_m"])
assert wide.shape == (3344, 44)
rows = []
for t in range(11):
    h = wide[("H0_MA_3m", t)].to_numpy(float)
    g = wide[("ground_MA_3m", t)].to_numpy(float)
    he = wide[("H0_error_m", t)].to_numpy(float)
    ge = wide[("ground_error_m", t)].to_numpy(float)
    boots = np.empty((reps, 4), dtype=float)
    for start in range(0, reps, 100):
        n = min(100, reps-start)
        ix = rng.integers(0, len(h), size=(n, len(h)))
        boots[start:start+n, 0] = h[ix].mean(axis=1)*100
        boots[start:start+n, 1] = g[ix].mean(axis=1)*100
        boots[start:start+n, 2] = (g[ix]-h[ix]).mean(axis=1)*100
        boots[start:start+n, 3] = (ge[ix]-he[ix]).mean(axis=1)
    nr = tile.loc[tile.tile_index.eq(t), "ground_kernel_rows_px"].mean()
    nc = tile.loc[tile.tile_index.eq(t), "ground_kernel_cols_px"].mean()
    rs = tile.loc[tile.tile_index.eq(t), "ground_row_support_m"].mean()
    cs = tile.loc[tile.tile_index.eq(t), "ground_col_support_m"].mean()
    rows.append({
        "tile_index": t, "map_size": 3.0+.2*t, "queries":len(h),
        "H0_MA3_percent":h.mean()*100, "H0_MA3_CI_low":np.quantile(boots[:,0],.025), "H0_MA3_CI_high":np.quantile(boots[:,0],.975),
        "ground50m_MA3_percent":g.mean()*100, "ground50m_MA3_CI_low":np.quantile(boots[:,1],.025), "ground50m_MA3_CI_high":np.quantile(boots[:,1],.975),
        "ground_minus_H0_MA3_pp":(g-h).mean()*100, "MA3_delta_CI_low_pp":np.quantile(boots[:,2],.025), "MA3_delta_CI_high_pp":np.quantile(boots[:,2],.975),
        "H0_mean_error_m":he.mean(), "ground50m_mean_error_m":ge.mean(), "ground_minus_H0_mean_error_m":(ge-he).mean(),
        "mean_error_delta_CI_low_m":np.quantile(boots[:,3],.025), "mean_error_delta_CI_high_m":np.quantile(boots[:,3],.975),
        "mean_kernel_rows_px":nr,"mean_kernel_cols_px":nc,"mean_row_support_m":rs,"mean_col_support_m":cs
    })
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "native_pre_ground_width_by_scale.csv", index=False, float_format="%.6f")
overall = {
    "model":"Native Pre selected checkpoint", "queries":3344,"tiles":36784,"bootstrap_replicates":reps,
    "bootstrap_unit":"query; all 11 tiles retained together", "bootstrap_seed":20261204,
    "H0_MA3_percent":float(tile.H0_MA_3m.mean()*100),"ground50m_MA3_percent":float(tile.ground_MA_3m.mean()*100),
    "ground_minus_H0_MA3_pp":float(tile.MA3_delta_pp_ground_minus_H0.mean()),
    "H0_mean_error_m":float(tile.H0_error_m.mean()),"ground50m_mean_error_m":float(tile.ground_error_m.mean()),
    "ground_minus_H0_mean_error_m":float((tile.ground_error_m-tile.H0_error_m).mean()),
    "full_set_H0_coordinate_match":bool(raw.official_coordinate_match.eq(1).all()),
    "checkpoint_sha256":"0fb7c3c64400702c56a1f03f8b1c8d7e4d1e23c918f75682ddc54a5e8638e038",
    "source_run_result_sha256":None,
    "window":"normalized separable Hann window, variable even kernel widths nearest to 50 m in row/column ground spacing; same sigmoid response as H0",
    "scale_definition":"tile_index 0-10 mapped to map_size 3.0-5.0 at 0.2 increments"
}
hm = np.column_stack([wide[("H0_MA_3m", t)].to_numpy(float) for t in range(11)])
gm = np.column_stack([wide[("ground_MA_3m", t)].to_numpy(float) for t in range(11)])
he = np.column_stack([wide[("H0_error_m", t)].to_numpy(float) for t in range(11)])
ge = np.column_stack([wide[("ground_error_m", t)].to_numpy(float) for t in range(11)])
overall_boot = np.empty((reps, 6), dtype=float)
for start in range(0, reps, 100):
    n = min(100, reps-start)
    ix = rng.integers(0, len(hm), size=(n, len(hm)))
    h0b, gdb = hm[ix].mean(axis=(1,2))*100, gm[ix].mean(axis=(1,2))*100
    h0e, gde = he[ix].mean(axis=(1,2)), ge[ix].mean(axis=(1,2))
    overall_boot[start:start+n] = np.column_stack((h0b,gdb,gdb-h0b,h0e,gde,gde-h0e))
overall["overall_bootstrap_95_ci"] = {
    name:[float(np.quantile(overall_boot[:,i],.025)),float(np.quantile(overall_boot[:,i],.975))]
    for i,name in enumerate(["H0_MA3_percent","ground50m_MA3_percent","ground_minus_H0_MA3_pp","H0_mean_error_m","ground50m_mean_error_m","ground_minus_H0_mean_error_m"])
}
(OUT / "native_pre_ground_width_result.json").write_text(json.dumps(overall,indent=2)+"\n",encoding="utf-8")
print(summary.to_string(index=False))
print(json.dumps(overall,indent=2))
