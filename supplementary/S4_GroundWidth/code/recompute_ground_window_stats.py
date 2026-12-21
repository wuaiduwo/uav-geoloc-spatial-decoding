"""Recreate paired by-scale and overall summaries from sanitized tile CSV."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "predictions/native_pre_ground_width_predictions.csv"
OUT = HERE / "analysis"
OUT.mkdir(exist_ok=True)
x = pd.read_csv(DATA)
assert len(x)==36784 and x.query_id.nunique()==3344
assert x.groupby("query_id").size().eq(11).all()
assert x.groupby("tile_index").size().eq(3344).all()
seed, reps = 20261204, 10000
rng = np.random.default_rng(seed)
by = []
for t in range(11):
    z=x[x.tile_index.eq(t)].set_index("query_id").sort_index()
    h=z.H0_MA_3m.to_numpy(float); g=z.ground_MA_3m.to_numpy(float)
    he=z.H0_error_m.to_numpy(float); ge=z.ground_error_m.to_numpy(float)
    boot=np.empty((reps,4))
    for start in range(0,reps,100):
        n=min(100,reps-start); ix=rng.integers(0,len(h),size=(n,len(h)))
        boot[start:start+n]=np.column_stack((h[ix].mean(1)*100,g[ix].mean(1)*100,(g[ix]-h[ix]).mean(1)*100,(ge[ix]-he[ix]).mean(1)))
    by.append({"tile_index":t,"map_size":3+.2*t,"queries":len(h),
      "H0_MA3_percent":h.mean()*100,"H0_MA3_CI_low":np.quantile(boot[:,0],.025),"H0_MA3_CI_high":np.quantile(boot[:,0],.975),
      "ground50m_MA3_percent":g.mean()*100,"ground50m_MA3_CI_low":np.quantile(boot[:,1],.025),"ground50m_MA3_CI_high":np.quantile(boot[:,1],.975),
      "ground_minus_H0_MA3_pp":(g-h).mean()*100,"MA3_delta_CI_low_pp":np.quantile(boot[:,2],.025),"MA3_delta_CI_high_pp":np.quantile(boot[:,2],.975),
      "H0_mean_error_m":he.mean(),"ground50m_mean_error_m":ge.mean(),"ground_minus_H0_mean_error_m":(ge-he).mean(),
      "mean_error_delta_CI_low_m":np.quantile(boot[:,3],.025),"mean_error_delta_CI_high_m":np.quantile(boot[:,3],.975),
      "mean_kernel_rows_px":z.ground_kernel_rows_px.mean(),"mean_kernel_cols_px":z.ground_kernel_cols_px.mean(),
      "mean_row_support_m":z.ground_row_support_m.mean(),"mean_col_support_m":z.ground_col_support_m.mean()})
pd.DataFrame(by).to_csv(OUT/"native_pre_ground_width_by_scale.csv",index=False,float_format="%.6f")

wide=x.pivot(index="query_id",columns="tile_index",values=["H0_MA_3m","ground_MA_3m","H0_error_m","ground_error_m"])
hm=np.column_stack([wide[("H0_MA_3m",t)].to_numpy(float) for t in range(11)])
gm=np.column_stack([wide[("ground_MA_3m",t)].to_numpy(float) for t in range(11)])
he=np.column_stack([wide[("H0_error_m",t)].to_numpy(float) for t in range(11)])
ge=np.column_stack([wide[("ground_error_m",t)].to_numpy(float) for t in range(11)])
b=np.empty((reps,6))
for start in range(0,reps,100):
    n=min(100,reps-start); ix=rng.integers(0,len(hm),size=(n,len(hm)))
    h0=hm[ix].mean((1,2))*100; g=gm[ix].mean((1,2))*100
    h0e=he[ix].mean((1,2)); ge_=ge[ix].mean((1,2))
    b[start:start+n]=np.column_stack((h0,g,g-h0,h0e,ge_,ge_-h0e))
names=["H0_MA3_percent","ground50m_MA3_percent","ground_minus_H0_MA3_pp","H0_mean_error_m","ground50m_mean_error_m","ground_minus_H0_mean_error_m"]
ci={k:[float(np.quantile(b[:,i],.025)),float(np.quantile(b[:,i],.975))] for i,k in enumerate(names)}
result={"queries":3344,"tiles":36784,"bootstrap_unit":"query, retaining all 11 scales","replicates":reps,"seed":seed,
 "overall_point_estimates":{"H0_MA3_percent":float(x.H0_MA_3m.mean()*100),"ground50m_MA3_percent":float(x.ground_MA_3m.mean()*100),"ground_minus_H0_MA3_pp":float((x.ground_MA_3m-x.H0_MA_3m).mean()*100),"H0_mean_error_m":float(x.H0_error_m.mean()),"ground50m_mean_error_m":float(x.ground_error_m.mean()),"ground_minus_H0_mean_error_m":float((x.ground_error_m-x.H0_error_m).mean())},
 "overall_bootstrap_95_ci":ci,"scope":"one selected Native Pre checkpoint; query-sampling uncertainty only"}
(OUT/"native_pre_ground_width_result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
print(json.dumps(result,indent=2))
