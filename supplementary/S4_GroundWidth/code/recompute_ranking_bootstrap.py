"""Recreate the paired R0/H0 Native Pre minus Difference Post contrast."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parents[1]
keys=['query_id','tile_index']
a=pd.read_csv(HERE/'predictions/native_pre_readout_predictions.csv')
b=pd.read_csv(HERE/'predictions/difference_post_readout_predictions.csv')
assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
x=a.merge(b,on=keys,suffixes=('_native','_difference'),validate='one_to_one')
assert len(x)==36784 and x.groupby('query_id').size().eq(11).all()
for c in ['rgb_tensor_sha256','hillshade_tensor_sha256','satellite_tensor_sha256']:
    assert x[c+'_native'].eq(x[c+'_difference']).all(),c
for d,c in [('R0','raw_MA_3m'),('H0','official_MA_3m')]:
    x[d]=x[c+'_native']-x[c+'_difference']
q=x.groupby('query_id',sort=True)[['R0','H0']].mean()
v=q.to_numpy(float); rng=np.random.default_rng(20261204); reps=10000
boot=np.empty((reps,3))
for start in range(0,reps,100):
    n=min(100,reps-start); ix=rng.integers(0,len(v),size=(n,len(v)))
    z=v[ix].mean(1)*100; boot[start:start+n]=np.column_stack((z,z[:,1]-z[:,0]))
p=v.mean(0)*100
result={'unit':'percentage points','queries':len(q),'tiles':len(x),'replicates':reps,'random_seed':20261204,
 'contrast':'Native Pre minus Difference Post','point':{'R0':p[0],'H0':p[1],'H0_minus_R0':p[1]-p[0]},
 'model_metrics_percent':{'Native_Pre':{'R0_MA3':float(x.raw_MA_3m_native.mean()*100),'H0_MA3':float(x.official_MA_3m_native.mean()*100)},
                          'Difference_Post':{'R0_MA3':float(x.raw_MA_3m_difference.mean()*100),'H0_MA3':float(x.official_MA_3m_difference.mean()*100)}},
 'percentile_95_ci':dict(zip(['R0','H0','H0_minus_R0'],np.quantile(boot,[.025,.975],axis=0).T.tolist())),
 'scope':'query uncertainty for one selected checkpoint per configuration; not training-seed variability'}
(HERE/'analysis/ranking_paired_bootstrap.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result,indent=2))
