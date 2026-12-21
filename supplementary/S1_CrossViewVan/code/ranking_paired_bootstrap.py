"""Paired query-cluster bootstrap of the change in model MA@3m contrast."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
keys = ['query_id', 'tile_index']
a = pd.read_csv(root / 'predictions/native_pre.csv')
b = pd.read_csv(root / 'predictions/difference_post.csv')
assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
x = a.merge(b, on=keys, suffixes=('_native', '_difference'), validate='one_to_one')
assert len(x) == len(a) == len(b) == 36784
for col in ['rgb_tensor_sha256', 'hillshade_tensor_sha256', 'satellite_tensor_sha256']:
    assert (x[col+'_native'] == x[col+'_difference']).all(), col
for decoder, col in [('R0', 'raw_MA_3m'), ('H0', 'official_MA_3m')]:
    x[decoder] = x[col+'_native'] - x[col+'_difference']
q = x.groupby('query_id', sort=True)[['R0', 'H0']].mean()
assert len(q) == 3344 and x.groupby('query_id').size().eq(11).all()
values = q.to_numpy(dtype=float)
rng = np.random.default_rng(20261204)
draws = np.empty((10000, 3))
for start in range(0, 10000, 100):
    idx = rng.integers(0, len(values), size=(min(100,10000-start),len(values)))
    means = values[idx].mean(axis=1)*100
    draws[start:start+len(means)] = np.column_stack((means, means[:,1]-means[:,0]))
point = values.mean(axis=0)*100
result = {'unit':'percentage points', 'queries':len(q), 'tiles':len(x), 'replicates':10000, 'random_seed':20261204,
          'contrast':'Native Pre minus Difference Post', 'point':{'R0':point[0], 'H0':point[1], 'H0_minus_R0':point[1]-point[0]},
          'model_metrics_percent':{'Native_Pre':{'R0_MA3':float(x.raw_MA_3m_native.mean()*100),'H0_MA3':float(x.official_MA_3m_native.mean()*100)},
                                   'Difference_Post':{'R0_MA3':float(x.raw_MA_3m_difference.mean()*100),'H0_MA3':float(x.official_MA_3m_difference.mean()*100)}},
          'percentile_95_ci':dict(zip(['R0','H0','H0_minus_R0'],np.quantile(draws,[.025,.975],axis=0).T.tolist())),
          'scope':'query uncertainty for one selected checkpoint per configuration; not training-seed uncertainty'}
out = root / 'ranking_paired_bootstrap.json'
out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
print(json.dumps(result, indent=2))
