from pathlib import Path
import json
import pandas as pd

p = Path(__file__).parent
d = pd.read_csv(p/'ground_window_native_pre_predictions.csv')
assert len(d)==36784 and d['official_coordinate_match'].eq(1).all()
d['tile_index'] = d.satellite.str.replace('\\\\','/',regex=False).str.extract(r'/([0-9]+)\.png$').astype(int)
assert d.groupby('tile_index').size().eq(3344).all()
g = d.groupby('tile_index').agg(n=('index','size'), h0_ma3=('official_MA_3m','mean'), ground_ma3=('ground_MA_3m','mean'), h0_error_m=('official_error_m','mean'), ground_error_m=('ground_error_m','mean'), row_kernel_px=('ground_row_width','mean'), col_kernel_px=('ground_col_width','mean'), row_support_m=('ground_row_support_m','mean'), col_support_m=('ground_col_support_m','mean')).reset_index()
g['map_size'] = 3.0 + .2*g.tile_index
g['ma3_delta_pp'] = 100*(g.ground_ma3-g.h0_ma3)
g['h0_ma3'] *= 100
g['ground_ma3'] *= 100
g.to_csv(p/'ground_window_native_pre_by_scale.csv',index=False,float_format='%.6f')
print(g.to_string(index=False))
print(json.dumps({'ground_ma3':float(d.ground_MA_3m.mean()*100),'h0_ma3':float(d.official_MA_3m.mean()*100),'ground_mean_error_m':float(d.ground_error_m.mean()),'h0_mean_error_m':float(d.official_error_m.mean())},indent=2))
