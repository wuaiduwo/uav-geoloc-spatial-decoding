from pathlib import Path
p = Path(__file__).parent
src = (p/'supplementary/S1_CrossViewVan/code/full_decoder_controls.py').read_text(encoding='utf8')
src = src.replace('for p in out.parent.rglob("*")', 'for p in out.rglob("*")')
src = src.replace('fields += ["sigmoid_peak_ties", "max_raw_logit"]', 'fields += ["sigmoid_peak_ties", "max_raw_logit", "ground_row_width", "ground_col_width", "ground_row", "ground_col", "ground_error_m", "ground_MA_3m", "ground_row_support_m", "ground_col_support_m"]')
anchor = '                re = error_m(raw_r, raw_c); fe = error_m(final_r, final_c)'
inject = '''                # 50 m rectangular support, chosen before observing outcomes.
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
''' + anchor
assert anchor in src
src=src.replace(anchor,inject)
src=src.replace('"max_raw_logit":float(raw_map.max())}', '"max_raw_logit":float(raw_map.max()), "ground_row_width":nr, "ground_col_width":nc, "ground_row":gr, "ground_col":gc, "ground_error_m":ground_error, "ground_MA_3m":int(ground_error<=3), "ground_row_support_m":nr*row_spacing, "ground_col_support_m":nc*col_spacing}')
(p/'ground_window_eval.py').write_text(src,encoding='utf8')
