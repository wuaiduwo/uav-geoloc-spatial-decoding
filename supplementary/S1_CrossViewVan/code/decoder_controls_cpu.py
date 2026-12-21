"""CPU diagnostics for fixed decoders, using synthetic or frozen saved maps.

This file has no model/checkpoint import or GPU entry point. The four real cases
are the already-frozen Figure 3 cases, not a new validation sample.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import math
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT.parent / "CrossViewVan_IJRS_Evidence_Completion"
BUNDLE = EVIDENCE / "figure3_assets.zip"
EXPECTED_BUNDLE_SHA = "965e97ef6b2757e5913e4af46e855720b11e99de123344693c5baf5d3d93ade5"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(name, data):
    (ROOT/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def hanning_kernel(width=32):
    # Preserve the exact archived recipe, including endpoint removal.
    k = np.outer(np.hanning(width+2), np.hanning(width+2))
    k /= k.sum()
    return k[1:-1, 1:-1]


def spatial_moment(k):
    y, x = np.indices(k.shape, dtype=np.float64)
    mass = k.sum()
    cy, cx = float((y*k).sum()/mass), float((x*k).sum()/mass)
    return {"center_y": cy, "center_x": cx,
            "variance_y": float(((y-cy)**2*k).sum()/mass),
            "variance_x": float(((x-cx)**2*k).sum()/mass)}


def build_kernels():
    hann = hanning_kernel(32)
    coords = np.arange(32, dtype=np.float64)-15.5
    target = spatial_moment(hann)["variance_x"]
    # Analytic moment matching of a discrete kernel, never GT optimization.
    low, high = .05, 1000.
    for _ in range(100):
        sigma = (low+high)/2
        g = np.exp(-.5*(coords/sigma)**2); g /= g.sum()
        if float((coords**2*g).sum()) < target:
            low = sigma
        else:
            high = sigma
    sigma = (low+high)/2
    g = np.exp(-.5*(coords/sigma)**2); g /= g.sum()
    gaussian = np.outer(g, g)
    # Same 32x32 support/half-integer center. The nearest *even* box width is
    # chosen by kernel variance only; its discrete mismatch is reported.
    box_width = min(range(2, 33, 2), key=lambda n: abs((n*n-1)/12-target))
    u = np.zeros(32, dtype=np.float64)
    start = (32-box_width)//2
    u[start:start+box_width] = 1/box_width
    box = np.outer(u, u)
    kernels = {"H0_hann_probability": hann, "G0_gaussian_probability": gaussian,
               "B0_box_probability": box}
    spec = {
        "version": "decoder-controls-offline-v1",
        "status": "FIXED_WITHOUT_GT_TUNING",
        "width": 32, "output_shape": [256, 256],
        "filter": "cv2.filter2D, ddepth=-1, anchor=(-1,-1), delta=0, borderType=cv2.BORDER_DEFAULT",
        "official_resize": "cv2.resize(filtered, (256,256)); current maps already 256x256",
        "gaussian_sigma_px": sigma, "box_nonzero_width": box_width,
        "parameter_choice": "match Hann spatial second moment; box nearest even width, report mismatch",
        "kernels": {}, "GT_used_for_decoder_parameters": False,
        "GPU_authorized_by_this_file": False,
    }
    for name, k in kernels.items():
        moments = spatial_moment(k)
        spec["kernels"][name] = {"sum": float(k.sum()), "shape": list(k.shape),
            **moments, "variance_relative_error_vs_hann": moments["variance_x"]/target-1,
            "float64_bytes_sha256": digest(k.tobytes())}
    return kernels, spec


def peak(a):
    return tuple(int(v) for v in np.unravel_index(np.argmax(a), a.shape))


def apply_filter(a, kernel):
    return cv2.resize(cv2.filter2D(a, -1, kernel), (256, 256))


def sigmoid(a):
    a = np.asarray(a)
    return 1/(1+np.exp(-a))


def synthetic_checks(kernels, spec):
    checks = []
    def record(name, passed, details):
        checks.append({"check": name, "passed": bool(passed), **details})
        if not passed:
            raise RuntimeError(name+": "+str(details))
    rng = np.random.default_rng(20261025)
    a = rng.uniform(-5, 5, (256, 256)).astype(np.float64)
    record("moderate_logits_monotone_argmax", peak(a)==peak(sigmoid(a)),
           {"raw": peak(a), "sigmoid": peak(sigmoid(a))})
    saturated = np.full((256,256), -6, np.float32)
    saturated[30,30], saturated[80,80] = 17., 100.
    saturated_p = sigmoid(saturated)
    record("FP32_sigmoid_saturation_counterexample", peak(saturated)!=peak(saturated_p),
           {"raw": peak(saturated), "sigmoid": peak(saturated_p),
            "sigmoid_peak_ties": int((saturated_p==saturated_p.max()).sum()),
            "meaning": "possible numerical tie, not evidence that archived model maps saturate"})
    record("normalized_kernels", all(abs(k.sum()-1)<1e-12 for k in kernels.values()), {})
    record("gaussian_second_moment_match", abs(spec["kernels"]["G0_gaussian_probability"]["variance_relative_error_vs_hann"])<1e-12,
           {"sigma": spec["gaussian_sigma_px"]})
    image = rng.normal(size=(256,256)).astype(np.float32)
    record("same_size_resize_identity", np.array_equal(image, cv2.resize(image,(256,256))), {})
    impulse = np.zeros((256,256), np.float64); impulse[128,128] = 1
    moment_checks = []
    for width in (31,32,33):
        filtered = cv2.filter2D(impulse,-1,hanning_kernel(width))
        yy,xx = np.indices(filtered.shape)
        cy,cx = float((yy*filtered).sum()/filtered.sum()),float((xx*filtered).sum()/filtered.sum())
        expected = 128.5 if width==32 else 128.
        moment_checks.append({"kernel_width": width, "impulse_output_centroid_yx": [cy,cx],
                              "argmax_yx": peak(filtered), "expected_centroid": expected})
        record(f"impulse_anchor_moment_width_{width}", max(abs(cy-expected),abs(cx-expected))<1e-8,
               moment_checks[-1])
    conflict = np.full((256,256), -6, np.float32)
    conflict[60,60] = 100.; conflict[179:182,179:182] = 3.
    lp = peak(apply_filter(conflict,kernels["H0_hann_probability"]))
    pp = peak(apply_filter(sigmoid(conflict),kernels["H0_hann_probability"]))
    record("logit_vs_probability_smoothing_noncommutativity", lp!=pp,
           {"logit_smoothed_argmax": lp, "probability_smoothed_argmax": pp,
            "meaning": "nonlinear saturation can change peak choice; no GT correctness asserted"})
    boundary = np.zeros((256,256),np.float32); boundary[1,1]=1
    reflected = cv2.filter2D(boundary,-1,kernels["H0_hann_probability"])
    zeroed = cv2.filter2D(boundary,-1,kernels["H0_hann_probability"],borderType=cv2.BORDER_CONSTANT)
    record("boundary_extrapolation_changes_response", np.isfinite(reflected).all() and np.max(np.abs(reflected-zeroed))>0,
           {"max_abs_response_difference": float(np.max(np.abs(reflected-zeroed))),
            "meaning": "implementation sensitivity, not a measured dataset error"})
    write_json("cpu_decoder_checks.json", {"status": "PASS", "checks": checks,
        "numpy": np.__version__, "opencv": cv2.__version__, "model_forwards":0,
        "scope":"synthetic CPU arrays; not benchmark evidence"})


def distance(lata, loga, latb, logb):
    # Same operations and Earth radius as archived tools/JWD_M.py::Distance.
    lat_a, lat_b = lata*math.pi/180, latb*math.pi/180
    a, b = lat_a-lat_b, loga*math.pi/180-logb*math.pi/180
    dis = 2*math.asin(math.sqrt(math.pow(math.sin(a/2),2)+
                    math.cos(lat_a)*math.cos(lat_b)*math.pow(math.sin(b/2),2)))
    return 6378.137*dis*1000


def error_m(yx, side):
    geo, gps = side["satellite_geo"], side["gps_reference"]
    lat = geo["tl_N"]-(geo["tl_N"]-geo["br_N"])*yx[0]/256
    lon = geo["tl_E"]+(geo["br_E"]-geo["tl_E"])*yx[1]/256
    return distance(gps["lat"],gps["lon"],lat,lon)


def four_case_checks(kernels):
    bundle_bytes = BUNDLE.read_bytes()
    if digest(bundle_bytes)!=EXPECTED_BUNDLE_SHA:
        raise RuntimeError("Frozen Figure 3 archive identity mismatch")
    rows, replay = [], []
    with zipfile.ZipFile(io.BytesIO(bundle_bytes)) as z:
        manifest = json.loads(z.read("bundle_manifest.json"))
        assert len(manifest["cases"])==4
        file_sha = {x["member"]:x["sha256"] for x in manifest["files"]}
        for case in manifest["cases"]:
            for model in ("native_pre","native_post"):
                info = case["models"][model]; side = info["sidecar"]
                payload = z.read(info["npz_member"])
                if digest(payload)!=file_sha[info["npz_member"]]:
                    raise RuntimeError("Frozen case NPZ mismatch")
                with np.load(io.BytesIO(payload),allow_pickle=False) as saved:
                    logits, prob, official = saved["raw_logits"], saved["sigmoid"], saved["official"]
                    assert logits.shape==prob.shape==official.shape==(256,256)
                    assert all(np.isfinite(t).all() for t in (logits,prob,official))
                    h0 = apply_filter(prob,kernels["H0_hann_probability"])
                    saved_yx = tuple(side["official_prediction_yx"])
                    recovered = peak(h0)==peak(official)==saved_yx
                    geo_delta = abs(error_m(saved_yx,side)-side["official_distance_m"])
                    if not recovered or geo_delta>1e-8:
                        raise RuntimeError(f"Native replay/metric identity failed: {case['case']}/{model}")
                    replay.append({"case":case["case"],"model":model,"official_argmax_match":recovered,
                                   "max_abs_map_difference":float(np.max(np.abs(h0-official))),
                                   "geographic_error_replay_abs_difference_m":geo_delta,
                                   "sigmoid_peak_ties":int((prob==prob.max()).sum()),
                                   "max_raw_logit":float(logits.max()),
                                   "saved_sigmoid_used":True})
                    maps = {"R0_raw_argmax":logits,"R1_saved_sigmoid_argmax":prob,
                            "H0_hann_probability":h0,
                            "H1_hann_logits":apply_filter(logits,kernels["H0_hann_probability"]),
                            "G0_gaussian_probability":apply_filter(prob,kernels["G0_gaussian_probability"]),
                            "B0_box_probability":apply_filter(prob,kernels["B0_box_probability"])}
                    for name, output in maps.items():
                        yx = peak(output); err = error_m(yx,side)
                        rows.append({"case":case["case"],"query_id":case["query_id"],
                            "original_index":side["original_index"],"model":model,"decoder":name,
                            "pred_row":yx[0],"pred_col":yx[1],"error_m":err,
                            "MA_3m":int(err<=3),"MA_5m":int(err<=5),"MA_10m":int(err<=10),
                            "scope":"frozen four selected queries, one tile/query/model; exploratory only"})
    with (ROOT/"four_case_controls.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write_json("four_case_replay_checks.json", {"status":"PASS","source_zip_sha256":EXPECTED_BUNDLE_SHA,
        "queries":4,"models":2,"saved_maps":len(replay),"decoder_rows":len(rows),"checks":replay,
        "local_runtime":{"opencv":cv2.__version__,"numpy":np.__version__},
        "native_runtime":{"opencv":"4.7.0","numpy":"1.22.0","torch":"1.10.1"},
        "runtime_difference_disclosed":True,"scope":"saved-map CPU analysis; not native new inference or full-set evidence",
        "model_forwards":0,"GPU_access":False,"checkpoint_access":False})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--synthetic",action="store_true")
    parser.add_argument("--four-cases",action="store_true")
    args=parser.parse_args()
    if not args.synthetic and not args.four_cases:
        print(json.dumps({"execution":"NOT_STARTED","GPU_entry_point":False,
            "commands":["--synthetic","--four-cases"],"real_model_forward":False}))
        return
    kernels,spec=build_kernels(); write_json("decoder_controls_spec.json",spec)
    if args.synthetic: synthetic_checks(kernels,spec)
    if args.four_cases: four_case_checks(kernels)
    print(json.dumps({"status":"PASS","synthetic":args.synthetic,"four_saved_cases":args.four_cases,
                      "model_forwards":0,"optimizer_steps":0,"GPU_access":False}))


if __name__=="__main__":
    main()
