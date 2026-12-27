"""Reliability analysis of saved out-of-fold predictions (no retraining, numpy/pandas only).
Usage: python analyze_oof.py <prefix> [<prefix> ...]   (reads <prefix>_oof.csv.gz and <prefix>_summary.json)
Reports for each run:
  accuracy      RMSE / MAE / MAPE / R2 / bias, per fold mean +- std
  overfitting   train vs val vs test RMSE per fold (gap = test - train)
  per-vehicle   median / p90 / worst vehicle RMSE, spread of per-vehicle bias
  fusion        averaging predictions over a charging event (car, charge_segment) and over 5,000 km windows
  physics       decreasing-isotonic smoothing of each vehicle's fused estimates along mileage (no labels used)
  intervals     CV+ style split-conformal 90% intervals: quantile of |residual| from OTHER folds' vehicles,
                coverage and width on the held-out fold, plus worst-vehicle coverage
  leakage check train/test vehicle overlap must be zero (asserted from fold ids)"""
import json, sys, numpy as np, pandas as pd

def m(y, p):
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))), "mape": float(np.mean(np.abs(e) / y) * 100),
            "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), "bias": float(np.mean(e)), "n": int(len(y))}

def pav_decreasing(v):  # pool-adjacent-violators for a non-increasing fit (equal weights)
    vals, wts = [], []
    for x in v:
        vals.append(x); wts.append(1)
        while len(vals) > 1 and vals[-2] < vals[-1]:
            w = wts[-2] + wts[-1]; vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w; wts[-2] = w; vals.pop(); wts.pop()
    return np.repeat(vals, wts)

def conformal(df, level=0.9):
    cov, wid, per_car = [], [], []
    for k in sorted(df.fold.unique()):
        other = df[df.fold != k]; cur = df[df.fold == k]
        if len(other) == 0: return None
        q = np.quantile(np.abs(other.pred - other.y), level)
        hit = np.abs(cur.pred - cur.y) <= q
        cov.append(hit.mean()); wid.append(2 * q); per_car.extend(hit.groupby(cur.car).mean().tolist())
    return {"coverage": float(np.mean(cov)), "coverage_min_fold": float(np.min(cov)), "width": float(np.mean(wid)),
            "worst_vehicle_coverage": float(np.min(per_car)), "p10_vehicle_coverage": float(np.quantile(per_car, 0.1))}

def adaptive_conformal(df, level=0.9):
    """Normalised split-conformal: a scale model g(x) ~ |residual| is fitted on OTHER folds' vehicles only;
    nonconformity = |res| / g(x); interval = pred +- q * g(x). Gives wider intervals where errors are expected."""
    try: import lightgbm as lgb
    except ImportError: return None
    feats = [c for c in df.columns if c not in ("idx", "fold", "car", "charge_segment", "y", "pred", "mbin")]
    cov, wid, per_car = [], [], []
    for k in sorted(df.fold.unique()):
        oth = df[df.fold != k]; cur = df[df.fold == k]
        folds_o = sorted(oth.fold.unique()); half = set(folds_o[: len(folds_o) // 2])
        A = oth[oth.fold.isin(half)]; B = oth[~oth.fold.isin(half)]           # fit scale on A, calibrate q on B
        g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=200, verbose=-1)
        g.fit(A[feats], np.abs(A.pred - A.y))
        sB = np.maximum(g.predict(B[feats]), 0.05); q = np.quantile(np.abs(B.pred - B.y) / sB, level)
        sC = np.maximum(g.predict(cur[feats]), 0.05)
        hit = np.abs(cur.pred - cur.y) <= q * sC
        cov.append(hit.mean()); wid.append(np.mean(2 * q * sC)); per_car.extend(hit.groupby(cur.car).mean().tolist())
    return {"coverage": float(np.mean(cov)), "coverage_min_fold": float(np.min(cov)), "width": float(np.mean(wid)),
            "worst_vehicle_coverage": float(np.min(per_car)), "p10_vehicle_coverage": float(np.quantile(per_car, 0.1))}

def vehicle_conformal(df, beta=0.9, alpha=0.1, scale_col=None):
    """Two-level (vehicle-as-unit) split conformal. Calibration vehicles come from OTHER folds.
    Score of a vehicle = beta-quantile of its |residuals| (optionally divided by a per-row scale).
    q = (1-alpha) quantile of vehicle scores (finite-sample corrected). Guarantee (exchangeable vehicles):
    >= 1-alpha of new vehicles have >= beta of their readings inside pred +- q*scale."""
    ok_veh, wid, cov_all = [], [], []
    for k in sorted(df.fold.unique()):
        oth = df[df.fold != k]; cur = df[df.fold == k]
        r_o = np.abs(oth.pred - oth.y) / (oth[scale_col] if scale_col else 1)
        sc = r_o.groupby(oth.car).quantile(beta).values; n = len(sc)
        q = np.quantile(sc, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
        half = q * (cur[scale_col] if scale_col else 1)
        hit = np.abs(cur.pred - cur.y) <= half
        vc = hit.groupby(cur.car).mean(); ok_veh.extend((vc >= beta).tolist()); cov_all.append(hit.mean()); wid.append(np.mean(2 * half))
    return {"frac_vehicles_covered_at_beta": float(np.mean(ok_veh)), "row_coverage": float(np.mean(cov_all)), "width": float(np.mean(wid))}

def analyse(prefix):
    df = pd.read_csv(prefix + "_oof.csv.gz"); S = json.load(open(prefix + "_summary.json"))
    out = {"run": prefix.split("/")[-1], "args": {k: S["args"][k] for k in ("model", "split", "loss", "seed", "mileage")}}
    # leakage: each car must appear in exactly one held-out fold
    if S["args"]["split"] != "cross":
        assert (df.groupby("car").fold.nunique() == 1).all(), "car appears in >1 test fold"
    folds = [m(g.y.values, g.pred.values) for _, g in df.groupby("fold")]
    out["snippet"] = {k: [round(np.mean([f[k] for f in folds]), 4), round(np.std([f[k] for f in folds]), 4)] for k in ("rmse", "mae", "mape", "r2", "bias")}
    fs = S["folds"].values()
    out["overfit"] = {"train": round(np.mean([f["train_rmse"] for f in fs]), 4), "val": round(np.mean([f["val_rmse"] for f in fs]), 4),
                      "test": round(np.mean([f["test_rmse"] for f in fs]), 4)}
    out["overfit"]["gap_test_minus_train"] = round(out["overfit"]["test"] - out["overfit"]["train"], 4)
    pv = df.groupby("car").apply(lambda g: pd.Series({"rmse": np.sqrt(np.mean((g.pred - g.y) ** 2)), "bias": np.mean(g.pred - g.y)}), include_groups=False)
    out["per_vehicle"] = {"median_rmse": round(pv.rmse.median(), 4), "p90_rmse": round(pv.rmse.quantile(0.9), 4),
                          "worst_rmse": round(pv.rmse.max(), 4), "bias_std": round(pv.bias.std(), 4)}
    seg = df.groupby(["fold", "car", "charge_segment"]).agg(y=("y", "mean"), pred=("pred", "mean"), mileage=("mileage", "mean")).reset_index()
    out["fused_charge_event"] = {k: round(v, 4) for k, v in m(seg.y.values, seg.pred.values).items()}
    df["mbin"] = (df.mileage // 5000).astype(int)
    win = df.groupby(["fold", "car", "mbin"]).agg(y=("y", "mean"), pred=("pred", "mean")).reset_index()
    out["fused_5000km"] = {k: round(v, 4) for k, v in m(win.y.values, win.pred.values).items()}
    seg = seg.sort_values(["car", "mileage"])
    seg["pred_iso"] = seg.groupby("car").pred.transform(lambda s: pav_decreasing(s.values))
    out["fused_event_isotonic"] = {k: round(v, 4) for k, v in m(seg.y.values, seg.pred_iso.values).items()}
    if S["args"]["split"] != "cross":
        out["conformal90_snippet"] = {k: round(v, 4) for k, v in conformal(df).items()}
        out["conformal90_event"] = {k: round(v, 4) for k, v in conformal(seg).items()}
        segi = seg.assign(pred=seg.pred_iso)
        out["conformal90_event_isotonic"] = {k: round(v, 4) for k, v in conformal(segi).items()}
        out["vehicle_conformal_90_90_snippet"] = {k: round(v, 4) for k, v in vehicle_conformal(df).items()}
        out["vehicle_conformal_90_90_event"] = {k: round(v, 4) for k, v in vehicle_conformal(seg).items()}
        w5 = df.groupby(["fold", "car", "mbin"]).agg(y=("y", "mean"), pred=("pred", "mean")).reset_index()
        out["vehicle_conformal_90_90_5000km"] = {k: round(v, 4) for k, v in vehicle_conformal(w5).items()}
        ac = adaptive_conformal(df.drop(columns=["mbin"]))
        if ac: out["adaptive_conformal90_snippet"] = {k: round(v, 4) for k, v in ac.items()}
    return out

if __name__ == "__main__":
    res = [analyse(p) for p in sys.argv[1:]]
    for r in res: print(json.dumps(r))
