"""Exp 13 (idea B): separate true capacity from condition-dependent label bias (pre-registered in RESEARCH_NOTES 01:40).
Per fold, on training vehicles only: backfit y_e = c_i(m_e) + b(z_e) at charge-event level (c_i: per-vehicle decreasing isotonic in mileage;
b: small GBDT on event conditions, centred). Then train the reference GBDT+fingerprint on y (R) and on the de-biased target y - b (B), with the
same robust validation split. Test outputs: R, c_hat (B), raw prediction c_hat + b(z).
Usage: python exp13_debias.py <src> <feats_ctx> <out_prefix> <split vehicle5|latelife> <seed>"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
src, feats, out, split, seed = sys.argv[1:6]; seed = int(seed); rng = np.random.default_rng(seed)
meta = pd.read_csv(f"{src}/meta.csv"); meta = meta[meta.capacity > 0]
F = pd.read_pickle(feats).loc[meta.index]; meta = meta.reset_index(drop=True); F = F.reset_index(drop=True)
FEATS = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")] + ["mileage"]
F["mileage"] = meta.mileage.values
y = meta.capacity.values; car = meta.car.values
ev_key = meta.car.astype(str) + "_" + meta.charge_segment.astype(str)
ev_id, ev_index = np.unique(ev_key.values, return_inverse=True)
E = pd.DataFrame({"ev": ev_index, "car": car, "mil": meta.mileage.values, "y": y, "soc_start": F.soc_start, "soc_end": F.soc_end,
                  "dsoc": F.dsoc, "tmax": F.tmax_mean, "iabs": F.i_abs_mean, "dur": F.duration}).groupby("ev").agg(
    car=("car", "first"), mil=("mil", "mean"), y=("y", "first"), soc_start=("soc_start", "min"), soc_end=("soc_end", "max"),
    dsoc=("dsoc", "mean"), tmax=("tmax", "mean"), iabs=("iabs", "mean"), dur=("dur", "mean"))
Z = ["soc_start", "soc_end", "dsoc", "tmax", "iabs", "dur"]
HP = dict(n_estimators=2000, learning_rate=0.03, subsample=0.8, subsample_freq=1, num_leaves=63, min_child_samples=50, colsample_bytree=0.8,
          reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=-1)

def backfit(ev_tr):
    Et = E.loc[ev_tr].copy(); b = np.zeros(len(Et)); bm = None; mu = 0.0
    for _ in range(3):
        c = np.empty(len(Et))
        for cid, g in Et.assign(r=Et.y.values - b).groupby("car"):
            pos = Et.index.get_indexer(g.index)
            c[pos] = IsotonicRegression(increasing=False).fit_transform(g.mil.values, g.r.values) if len(g) > 1 else g.r.values
        bm = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=seed, verbose=-1, n_jobs=-1)
        bm.fit(Et[Z], Et.y.values - c); raw = bm.predict(Et[Z]); mu = raw.mean(); b = raw - mu
    bfun = lambda ev: bm.predict(E.loc[ev, Z]) - mu
    global bm_pd; bm_pd = lambda X: bm.predict(X) - mu
    return bfun, float(np.std(b)), float(np.std(Et.y.values - c - b))

def fit(tr, va, target):
    m = lgb.LGBMRegressor(**HP); m.fit(F.loc[tr, FEATS], target[tr], eval_set=[(F.loc[va, FEATS], target[va])],
                                     callbacks=[lgb.early_stopping(300, verbose=False)]); return m

rows, info = [], {}
for k, (tr_all, te) in enumerate(GroupKFold(5).split(meta, groups=car)):
    if split == "latelife":
        cut = np.percentile(meta.mileage.values[tr_all], 60)
        tr_all = tr_all[meta.mileage.values[tr_all] < cut]; te = te[meta.mileage.values[te] >= cut]
    cars = np.unique(car[tr_all]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
    va = tr_all[np.isin(car[tr_all], vc)]; tr = tr_all[~np.isin(car[tr_all], vc)]
    bfun, sd_b, sd_noise = backfit(np.unique(ev_index[tr]))
    b_row = np.zeros(len(meta)); idx = np.r_[tr, va, te]; b_row[idx] = bfun(ev_index[idx])
    R = fit(tr, va, y); B = fit(tr, va, y - b_row)
    pR = R.predict(F.loc[te, FEATS]); ch = B.predict(F.loc[te, FEATS])
    rows.append(pd.DataFrame({"idx": te, "fold": k, "car": car[te], "ev": ev_index[te], "mileage": meta.mileage.values[te], "y": y[te],
                              "pR": pR, "c_hat": ch, "b": b_row[te], "pB_raw": ch + b_row[te]}))
    info[k] = {"sd_bias_train": sd_b, "sd_resid_noise_train": sd_noise}
    print("fold", k, {"R": round(float(np.sqrt(np.mean((pR - y[te]) ** 2))), 3), "B_raw": round(float(np.sqrt(np.mean((ch + b_row[te] - y[te]) ** 2))), 3),
                      "sd_b": round(sd_b, 3)}, flush=True)
D = pd.concat(rows, ignore_index=True)

def jitter(col):
    ev = D.groupby(["car", "ev"]).agg(m=("mileage", "mean"), v=(col, "mean")).reset_index().sort_values(["car", "m"])
    d = ev.groupby("car").v.diff().dropna()
    return float(d.abs().median()), float((d > 0.5).mean())
def fused(col, W=5000):
    out_p, out_y = [], []
    for c, g in D.sort_values(["car", "mileage"]).groupby("car"):
        m = g.mileage.values; lo = np.searchsorted(m, m - W, side="right"); cp = np.r_[0, np.cumsum(g[col].values)]; cy = np.r_[0, np.cumsum(g.y.values)]
        hi = np.arange(1, len(m) + 1); out_p.append((cp[hi] - cp[lo]) / (hi - lo)); out_y.append((cy[hi] - cy[lo]) / (hi - lo))
    p, q = np.concatenate(out_p), np.concatenate(out_y); return float(np.sqrt(np.mean((p - q) ** 2)))
r = lambda col: float(np.sqrt(np.mean((D[col] - D.y) ** 2)))
res = {"split": split, "seed": seed, "rmse_raw": {"R": r("pR"), "B_raw": r("pB_raw"), "c_hat_vs_raw": r("c_hat")},
       "jitter_median_abs_step": {"labels": jitter("y")[0], "R": jitter("pR")[0], "c_hat": jitter("c_hat")[0]},
       "share_up_steps_gt_0.5": {"labels": jitter("y")[1], "R": jitter("pR")[1], "c_hat": jitter("c_hat")[1]},
       "fused5000_rmse": {"R": fused("pR"), "B_raw": fused("pB_raw"), "c_hat": fused("c_hat")}, "fold_info": info}
D.to_csv(out + "_oof.csv.gz", index=False, compression="gzip"); json.dump(res, open(out + "_summary.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "fold_info"}))
