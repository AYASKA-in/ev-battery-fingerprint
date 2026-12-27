"""Exp 12 (control 3 for A2b): realistic, non-oracle bias correction estimated from TRAINING data only.
Inside each training fold, make a pseudo-late split (training rows below / above the 60th percentile of training mileage), fit the reference
GBDT (same features and hyper-parameters as exp03 with robust validation) on the pseudo-early part and measure its bias on the pseudo-late
part. The correction applied to test rows beyond the training mileage range is R - bias. Compared with R and A2b on the same rows.
Usage: python exp12_trainshift.py <src> <feats> <a2b_oof_file> <split latelife|cross> <seed> <out_json> [<train_src> <train_feats>]"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
src, feats, oof, split, seed, out = sys.argv[1:7]; seed = int(seed)
def load(s, f):
    m = pd.read_csv(f"{s}/meta.csv"); m = m[m.capacity > 0]
    F = pd.read_pickle(f).loc[m.index]; return m.reset_index(drop=True), F.reset_index(drop=True)
meta, F = load(src, feats)
FEATS = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")] + ["mileage"]
F["mileage"] = meta.mileage.values
rng = np.random.default_rng(seed)
def pseudo_bias(m, Fd, tr):
    cut = np.percentile(m.mileage.values[tr], 60)
    e, l = tr[m.mileage.values[tr] < cut], tr[m.mileage.values[tr] >= cut]
    cars = np.unique(m.car.values[e]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
    va = e[np.isin(m.car.values[e], vc)]; fi = e[~np.isin(m.car.values[e], vc)]
    g = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, subsample=0.8, subsample_freq=1, num_leaves=63, min_child_samples=50,
                          colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=-1)
    g.fit(Fd.loc[fi, FEATS], m.capacity.values[fi], eval_set=[(Fd.loc[va, FEATS], m.capacity.values[va])],
          callbacks=[lgb.early_stopping(300, verbose=False)])
    return float(np.mean(g.predict(Fd.loc[l, FEATS]) - m.capacity.values[l]))
D = pd.read_csv(oof); o = D.outside.values.astype(bool); b = np.zeros(len(D)); biases = {}
if split == "latelife":
    for k, (tr, te) in enumerate(GroupKFold(5).split(meta, groups=meta.car.values)):
        cut = np.percentile(meta.mileage.values[tr], 60); tr = tr[meta.mileage.values[tr] < cut]
        biases[k] = pseudo_bias(meta, F, tr); b[D.fold.values == k] = biases[k]
else:
    tmeta, tF = load(sys.argv[7], sys.argv[8]); tF["mileage"] = tmeta.mileage.values
    biases[0] = pseudo_bias(tmeta, tF, np.arange(len(tmeta))); b[:] = biases[0]
p = np.where(o, D.pR - b, D.pR)
r = lambda q: float(np.sqrt(np.mean((q - D.y) ** 2)))
res = {"oof": oof, "pseudo_late_bias_per_fold": biases, "R": r(D.pR), "A2b": r(D.pred), "train_estimated_shift": r(p),
       "bias_R": float((D.pR - D.y).mean()), "bias_A2b": float((D.pred - D.y).mean()), "bias_shift": float((p - D.y).mean())}
json.dump(res, open(out, "w"), indent=1); print(json.dumps(res))
