"""Evaluate the method on the second dataset (20 BAIC EU500 EVs; d2_build.py), same protocol as EVBattery:
vehicle-disjoint 5-fold (4 vehicles per fold) and late-life (train < 60th pct of training-fold age, test >= on held-out vehicles);
age axis = cumulative charge throughput. Models: LightGBM without fingerprint (B), with fingerprint (R), extrapolating X, and the frozen
one-sided rule (min(R, X) beyond the 99th pct of training age). Validation: 4 training vehicles held out for early stopping.
Usage: python d2_eval.py <d2_dir> <out_json> [seeds]"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from scipy.stats import wilcoxon
d, outj = sys.argv[1], sys.argv[2]; seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "1,2,3").split(",")]
meta = pd.read_csv(f"{d}/meta.csv"); F = pd.read_pickle(f"{d}/feats.pkl")
CTX = [c[4:] for c in F.columns if c.startswith("ctx_") and c != "ctx_n_hist"]
for c in CTX: F["dlt_" + c] = F["ctx_" + c] - F["anc_" + c]
F["mileage"] = meta.mileage.values; y = meta.capacity.values; car = meta.car.values
BASE = [c for c in F.columns if not c.startswith(("ctx_", "anc_", "dlt_")) and c != "mileage"] + ["mileage"]
RF = BASE[:-1] + [c for c in F.columns if c.startswith("ctx_")] + ["mileage"]
PC = ["mileage"] + [c for c in F.columns if c.startswith(("anc_", "dlt_"))]
XF = RF[:-1] + [c for c in PC if c != "mileage"] + ["mileage"]
HP = dict(n_estimators=2000, learning_rate=0.03, subsample=0.8, subsample_freq=1, num_leaves=63, min_child_samples=50, colsample_bytree=0.8,
          reg_lambda=1.0, verbose=-1, n_jobs=-1)
def fit(tr, va, cols, target, seed):
    m = lgb.LGBMRegressor(**HP, random_state=seed)
    m.fit(F.loc[tr, cols], target[tr], eval_set=[(F.loc[va, cols], target[va])], callbacks=[lgb.early_stopping(300, verbose=False)]); return m
def run(split, seed):
    rng = np.random.default_rng(seed); P = []
    for k, (tr_all, te) in enumerate(GroupKFold(5).split(meta, groups=car)):
        if split == "latelife":
            cut = np.percentile(meta.mileage.values[tr_all], 60)
            tr_all = tr_all[meta.mileage.values[tr_all] < cut]; te = te[meta.mileage.values[te] >= cut]
        cars = np.unique(car[tr_all]); vc = rng.choice(cars, 4, replace=False)
        va = tr_all[np.isin(car[tr_all], vc)]; tr = tr_all[~np.isin(car[tr_all], vc)]
        pB = fit(tr, va, BASE, y, seed).predict(F.loc[te, BASE]); pR = fit(tr, va, RF, y, seed).predict(F.loc[te, RF])
        med = F.loc[tr, PC].median(); mu = F.loc[tr, PC].fillna(med).mean(); sd = F.loc[tr, PC].fillna(med).std() + 1e-9
        Z = lambda ix: np.clip(((F.loc[ix, PC].fillna(med) - mu) / sd).values, -3, 3)
        rg = Ridge(alpha=10.0).fit(Z(tr), y[tr]); base = np.zeros(len(F)); ix = np.r_[tr, va, te]; base[ix] = rg.predict(Z(ix))
        pX = fit(tr, va, XF, y - base, seed).predict(F.loc[te, XF]) + base[te]
        ms = np.percentile(meta.mileage.values[tr_all], 99); out = meta.mileage.values[te] > ms
        P.append(pd.DataFrame({"fold": k, "car": car[te], "y": y[te], "B": pB, "R": pR, "X": pX, "rule": np.where(out, np.minimum(pR, pX), pR), "out": out}))
    return pd.concat(P)
res = {}
for split in ("vehicle5", "latelife"):
    for seed in seeds:
        D = run(split, seed); r = {}
        for m in ("B", "R", "X", "rule"):
            e = D[m] - D.y; r[m] = {"rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
                                   "fold_sd": float(D.assign(e2=e ** 2).groupby("fold").e2.mean().pow(.5).std())}
        g = D.assign(eB=(D.B - D.y) ** 2, eR=(D.R - D.y) ** 2, eU=(D.rule - D.y) ** 2).groupby("car")[["eB", "eR", "eU"]].mean() ** .5
        for a, b in (("eB", "eR"), ("eR", "eU")):
            dd = g[b] - g[a]; r[f"{a[1]}->{b[1]}"] = {"vehicles_better": int((dd < 0).sum()), "n": int(len(dd)),
                                                     "wilcoxon_p": float(wilcoxon(dd).pvalue) if (dd.abs() > 1e-12).sum() > 5 else None}
        r["rule_active_share"] = float(D.out.mean()); res[f"{split}_s{seed}"] = r
        print(split, seed, {m: round(r[m]["rmse"], 3) for m in ("B", "R", "X", "rule")}, "bias R/rule", round(r["R"]["bias"], 2), round(r["rule"]["bias"], 2),
              "active", round(r["rule_active_share"], 2), r["B->R"], r["R->U"], flush=True)
json.dump(res, open(outj, "w"), indent=1)
