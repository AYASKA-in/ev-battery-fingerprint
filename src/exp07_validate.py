"""Exp 07: validation suite for the GBDT + fingerprint candidate (protocol section 6, items 2-3 and 8).
Modes:
  curve     learning curve: 25/50/75/100% of training vehicles per fold (3 draws) -> train/val/test RMSE
  hparam    one-at-a-time sensitivity around the default (num_leaves, min_child_samples, learning_rate, colsample)
  resid     residual structure: Spearman(residual, condition features) on held-out vehicles (should be ~0)
  ablate    feature-group ablation: -fingerprint, -mileage, -charge-signal features, fingerprint-only+mileage
All vehicle-disjoint 5-fold with robust validation (20% val vehicles, min 8, patience 300).
Usage: python exp07_validate.py <src> <feats_ctx_pkl> <out_json> --mode curve|hparam|resid|ablate [--seed 0]"""
import argparse, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("feats"); p.add_argument("out")
p.add_argument("--mode", required=True); p.add_argument("--seed", type=int, default=0); a = p.parse_args()
meta = pd.read_csv(f"{a.src}/meta.csv"); meta = meta[meta.capacity > 0]
F = pd.read_pickle(a.feats).loc[meta.index]; meta = meta.reset_index(drop=True); F = F.reset_index(drop=True)
ALL = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")] + ["mileage"]
CTX = [c for c in ALL if c.startswith("ctx_")]; SIG = [c for c in ALL if c not in CTX and c != "mileage"]
y = meta.capacity.values; car = meta.car.values
BASE = dict(num_leaves=63, min_child_samples=50, learning_rate=0.03, colsample_bytree=0.8)
def rmse(u, v): return float(np.sqrt(np.mean((u - v) ** 2)))
def run(feats, hp=None, veh_frac=1.0, draw=0, keep_pred=False):
    hp = {**BASE, **(hp or {})}; rng = np.random.default_rng(a.seed * 100 + draw); out = []; preds = np.full(len(y), np.nan)
    for k, (tr_all, te) in enumerate(GroupKFold(5).split(meta, groups=car)):
        cars = np.unique(car[tr_all]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
        va = tr_all[np.isin(car[tr_all], vc)]; rest = np.setdiff1d(cars, vc)
        keep = rng.choice(rest, max(5, int(round(len(rest) * veh_frac))), replace=False); tr = tr_all[np.isin(car[tr_all], keep)]
        m = lgb.LGBMRegressor(n_estimators=3000, subsample=0.8, subsample_freq=1, random_state=a.seed, verbose=-1, n_jobs=-1, **hp)
        m.fit(F.loc[tr, feats], y[tr], eval_set=[(F.loc[va, feats], y[va])], callbacks=[lgb.early_stopping(300, verbose=False)])
        pt = m.predict(F.loc[te, feats]); preds[te] = pt
        out.append({"train": rmse(m.predict(F.loc[tr, feats]), y[tr]), "val": rmse(m.predict(F.loc[va, feats]), y[va]),
                    "test": rmse(pt, y[te]), "iters": int(m.best_iteration_ or 0)})
    s = {k: [round(float(np.mean([o[k] for o in out])), 4), round(float(np.std([o[k] for o in out])), 4)] for k in ("train", "val", "test", "iters")}
    return (s, preds) if keep_pred else s
res = {"mode": a.mode, "seed": a.seed}
if a.mode == "curve":
    for frac in (0.25, 0.5, 0.75, 1.0):
        res[str(frac)] = [run(ALL, veh_frac=frac, draw=d) for d in range(3 if frac < 1 else 1)]; print(frac, res[str(frac)], flush=True)
elif a.mode == "hparam":
    res["default"] = run(ALL); print("default", res["default"], flush=True)
    for k, vals in {"num_leaves": [15, 31, 127], "min_child_samples": [20, 200, 800], "learning_rate": [0.015, 0.06], "colsample_bytree": [0.5, 1.0]}.items():
        for v in vals:
            res[f"{k}={v}"] = run(ALL, hp={k: v}); print(k, v, res[f"{k}={v}"], flush=True)
elif a.mode == "resid":
    s, pr = run(ALL, keep_pred=True); r = pr - y; res["summary"] = s
    ev = pd.DataFrame({"car": car, "seg": meta.charge_segment.values, "r": r}).join(F[["tmax_mean", "soc_start", "dsoc", "i_abs_mean", "v_mean", "duration"]]).assign(mileage=meta.mileage.values)
    res["spearman_snippet"] = {c: round(float(spearmanr(ev[c], ev.r, nan_policy="omit")[0]), 4) for c in ev.columns if c not in ("car", "seg", "r")}
    e2 = ev.groupby(["car", "seg"]).mean(numeric_only=True)
    res["spearman_event"] = {c: round(float(spearmanr(e2[c], e2.r, nan_policy="omit")[0]), 4) for c in e2.columns if c != "r"}
    w = ev.assign(r_within=ev.r - ev.groupby("car").r.transform("mean"))
    res["spearman_within_vehicle"] = {c: round(float(spearmanr(w[c], w.r_within, nan_policy="omit")[0]), 4) for c in ev.columns if c not in ("car", "seg", "r")}
    print(json.dumps(res), flush=True)
elif a.mode == "ablate":
    for name, feats in {"full": ALL, "minus_fingerprint": [c for c in ALL if c not in CTX], "minus_mileage": [c for c in ALL if c != "mileage"],
                        "minus_signal_feats": CTX + ["mileage"], "fingerprint_only": CTX}.items():
        res[name] = run(feats); print(name, res[name], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
