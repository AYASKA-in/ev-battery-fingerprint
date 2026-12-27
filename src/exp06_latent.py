"""Exp 06: learning from noisy fleet labels via latent monotone per-vehicle capacity trajectories (co-denoising).
Training vehicles only: alternate (1) fit GBDT on current targets; (2) for every TRAINING vehicle, re-estimate a latent
capacity trajectory over its charge events as a decreasing-isotonic fit (in mileage) of a blend
  lam * event-mean label + (1-lam) * out-of-vehicle model prediction   (predictions from an inner vehicle-CV so a
  vehicle's own labels never feed its own prediction); new targets = latent trajectory value of each snippet's event.
Test vehicles are untouched; evaluation uses their RAW labels, vehicle-disjoint 5-fold (same folds as exp03).
Usage: python exp06_latent.py <src> <feats_pkl> <out_prefix> [--iters 2] [--lam 0.5] [--seed 0] [--robust 1]"""
import argparse, json, os, sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_oof import pav_decreasing
p = argparse.ArgumentParser(); p.add_argument("src"); p.add_argument("feats"); p.add_argument("out")
p.add_argument("--iters", type=int, default=2); p.add_argument("--lam", type=float, default=0.5)
p.add_argument("--seed", type=int, default=0); p.add_argument("--robust", type=int, default=1)
a = p.parse_args(); rng = np.random.default_rng(a.seed)
meta = pd.read_csv(f"{a.src}/meta.csv"); meta = meta[meta.capacity > 0]
F = pd.read_pickle(a.feats).loc[meta.index]; meta = meta.reset_index(drop=True); F = F.reset_index(drop=True)
FEATS = [c for c in F.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")] + ["mileage"]
y = meta.capacity.values; car = meta.car.values
ev_key = meta.car.astype(str) + "_" + meta.charge_segment.astype(str)
def model(): return lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.8, random_state=a.seed, verbose=-1, n_jobs=-1)
def fit(tr, va, target):
    m = model(); m.fit(F.loc[tr, FEATS], target[tr], eval_set=[(F.loc[va, FEATS], y[va])],
                       callbacks=[lgb.early_stopping(300 if a.robust else 100, verbose=False)]); return m
def latent_targets(tr, target):
    # out-of-vehicle predictions for training vehicles via inner 4-fold vehicle CV
    oof = np.zeros(len(y)); gk = GroupKFold(4)
    for itr, ite in gk.split(tr, groups=car[tr]):
        i_tr, i_te = tr[itr], tr[ite]; cv = np.unique(car[i_tr]); vc = rng.choice(cv, max(4, len(cv) // 5), replace=False)
        va = i_tr[np.isin(car[i_tr], vc)]; i_tr2 = i_tr[~np.isin(car[i_tr], vc)]
        oof[i_te] = fit(i_tr2, va, target).predict(F.loc[i_te, FEATS])
    d = pd.DataFrame({"i": tr, "car": car[tr], "ev": ev_key.values[tr], "mil": meta.mileage.values[tr], "y": y[tr], "p": oof[tr]})
    e = d.groupby(["car", "ev"]).agg(y=("y", "mean"), p=("p", "mean"), mil=("mil", "mean")).reset_index().sort_values(["car", "mil"])
    e["blend"] = a.lam * e.y + (1 - a.lam) * e.p
    e["z"] = e.groupby("car").blend.transform(lambda s: pav_decreasing(s.values))
    z = d.merge(e[["car", "ev", "z"]], on=["car", "ev"], how="left").set_index("i").z
    new = target.copy(); new[z.index.values] = z.values; return new
rows, summ = [], {}
for k, (tr_all, te) in enumerate(GroupKFold(5).split(meta, groups=car)):
    cars = np.unique(car[tr_all]); vc = rng.choice(cars, max(8, int(round(len(cars) * 0.2))), replace=False)
    va = tr_all[np.isin(car[tr_all], vc)]; tr = tr_all[~np.isin(car[tr_all], vc)]
    target = y.astype(float).copy(); res = {}
    for it in range(a.iters + 1):
        m = fit(tr, va, target); pte = m.predict(F.loc[te, FEATS])
        res[f"iter{it}"] = {"test_rmse": float(np.sqrt(np.mean((pte - y[te]) ** 2))), "train_rmse_vs_raw": float(np.sqrt(np.mean((m.predict(F.loc[tr, FEATS]) - y[tr]) ** 2))),
                            "target_shift_rms": float(np.sqrt(np.mean((target[tr] - y[tr]) ** 2)))}
        if it < a.iters: target = latent_targets(tr, target)
    summ[k] = res; print("fold", k, {i: round(v["test_rmse"], 4) for i, v in res.items()}, flush=True)
    rows.append(pd.DataFrame({"idx": te, "fold": k, "car": car[te], "charge_segment": meta.charge_segment.values[te],
                              "mileage": meta.mileage.values[te], "y": y[te], "pred": pte}).join(F.loc[te, [c for c in FEATS if c != "mileage"]].reset_index(drop=True)))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
pd.concat(rows).to_csv(a.out + "_oof.csv.gz", index=False, compression="gzip")
folds = {k: {"train_rmse": v[f"iter{a.iters}"]["train_rmse_vs_raw"], "val_rmse": np.nan, "test_rmse": v[f"iter{a.iters}"]["test_rmse"]} for k, v in summ.items()}
json.dump({"args": {**vars(a), "model": "gbdt_latent", "split": "vehicle5", "loss": "mse", "mileage": 1}, "folds": folds, "iters": summ}, open(a.out + "_summary.json", "w"), indent=1, default=float)
for it in range(a.iters + 1):
    t = [summ[k][f"iter{it}"]["test_rmse"] for k in summ]; print(f"SUMMARY iter{it}: test {np.mean(t):.3f} +- {np.std(t):.3f}")
