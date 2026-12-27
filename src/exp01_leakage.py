"""Exp 01: how much do random snippet splits inflate EVBattery capacity results?
Same model (LightGBM), same features; only the split changes.
Reports RMSE (Ah) on the held-out fold, mean +- std over 5 folds."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold

def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

def run(df, feats, split, seed=0):
    y, g = df.capacity.values, df.car.values
    if split == "random_snippet":
        folds = KFold(5, shuffle=True, random_state=seed).split(df)
    else:
        folds = GroupKFold(5).split(df, groups=g)
    out = {"lgbm": [], "train_mean": [], "same_vehicle_mean": []}
    for tr, te in folds:
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=seed, verbose=-1, n_jobs=2)
        m.fit(df.iloc[tr][feats], y[tr])
        out["lgbm"].append(rmse(m.predict(df.iloc[te][feats]), y[te]))
        out["train_mean"].append(rmse(np.full(len(te), y[tr].mean()), y[te]))
        # "memorise the car": predict the training mean of the same vehicle (falls back to global mean)
        vm = pd.Series(y[tr]).groupby(g[tr]).mean()
        p = pd.Series(g[te]).map(vm).fillna(y[tr].mean()).values
        out["same_vehicle_mean"].append(rmse(p, y[te]))
    return {k: (round(np.mean(v), 3), round(np.std(v), 3)) for k, v in out.items()}

if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:]:
        df = pd.read_pickle(f"feats/{name}.pkl").reset_index(drop=True)
        base = [c for c in df.columns if c not in ("car", "charge_segment", "mileage", "capacity", "label")]
        for fs_name, fs in (("signals", base), ("signals+mileage", base + ["mileage"])):
            for split in ("random_snippet", "vehicle_disjoint"):
                r = run(df, fs, split); res[f"{name}|{fs_name}|{split}"] = r
                print(name, fs_name, split, r, flush=True)
    json.dump(res, open("results/exp01_leakage.json", "w"), indent=1)
