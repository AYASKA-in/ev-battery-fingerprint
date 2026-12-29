"""Extra tests for the paper: full metric table, vehicle-bootstrap CIs, rule-threshold sensitivity (all from saved OOF predictions)."""
import json, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
U = "results/oof/"  # out-of-fold predictions (not in the repository; available on request); rng = np.random.default_rng(0)
def metrics(y, p, car):
    e = p - y; v = pd.DataFrame({"c": car, "e2": e ** 2}).groupby("c").e2.mean() ** .5
    return {"RMSE": np.sqrt((e ** 2).mean()), "MAE": np.abs(e).mean(), "MAPE%": 100 * np.mean(np.abs(e) / y), "bias": e.mean(),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "P90veh": v.quantile(.9), "worstveh": v.max(), "maxabs": np.abs(e).max()}
def boot_diff(y, pa, pb, car, B=2000):   # vehicle-cluster bootstrap of RMSE(b) - RMSE(a)
    g = pd.DataFrame({"c": car, "ea": (pa - y) ** 2, "eb": (pb - y) ** 2, "n": 1}).groupby("c")[["ea", "eb", "n"]].sum()
    cars = g.index.values; out = []
    for _ in range(B):
        s = g.loc[rng.choice(cars, len(cars))].sum(); out.append(np.sqrt(s.eb / s.n) - np.sqrt(s.ea / s.n))
    return np.percentile(out, [2.5, 97.5])
res = {"metrics": {}, "ci": {}, "threshold": {}}
for d in (1, 2):
    A = pd.read_csv(U + f"E_gbdt_robustval_ds{d}_oof.csv.gz", usecols=["idx", "car", "y", "pred"]).rename(columns={"pred": "nofp"})
    Bf = pd.read_csv(U + f"E_gbdtctx_robustval_ds{d}_oof.csv.gz", usecols=["idx", "pred"]).rename(columns={"pred": "fp"})
    M = A.merge(Bf, on="idx")
    res["metrics"][f"ds{d}_vehicle5_nofp"] = metrics(M.y.values, M.nofp.values, M.car.values)
    res["metrics"][f"ds{d}_vehicle5_fp"] = metrics(M.y.values, M.fp.values, M.car.values)
    res["ci"][f"ds{d}_vehicle5_fp_minus_nofp"] = boot_diff(M.y.values, M.nofp.values, M.fp.values, M.car.values).tolist()
    meta = pd.read_csv("data/ds1/meta.csv" if d == 1 else "data/ds2/meta.csv"); meta = meta[meta.capacity > 0].reset_index(drop=True)
    for s in (1, 2, 3, 4):
        D = pd.read_csv(U + f"Jc_A2_late_s{s}_ds{d}_A2b_oof.csv.gz")
        res["metrics"][f"ds{d}_late_s{s}_R"] = metrics(D.y.values, D.pR.values, D.car.values)
        res["metrics"][f"ds{d}_late_s{s}_rule"] = metrics(D.y.values, D.pred.values, D.car.values)
        res["ci"][f"ds{d}_late_s{s}_rule_minus_R"] = boot_diff(D.y.values, D.pR.values, D.pred.values, D.car.values).tolist()
        # threshold sensitivity: m* = q-th percentile of training mileage (late-life training rows)
        for q in (90, 95, 99, 100):
            out = np.zeros(len(D), bool)
            for k, (tr, te) in enumerate(GroupKFold(5).split(meta, groups=meta.car.values)):
                cut = np.percentile(meta.mileage.values[tr], 60); trm = meta.mileage.values[tr][meta.mileage.values[tr] < cut]
                ms = np.percentile(trm, q); f = D.fold.values == k; out[f] = D.mileage.values[f] > ms
            p = np.where(out, np.minimum(D.pR, D.pX), D.pR)
            res["threshold"].setdefault(f"ds{d}_late", {}).setdefault(str(q), []).append(float(np.sqrt(np.mean((p - D.y) ** 2))))
K = pd.read_csv(U + "Kc_A2b_cross_ds2to1_s0_oof.csv.gz")
res["metrics"]["cross_ds2to1_s0_R"] = metrics(K.y.values, K.pR.values, K.car.values)
res["metrics"]["cross_ds2to1_s0_rule"] = metrics(K.y.values, K.pred.values, K.car.values)
res["ci"]["cross_ds2to1_s0_rule_minus_R"] = boot_diff(K.y.values, K.pR.values, K.pred.values, K.car.values).tolist()
json.dump(res, open("results/paper_metrics.json", "w"), indent=1, default=float)
for k, v in res["metrics"].items(): print(k, {a: round(float(b), 3) for a, b in v.items()})
for k, v in res["ci"].items(): print("CI", k, np.round(v, 3))
for k, v in res["threshold"].items(): print("THR", k, {q: (round(np.mean(x), 3), round(min(x), 3), round(max(x), 3)) for q, x in v.items()})
