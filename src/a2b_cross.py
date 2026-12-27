"""A2b on the cross-manufacturer split (frozen rule, same as a2b_eval.py): train on all labelled rows of one maker, test on the other.
outside = test-row mileage > 99th percentile of TRAINING mileage; pred = min(R, X) outside, R inside.
Usage: python a2b_cross.py <test_src> <train_src> <oof_R_prefix> <oof_X_prefix> <out_prefix>"""
import sys, json, numpy as np, pandas as pd
te_src, tr_src, pR, pX, out = sys.argv[1:6]
tm = pd.read_csv(f"{tr_src}/meta.csv"); tm = tm[tm.capacity > 0]
hi = np.percentile(tm.mileage.values, 99)
R = pd.read_csv(pR + "_oof.csv.gz", usecols=["idx", "car", "mileage", "y", "pred"]).rename(columns={"pred": "pR"})
X = pd.read_csv(pX + "_oof.csv.gz", usecols=["idx", "pred"]).rename(columns={"pred": "pX"})
D = R.merge(X, on="idx"); assert len(D) == len(R) == len(X)
o = D.mileage.values > hi
D["pred"] = np.where(o, np.minimum(D.pR, D.pX), D.pR); D["outside"] = o
res = {"train_mileage_p99": float(hi), "share_outside": float(o.mean())}
for nm in ("pR", "pX", "pred"):
    e = D[nm] - D.y; v = pd.DataFrame({"c": D.car, "e": e ** 2}).groupby("c").e.mean() ** .5
    res[nm] = {"rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()), "worst_vehicle": float(v.max()), "p90_vehicle": float(v.quantile(.9))}
    if o.any(): res[nm]["rmse_outside_rows"] = float(np.sqrt((e[o] ** 2).mean()))
g = D.assign(eR=(D.pR - D.y) ** 2, eB=(D.pred - D.y) ** 2).groupby("car")[["eR", "eB"]].mean() ** .5
d = g.eB - g.eR; res["vehicles"] = int(len(g)); res["share_vehicles_improved"] = float((d < -1e-9).mean()); res["share_vehicles_worse"] = float((d > 1e-9).mean())
D.to_csv(out + "_oof.csv.gz", index=False, compression="gzip"); json.dump(res, open(out + "_summary.json", "w"), indent=1)
print(json.dumps(res))
